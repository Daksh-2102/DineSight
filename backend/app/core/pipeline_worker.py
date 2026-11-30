"""
DineSight AI - Vision Pipeline Worker (Core Integration Engine)
===============================================================
Encapsulates the complete computer vision pipeline (Phases 1-4) in a background
thread so live CCTV telemetry, spatial state transitions, and annotated video frames
can seamlessly stream into the FastAPI backend and React web dashboard.

Pipeline Flow:
    OpenCV VideoReader (Phase 1)
    -> YOLOv8 Multi-Class Inference (Phase 2)
    -> ByteTrack Multi-Object Tracking (Phase 2)
    -> ROIManager Spatial Association (Phase 3)
    -> TableStateEngine (Vacant / Occupied / Dining) (Phase 3)
    -> QueueMonitor (Queue Length & Timers) (Phase 3)
    -> EntranceMonitor (Directional Footfall Tripwire) (Phase 3)
    -> Telemetry HUD & Spatial Annotation Overlay (Phase 3)
    -> PipelineEventAdapter -> SQLite Database (Phase 4)
    -> LiveStateService -> FastAPI & React Dashboard Stream (Phases 4 & 5)
"""

import os
import sys
import time
import threading
from typing import Optional, Union
import cv2
import numpy as np

from backend.app.core.video_reader import VideoReader
from backend.app.core.detector import YOLODetector
from backend.app.core.tracker import ByteTracker
from backend.app.core.roi_manager import ROIManager
from backend.app.core.state_engine import TableStateEngine
from backend.app.core.queue_monitor import QueueMonitor
from backend.app.core.entrance_monitor import EntranceMonitor
from backend.app.db.connection import SessionLocal, init_db
from backend.app.services.event_adapter import PipelineEventAdapter
from backend.app.services.live_state_service import LiveStateService


class VisionPipelineWorker:
    """Thread-safe background computer vision worker for DineSight AI."""

    _instance: Optional["VisionPipelineWorker"] = None
    _singleton_lock = threading.Lock()

    @classmethod
    def get_instance(cls, **kwargs) -> "VisionPipelineWorker":
        with cls._singleton_lock:
            if cls._instance is None:
                cls._instance = cls(**kwargs)
            return cls._instance

    def __init__(
        self,
        video_source: Union[str, int] = "data/sample_videos/restaurant_cctv_sample.mp4",
        rois_path: str = "config/rois.json",
        model_path: str = "data/models/yolov8n.pt",
        conf_threshold: float = 0.25,
        target_size: tuple = (1280, 720),
        frame_skip: int = 1,
        jpeg_quality: int = 75,
    ):
        self.video_source = video_source
        self.rois_path = rois_path
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.target_size = target_size
        self.frame_skip = frame_skip
        self.jpeg_quality = jpeg_quality

        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._is_active = False

        self.live_service = LiveStateService()

    def is_running(self) -> bool:
        return self._is_active and not self._stop_event.is_set()

    def start(self) -> None:
        """Launch the computer vision pipeline in a background daemon thread."""
        if self.is_running():
            return

        self._stop_event.clear()
        self._thread = threading.Thread(target=self._run_loop, name="VisionPipelineWorkerThread", daemon=True)
        self._thread.start()

    def stop(self, timeout: float = 3.0) -> None:
        """Gracefully stop the background vision pipeline."""
        if not self.is_running():
            return

        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._is_active = False
        self.live_service.reset()

    def _run_loop(self) -> None:
        """Main vision loop running inside the background worker thread."""
        self._is_active = True
        print(f"[VisionPipelineWorker] Starting video pipeline on source: '{self.video_source}'")

        # 1. Initialize Video Reader
        try:
            reader = VideoReader(
                source=self.video_source,
                target_size=self.target_size,
                frame_skip=self.frame_skip,
                loop=True,
            )
        except Exception as e:
            print(f"[VisionPipelineWorker] Error initializing VideoReader: {e}")
            self._is_active = False
            return

        # 2. Initialize Models & Engines
        try:
            tracker = ByteTracker(
                model_path=self.model_path,
                conf_threshold=self.conf_threshold,
                include_tableware=True,
            )
            roi_manager = ROIManager(config_path=self.rois_path, association_mode="hybrid")
            table_ids = list(roi_manager.tables.keys())
            state_engine = TableStateEngine(table_ids=table_ids)
            queue_monitor = QueueMonitor()
            
            tripwire_line = None
            if roi_manager.entrance_region and roi_manager.entrance_region.tripwire_normalized:
                tripwire_line = roi_manager.entrance_region.tripwire_normalized
            entrance_monitor = EntranceMonitor(tripwire_line=tripwire_line)
        except Exception as e:
            print(f"[VisionPipelineWorker] Error initializing CV engines: {e}")
            reader.release()
            self._is_active = False
            return

        # 3. Initialize Database Event Adapter
        init_db()
        db_session = SessionLocal()
        event_adapter = PipelineEventAdapter(
            db=db_session,
            snapshot_interval_sec=10.0,
            live_service=self.live_service,
        )
        event_adapter.seed_tables_if_needed(self.rois_path)

        delay_target = 1.0 / (reader.source_fps or 25.0)

        try:
            while not self._stop_event.is_set():
                loop_start = time.time()
                success, frame, _ = reader.read_frame()
                if not success or frame is None:
                    time.sleep(0.05)
                    continue

                now = time.time()
                annotated = frame.copy()
                h, w = frame.shape[:2]

                # Update tracks
                trks = tracker.update(frame)
                person_trks, tableware_items = ByteTracker.separate_tracks(trks)

                # Spatial associations
                spatial_map = roi_manager.associate_tracks(person_trks, frame_width=w, frame_height=h)
                table_tableware = roi_manager.associate_tableware(tableware_items, frame_width=w, frame_height=h)

                # Engine state updates
                table_states = state_engine.update(
                    spatial_map["tables"],
                    table_tableware=table_tableware,
                    now=now,
                )
                queue_metrics = queue_monitor.update(
                    queue_tracks=spatial_map["queue"],
                    counter_tracks=spatial_map.get("counter", []),
                    now=now,
                )

                entrance_metrics = {}
                if entrance_monitor:
                    e_poly = roi_manager.entrance_region.get_pixel_polygon(w, h) if roi_manager.entrance_region else None
                    entrance_metrics = entrance_monitor.update(
                        tracks=person_trks,
                        frame_width=w,
                        frame_height=h,
                        now=now,
                        entrance_polygon=e_poly,
                    )

                # Draw Visual Overlays
                table_counts = {t_id: len(spatial_map["tables"].get(t_id, [])) for t_id in roi_manager.tables}
                annotated = roi_manager.draw_rois(
                    annotated,
                    table_states=table_states,
                    table_occupant_counts=table_counts,
                    queue_count=queue_metrics.get("current_queue_length", 0),
                    counter_count=len(spatial_map.get("counter", [])),
                    entrance_metrics=entrance_metrics,
                    table_tableware=table_tableware,
                )
                if entrance_monitor:
                    annotated = entrance_monitor.draw_entrance_visuals(annotated)
                annotated = tracker.draw_tracks(annotated, trks, show_center=True)

                # Encode frame to JPEG for MJPEG browser streaming
                encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
                ret, jpeg_buf = cv2.imencode(".jpg", annotated, encode_param)
                if ret:
                    self.live_service.update_frame(jpeg_buf.tobytes())

                # Pass live telemetry to event adapter (persists to SQLite & updates live service)
                table_statuses = state_engine.get_all_statuses(now=now)
                event_adapter.process_telemetry(
                    table_statuses=table_statuses,
                    queue_metrics=queue_metrics,
                    entrance_metrics=entrance_metrics,
                    completed_queue_sessions=queue_monitor.completed_sessions,
                    now_sec=now,
                    current_fps=reader.current_fps,
                )

                # Maintain realistic frame pacing
                elapsed = time.time() - loop_start
                sleep_needed = delay_target - elapsed
                if sleep_needed > 0.002:
                    time.sleep(sleep_needed)

        except Exception as e:
            print(f"[VisionPipelineWorker] Unhandled exception in vision loop: {e}")
        finally:
            reader.release()
            db_session.close()
            self._is_active = False
            print("[VisionPipelineWorker] Pipeline worker terminated cleanly.")
