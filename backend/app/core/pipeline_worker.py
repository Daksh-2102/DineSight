"""
DineSight AI - Vision Pipeline Worker (Core Integration Engine)
===============================================================
Encapsulates the complete computer vision pipeline (Phases 1-4) in a background
thread with video source switching, pause/resume/restart controls, simulated
video-time event persistence, and isolated session statistics.
"""

from datetime import datetime, timezone
import threading
import time
from typing import Optional, Union
import cv2

from backend.app.core.entrance_monitor import EntranceMonitor
from backend.app.core.queue_monitor import QueueMonitor
from backend.app.core.roi_manager import ROIManager
from backend.app.core.state_engine import TableStateEngine
from backend.app.core.tracker import ByteTracker
from backend.app.core.video_catalog import infer_catalog_for_path, load_roi_capabilities
from backend.app.core.video_reader import VideoReader
from backend.app.db.connection import SessionLocal, init_db
from backend.app.repositories.session_repository import SessionRepository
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
        video_source: Union[str, int] = "1796713816471.mp4",
        rois_path: Optional[str] = None,
        session_id: Optional[str] = None,
        model_path: str = "data/models/yolov8n.pt",
        conf_threshold: float = 0.22,
        target_size: tuple = (1280, 720),
        frame_skip: int = 1,
        jpeg_quality: int = 75,
        device: Optional[str] = None,
        half: Optional[bool] = None,
        imgsz: int = 640,
        loop: bool = True,
    ):
        self.model_path = model_path
        self.conf_threshold = conf_threshold
        self.target_size = target_size
        self.jpeg_quality = jpeg_quality
        self.device = device
        self.half = half

        self._thread: Optional[threading.Thread] = None
        self._stop_event = threading.Event()
        self._pause_event = threading.Event()
        self._restart_requested = False
        self._is_active = False

        self.live_service = LiveStateService()

        # Resolve initial video source & matched ROI config
        self.configure_source(
            video_source=video_source,
            rois_path=rois_path,
            session_id=session_id,
            imgsz=imgsz,
            frame_skip=frame_skip,
            loop=loop,
        )

    def configure_source(
        self,
        video_source: Union[str, int],
        rois_path: Optional[str] = None,
        session_id: Optional[str] = None,
        imgsz: int = 640,
        frame_skip: int = 1,
        loop: bool = True,
    ) -> None:
        """Configure source video, matching ROI config, and isolated test-session ID."""
        self.video_source = video_source
        self.imgsz = int(imgsz)
        self.frame_skip = max(1, int(frame_skip))
        self.loop = bool(loop)

        matched = infer_catalog_for_path(str(video_source)) if isinstance(video_source, str) else None
        if rois_path:
            self.rois_path = rois_path
        elif matched:
            self.rois_path = matched["roi_config_path"]
        else:
            self.rois_path = (
                "config/rois_1796713816471.json"
                if os.path.exists("config/rois_1796713816471.json")
                else "config/rois.json"
            )

        if session_id:
            self.session_id = session_id
        elif matched:
            self.session_id = matched["default_session_id"]
        else:
            self.session_id = "LIVE_SESSION"

        caps = load_roi_capabilities(self.rois_path)
        self.queue_supported = caps["queue_supported"]
        self.entrance_supported = caps["entrance_supported"]
        self.queue_unavailable_reason = caps["queue_unavailable_reason"]
        self.entrance_unavailable_reason = caps["entrance_unavailable_reason"]

        self.live_service.update_runtime_telemetry(
            active_session_id=self.session_id,
            video_source=str(self.video_source),
            roi_config_path=self.rois_path,
            queue_supported=self.queue_supported,
            entrance_supported=self.entrance_supported,
            queue_unavailable_reason=self.queue_unavailable_reason,
            entrance_unavailable_reason=self.entrance_unavailable_reason,
        )

    def is_running(self) -> bool:
        return self._is_active and not self._stop_event.is_set()

    def is_paused(self) -> bool:
        return self._pause_event.is_set()

    def start(self) -> None:
        """Launch the computer vision pipeline in a background daemon thread."""
        if self.is_running():
            return

        self._stop_event.clear()
        self._pause_event.clear()
        self._restart_requested = False
        self._thread = threading.Thread(
            target=self._run_loop, name="VisionPipelineWorkerThread", daemon=True
        )
        self._thread.start()

    def pause(self) -> None:
        """Pause frame ingestion without tearing down the session."""
        if self.is_running():
            self._pause_event.set()
            self.live_service.update_runtime_telemetry(is_paused=True)

    def resume(self) -> None:
        """Resume paused frame ingestion."""
        if self.is_running():
            self._pause_event.clear()
            self.live_service.update_runtime_telemetry(is_paused=False)

    def restart(self) -> None:
        """Request clean video rewind and state engine reset."""
        if self.is_running():
            self._pause_event.clear()
            self._restart_requested = True
            self.live_service.update_runtime_telemetry(is_paused=False)
        else:
            self.start()

    def stop(self, timeout: float = 4.0) -> None:
        """Gracefully stop the background vision pipeline."""
        if not self.is_running():
            return

        self._pause_event.clear()
        self._stop_event.set()
        if self._thread and self._thread.is_alive():
            self._thread.join(timeout=timeout)
        self._is_active = False
        self.live_service.reset()

    def _run_loop(self) -> None:
        """Main vision loop running inside the background worker thread."""
        self._is_active = True
        print(
            f"[VisionPipelineWorker] Starting '{self.video_source}' "
            f"(session={self.session_id}, rois={self.rois_path}, imgsz={self.imgsz}, skip={self.frame_skip})"
        )

        # 1. Initialize Video Reader
        try:
            reader = VideoReader(
                source=self.video_source,
                target_size=self.target_size,
                frame_skip=self.frame_skip,
                loop=self.loop,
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
                device=self.device,
                half=self.half,
                imgsz=self.imgsz,
            )
            roi_manager = ROIManager(config_path=self.rois_path, association_mode="hybrid")
            table_ids = list(roi_manager.tables.keys())
            state_engine = TableStateEngine(table_ids=table_ids)
            queue_monitor = QueueMonitor() if self.queue_supported else None

            entrance_monitor = None
            if self.entrance_supported and roi_manager.entrance_region and roi_manager.entrance_region.tripwire_normalized:
                entrance_monitor = EntranceMonitor(tripwire_line=roi_manager.entrance_region.tripwire_normalized)
        except Exception as e:
            print(f"[VisionPipelineWorker] Error initializing CV engines: {e}")
            reader.release()
            self._is_active = False
            return

        # 3. Initialize Isolated Database Session & Event Adapter
        init_db()
        db_session = SessionLocal()
        session_repo = SessionRepository(db_session)
        # Preserve any already-completed full-video session when starting a looping live preview
        existing = session_repo.get_session(self.session_id)
        if (
            self.loop
            and existing is not None
            and existing.status == "COMPLETED"
            and existing.total_frames > 0
            and not self.session_id.endswith("_LIVE")
        ):
            self.session_id = f"{self.session_id}_LIVE"

        # Clear previous data ONLY for this same test session_id when re-running it,
        # never touching LEGACY_SESSION or completed benchmark sessions!
        if self.session_id != "LEGACY_SESSION":
            try:
                session_repo.delete_session_data(self.session_id, include_session_row=False)
            except Exception:
                pass

        session_start_dt = datetime.now(timezone.utc)
        source_fps = reader.source_fps or 25.0
        session_repo.upsert_session(
            session_id=self.session_id,
            video_source=str(self.video_source),
            roi_config_path=self.rois_path,
            queue_supported=self.queue_supported,
            entrance_supported=self.entrance_supported,
            source_fps=source_fps,
            total_frames=reader.total_frames,
            duration_seconds=reader.duration_seconds,
            device_name=tracker.device_name,
            status="RUNNING",
        )

        event_adapter = PipelineEventAdapter(
            db=db_session,
            snapshot_interval_sec=10.0,
            live_service=self.live_service,
            session_id=self.session_id,
            queue_supported=self.queue_supported,
            entrance_supported=self.entrance_supported,
            base_timestamp_utc=session_start_dt,
        )
        event_adapter.seed_tables_if_needed(self.rois_path)

        self.live_service.update_runtime_telemetry(
            device_name=tracker.device_name,
            use_half=tracker.use_half,
            is_live_source=reader.is_live,
            is_paused=False,
            active_session_id=self.session_id,
            video_source=str(self.video_source),
            roi_config_path=self.rois_path,
            total_frames=reader.total_frames,
            video_duration_sec=round(reader.duration_seconds, 2),
            queue_supported=self.queue_supported,
            entrance_supported=self.entrance_supported,
            queue_unavailable_reason=self.queue_unavailable_reason,
            entrance_unavailable_reason=self.entrance_unavailable_reason,
            dropped_frames=0,
            reconnect_count=0,
        )

        inf_times_ms = []
        fps_samples = []
        peak_occupied = 0
        last_sim_sec = 0.0
        final_status = "STOPPED"

        try:
            while not self._stop_event.is_set():
                if self._restart_requested:
                    self._restart_requested = False
                    reader.restart()
                    tracker.reset()
                    state_engine.reset()
                    if queue_monitor:
                        queue_monitor.reset()
                    if entrance_monitor:
                        entrance_monitor.reset()
                    if self.session_id != "LEGACY_SESSION":
                        try:
                            session_repo.delete_session_data(self.session_id, include_session_row=False)
                        except Exception:
                            pass
                    event_adapter.reset()
                    inf_times_ms.clear()
                    fps_samples.clear()
                    peak_occupied = 0
                    continue

                if self._pause_event.is_set():
                    time.sleep(0.1)
                    continue

                loop_start = time.time()
                success, frame, raw_idx = reader.read_frame()
                if not success or frame is None:
                    if not self.loop and not reader.is_live:
                        final_status = "COMPLETED"
                        break
                    time.sleep(0.05)
                    continue

                sim_now = raw_idx / source_fps
                last_sim_sec = sim_now
                annotated = frame.copy()
                h, w = frame.shape[:2]

                trks = tracker.update(frame)
                person_trks, tableware_items = ByteTracker.separate_tracks(trks)
                inf_ms = tracker.last_track_time_ms
                inf_times_ms.append(inf_ms)
                fps_samples.append(reader.current_fps)

                spatial_map = roi_manager.associate_tracks(person_trks, frame_width=w, frame_height=h)
                table_tableware = roi_manager.associate_tableware(tableware_items, frame_width=w, frame_height=h)

                table_states = state_engine.update(
                    spatial_map["tables"],
                    table_tableware=table_tableware,
                    now=sim_now,
                )

                occ_now = sum(
                    1 for st in table_states.values() if st not in ("VACANT", "NONE", "UNKNOWN")
                )
                peak_occupied = max(peak_occupied, occ_now)

                queue_metrics = {}
                if queue_monitor is not None:
                    queue_metrics = queue_monitor.update(
                        queue_tracks=spatial_map["queue"],
                        counter_tracks=spatial_map.get("counter", []),
                        now=sim_now,
                    )

                entrance_metrics = {}
                if entrance_monitor is not None and roi_manager.entrance_region is not None:
                    e_poly = roi_manager.entrance_region.get_pixel_polygon(w, h)
                    entrance_metrics = entrance_monitor.update(
                        tracks=person_trks,
                        frame_width=w,
                        frame_height=h,
                        now=sim_now,
                        entrance_polygon=e_poly,
                    )

                table_counts = {t_id: len(spatial_map["tables"].get(t_id, [])) for t_id in roi_manager.tables}
                annotated = roi_manager.draw_rois(
                    annotated,
                    table_states=table_states,
                    table_occupant_counts=table_counts,
                    queue_count=queue_metrics.get("current_queue_length", 0) if self.queue_supported else 0,
                    counter_count=len(spatial_map.get("counter", [])),
                    entrance_metrics=entrance_metrics if self.entrance_supported else None,
                    table_tableware=table_tableware,
                )
                if entrance_monitor is not None:
                    annotated = entrance_monitor.draw_entrance_visuals(annotated)
                annotated = tracker.draw_tracks(annotated, trks, show_center=True)

                encode_param = [int(cv2.IMWRITE_JPEG_QUALITY), self.jpeg_quality]
                ret, jpeg_buf = cv2.imencode(".jpg", annotated, encode_param)
                if ret:
                    self.live_service.update_frame(jpeg_buf.tobytes())

                health_stats = reader.get_health_metrics()
                skipped = max(0, reader.raw_frame_count - reader.processed_frame_count)
                progress = (
                    min(100.0, round((raw_idx / reader.total_frames) * 100.0, 1))
                    if reader.total_frames > 0
                    else 0.0
                )
                mean_inf = sum(inf_times_ms[-100:]) / max(1, len(inf_times_ms[-100:]))

                self.live_service.update_runtime_telemetry(
                    dropped_frames=health_stats["dropped_frames"],
                    reconnect_count=health_stats["reconnect_count"],
                    is_live_source=reader.is_live,
                    current_frame=raw_idx,
                    processed_frames=reader.processed_frame_count,
                    skipped_frames=skipped,
                    video_timestamp_sec=round(sim_now, 1),
                    video_duration_sec=round(reader.duration_seconds, 1),
                    progress_pct=progress,
                    mean_inference_ms=round(mean_inf, 1),
                )

                table_statuses = state_engine.get_all_statuses(now=sim_now)
                event_adapter.process_telemetry(
                    table_statuses=table_statuses,
                    queue_metrics=queue_metrics,
                    entrance_metrics=entrance_metrics,
                    completed_queue_sessions=queue_monitor.completed_sessions if queue_monitor else None,
                    now_sec=sim_now,
                    current_fps=reader.current_fps,
                    active_customers=len(person_trks),
                )

                if reader.processed_frame_count % 25 == 0:
                    avg_fps = sum(fps_samples[-100:]) / max(1, len(fps_samples[-100:]))
                    session_repo.update_progress(
                        session_id=self.session_id,
                        processed_frames=reader.processed_frame_count,
                        skipped_frames=skipped,
                        dropped_frames=health_stats["dropped_frames"],
                        processed_duration_seconds=last_sim_sec,
                        avg_pipeline_fps=avg_fps,
                        mean_inference_ms=mean_inf,
                        peak_occupancy_tables=peak_occupied,
                        status="PAUSED" if self._pause_event.is_set() else "RUNNING",
                    )

                elapsed = time.time() - loop_start
                sleep_time = (1.0 / source_fps) - elapsed
                if sleep_time > 0.002:
                    time.sleep(min(sleep_time, 0.08))

        except Exception as e:
            final_status = "ERROR"
            print(f"[VisionPipelineWorker] Runtime error: {e}")
        finally:
            try:
                skipped = max(0, reader.raw_frame_count - reader.processed_frame_count)
                avg_fps = sum(fps_samples) / max(1, len(fps_samples))
                mean_inf = sum(inf_times_ms) / max(1, len(inf_times_ms))
                session_repo.update_progress(
                    session_id=self.session_id,
                    processed_frames=reader.processed_frame_count,
                    skipped_frames=skipped,
                    dropped_frames=reader.dropped_frames,
                    processed_duration_seconds=last_sim_sec,
                    avg_pipeline_fps=avg_fps,
                    mean_inference_ms=mean_inf,
                    peak_occupancy_tables=peak_occupied,
                    status=final_status,
                    completed=(final_status == "COMPLETED"),
                )
            except Exception:
                pass
            db_session.close()
            reader.release()
            self._is_active = False
            print(f"[VisionPipelineWorker] Vision loop exited ({final_status}).")
