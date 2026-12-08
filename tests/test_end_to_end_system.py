"""
DineSight AI - Full End-to-End Pipeline -> SQLite -> FastAPI Integration Test (Week 8)
====================================================================================
Verifies the complete operational flow in-process over real CCTV surveillance video:
    VideoReader -> ByteTracker -> ROIManager -> TableStateEngine + QueueMonitor + EntranceMonitor
    -> PipelineEventAdapter -> SQLite DB -> LiveStateService -> FastAPI Analytics/Tables/Alerts/Export
"""

import json
import os
import sys
import unittest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.app.api.routes.alerts import get_active_alerts
from backend.app.api.routes.analytics import (
    export_operational_report,
    get_analytics_overview,
    get_peak_hours,
    get_table_utilization,
)
from backend.app.api.routes.queue import get_current_queue
from backend.app.api.routes.tables import get_table_states
from backend.app.core.entrance_monitor import EntranceMonitor
from backend.app.core.queue_monitor import QueueMonitor
from backend.app.core.roi_manager import ROIManager
from backend.app.core.state_engine import TableStateEngine
from backend.app.core.tracker import ByteTracker
from backend.app.core.video_reader import VideoReader
from backend.app.db.base import Base
from backend.app.repositories.analytics_repository import AnalyticsRepository
from backend.app.repositories.event_repository import EventRepository
from backend.app.repositories.queue_repository import QueueRepository
from backend.app.repositories.table_repository import TableRepository
from backend.app.services.event_adapter import PipelineEventAdapter
from backend.app.services.live_state_service import LiveStateService


class TestEndToEndSystem(unittest.TestCase):
    """End-to-end integration test from real CCTV video frames to DB and API outputs."""

    VIDEO_PATH = "data/sample_videos/restaurant_cctv_sample.mp4"
    ROI_PATH = "config/rois.json"

    @classmethod
    def setUpClass(cls):
        cls.engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})

        @event.listens_for(cls.engine, "connect")
        def set_sqlite_pragma(dbapi_connection, connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        cls.Session = sessionmaker(autocommit=False, autoflush=False, bind=cls.engine)

    def setUp(self):
        Base.metadata.create_all(bind=self.engine)
        self.db: Session = self.Session()
        self.live_service = LiveStateService()
        self.live_service.reset()

    def tearDown(self):
        self.live_service.reset()
        self.db.close()
        Base.metadata.drop_all(bind=self.engine)

    def test_01_full_cctv_to_database_to_api_roundtrip(self):
        """Process real CCTV frames through CV engines, persist to SQLite, and query REST handlers."""
        self.assertTrue(os.path.exists(self.VIDEO_PATH), "Sample CCTV video missing")
        self.assertTrue(os.path.exists(self.ROI_PATH), "ROIs config missing")

        roi_mgr = ROIManager(config_path=self.ROI_PATH, association_mode="hybrid")
        tracker = ByteTracker(conf_threshold=0.20, include_tableware=True)
        state_engine = TableStateEngine(table_ids=list(roi_mgr.tables.keys()), dwell_time_sec=1.0)
        queue_monitor = QueueMonitor()
        tripwire = roi_mgr.entrance_region.tripwire_normalized if roi_mgr.entrance_region else None
        entrance_monitor = EntranceMonitor(tripwire_line=tripwire)

        adapter = PipelineEventAdapter(
            db=self.db,
            snapshot_interval_sec=0.5,
            live_service=self.live_service,
        )
        adapter.seed_tables_if_needed(self.ROI_PATH)

        # Run 30 real CCTV frames (~1.2s simulated video time so dwell triggers occupancy transitions)
        with VideoReader(self.VIDEO_PATH, target_size=(1280, 720), frame_skip=2, loop=False) as reader:
            fps = reader.source_fps or 25.0
            for idx, frame, pipe_fps in reader.frames():
                h, w = frame.shape[:2]
                sim_now = idx / fps
                trks = tracker.update(frame)
                p_trks, tw_items = ByteTracker.separate_tracks(trks)
                spatial_map = roi_mgr.associate_tracks(p_trks, frame_width=w, frame_height=h)
                table_tw = roi_mgr.associate_tableware(tw_items, frame_width=w, frame_height=h)

                state_engine.update(spatial_map["tables"], table_tableware=table_tw, now=sim_now)
                q_metrics = queue_monitor.update(
                    queue_tracks=spatial_map["queue"],
                    counter_tracks=spatial_map.get("counter", []),
                    now=sim_now,
                )
                e_poly = roi_mgr.entrance_region.get_pixel_polygon(w, h) if roi_mgr.entrance_region else None
                e_metrics = entrance_monitor.update(
                    tracks=p_trks,
                    frame_width=w,
                    frame_height=h,
                    now=sim_now,
                    entrance_polygon=e_poly,
                )

                adapter.process_telemetry(
                    table_statuses=state_engine.get_all_statuses(now=sim_now),
                    queue_metrics=q_metrics,
                    entrance_metrics=e_metrics,
                    completed_queue_sessions=queue_monitor.completed_sessions,
                    now_sec=sim_now,
                    current_fps=pipe_fps,
                )
                if idx >= 40:
                    break

        table_repo = TableRepository(self.db)
        event_repo = EventRepository(self.db)
        queue_repo = QueueRepository(self.db)
        analytics_repo = AnalyticsRepository(self.db)

        # Verify SQLite populated cleanly from real CCTV video
        tables_resp = get_table_states(
            table_repo=table_repo,
            event_repo=event_repo,
            live_service=self.live_service,
        )
        self.assertTrue(tables_resp.is_live)
        self.assertEqual(tables_resp.total_tables, 5)
        self.assertGreaterEqual(tables_resp.occupied_tables, 1)

        # Verify Overview, Queue, Peak Hours, Alerts, and Export APIs agree
        overview = get_analytics_overview(
            table_repo=table_repo,
            queue_repo=queue_repo,
            analytics_repo=analytics_repo,
            live_service=self.live_service,
        )
        self.assertEqual(overview.pipeline_status, "RUNNING")
        self.assertEqual(overview.occupied_tables, tables_resp.occupied_tables)

        q_curr = get_current_queue(live_service=self.live_service)
        self.assertTrue(q_curr.is_live)

        peaks = get_peak_hours(analytics_repo=analytics_repo)
        self.assertGreaterEqual(len(peaks.hours), 1)

        util = get_table_utilization(analytics_repo=analytics_repo)
        self.assertEqual(len(util.tables), 5)

        alerts = get_active_alerts(
            db=self.db,
            table_repo=table_repo,
            analytics_repo=analytics_repo,
            live_service=self.live_service,
        )
        self.assertGreaterEqual(len(alerts.alerts), 1)

        report_json = export_operational_report(
            period="all",
            format="json",
            current_user={"username": "owner", "role": "owner", "full_name": "Owner"},
            analytics_repo=analytics_repo,
            queue_repo=queue_repo,
        )
        parsed = json.loads(report_json.body.decode("utf-8"))
        self.assertGreaterEqual(parsed["summary"]["snapshot_count"], 1)


if __name__ == "__main__":
    unittest.main()
