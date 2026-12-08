"""
DineSight AI - Real CCTV Session Isolation, Capabilities & Math Verification Tests
==================================================================================
Covers:
1. Whitelisted CCTV video source validation and invalid source rejection.
2. Separate calibrated ROI config (config/rois_1796713816471.json) & capabilities.
3. Backward-compatible SQLite migration adding `session_id` while preserving legacy data.
4. Strict isolation between CCTV_1796713816471 and LEGACY_SESSION records.
5. Explicit Unavailable handling for missing queue / entrance regions (never misleading 0).
6. Mathematical Table Utilization %, completed vs. incomplete duration, UNKNOWN exclusion, & exports.
7. Video playback control state transitions & Owner/Manager RBAC guards.
"""

from datetime import datetime, timedelta, timezone
import json
import os
import sqlite3
import tempfile
import unittest
from fastapi import HTTPException
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.api.routes.analytics import (
    export_operational_report,
    get_analytics_overview,
    get_table_utilization,
)
from backend.app.api.routes.events import get_events, get_footfall_events
from backend.app.api.routes.queue import get_current_queue, get_queue_statistics
from backend.app.api.routes.sessions import delete_session, list_sessions
from backend.app.api.routes.tables import get_table_states, get_tables
from backend.app.api.routes.video import (
    StartPipelineRequest,
    get_video_rois,
    get_video_sources,
    start_vision_pipeline,
)
from backend.app.core.pipeline_worker import VisionPipelineWorker
from backend.app.core.roi_manager import ROIManager
from backend.app.core.video_catalog import load_roi_capabilities, resolve_video_source
from backend.app.db.connection import _apply_sqlite_migrations
from backend.app.db.models import Base, RestaurantTable
from backend.app.repositories.analytics_repository import AnalyticsRepository
from backend.app.repositories.event_repository import EventRepository
from backend.app.repositories.queue_repository import QueueRepository
from backend.app.repositories.session_repository import SessionRepository
from backend.app.repositories.table_repository import TableRepository
from backend.app.services.event_adapter import PipelineEventAdapter
from backend.app.services.live_state_service import LiveStateService


class TestCCTVSessionWorkflow(unittest.TestCase):
    def setUp(self):
        self.engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
        Base.metadata.create_all(bind=self.engine)
        SessionLocal = sessionmaker(bind=self.engine)
        self.db = SessionLocal()
        self.live_service = LiveStateService()
        self.live_service.reset()

    def tearDown(self):
        self.live_service.reset()
        self.db.close()
        self.engine.dispose()

    def test_01_catalog_validation_and_invalid_source_rejection(self):
        """Ensure only whitelisted catalog sources resolve and arbitrary paths fail safely."""
        sources_resp = get_video_sources()
        ids = {s["source_id"] for s in sources_resp["sources"]}
        self.assertIn("cctv_1796713816471", ids)
        self.assertIn("sample_restaurant", ids)

        if os.path.exists("1796713816471.mp4"):
            resolved = resolve_video_source("cctv_1796713816471")
            self.assertEqual(resolved["roi_config_path"], "config/rois_1796713816471.json")
            self.assertEqual(len(resolved["table_ids"]), 6)
            self.assertFalse(resolved["queue_supported"])
            self.assertFalse(resolved["entrance_supported"])

        with self.assertRaises(ValueError):
            resolve_video_source("../../etc/passwd")

        with self.assertRaises(HTTPException) as ctx:
            start_vision_pipeline(
                payload=StartPipelineRequest(source_id="arbitrary_untrusted_file"),
                current_user={"username": "owner", "role": "owner"},
            )
        self.assertEqual(ctx.exception.status_code, 400)

    def test_02_calibrated_roi_1796713816471_and_capabilities(self):
        """Verify calibrated 6-table ROI file parses cleanly and marks queue/entrance unavailable."""
        roi_path = "config/rois_1796713816471.json"
        self.assertTrue(os.path.exists(roi_path))
        roi_mgr = ROIManager(roi_path, association_mode="hybrid")
        self.assertEqual(sorted(roi_mgr.tables.keys()), ["T1", "T2", "T3", "T4", "T5", "T6"])
        self.assertIsNone(roi_mgr.queue_region)
        self.assertIsNone(roi_mgr.entrance_region)

        caps = load_roi_capabilities(roi_path)
        self.assertFalse(caps["queue_supported"])
        self.assertFalse(caps["entrance_supported"])

        rois_api = get_video_rois(
            session_id="CCTV_1796713816471",
            live_service=self.live_service,
            db=self.db,
        )
        self.assertEqual(len(rois_api["tables"]), 6)
        self.assertFalse(rois_api["queue_supported"])
        self.assertFalse(rois_api["entrance_supported"])
        self.assertIsNone(rois_api["queue_polygon"])
        self.assertIsNone(rois_api["entrance_polygon"])

    def test_03_backward_compatible_sqlite_migration(self):
        """Verify migrating a legacy SQLite DB adds `session_id` without deleting old rows."""
        fd, tmp_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        try:
            conn = sqlite3.connect(tmp_path)
            conn.execute(
                """
                CREATE TABLE table_state_events (
                    id INTEGER PRIMARY KEY AUTOINCREMENT,
                    table_id TEXT NOT NULL,
                    event_timestamp DATETIME NOT NULL,
                    previous_state TEXT NOT NULL,
                    current_state TEXT NOT NULL,
                    occupant_count INTEGER DEFAULT 0,
                    tableware_detected BOOLEAN DEFAULT 0
                )
                """
            )
            conn.execute(
                "INSERT INTO table_state_events (table_id, event_timestamp, previous_state, current_state, occupant_count) "
                "VALUES ('table_1', '2026-01-01 12:00:00', 'VACANT', 'OCCUPIED', 2)"
            )
            conn.commit()
            conn.close()

            mig_engine = create_engine(f"sqlite:///{tmp_path}", connect_args={"check_same_thread": False})
            _apply_sqlite_migrations(mig_engine)
            mig_engine.dispose()

            conn = sqlite3.connect(tmp_path)
            cols = [row[1] for row in conn.execute("PRAGMA table_info(table_state_events)").fetchall()]
            self.assertIn("session_id", cols)
            row = conn.execute("SELECT table_id, session_id FROM table_state_events").fetchone()
            self.assertEqual(row, ("table_1", "LEGACY_SESSION"))
            conn.close()
        finally:
            if os.path.exists(tmp_path):
                os.remove(tmp_path)

    def test_04_session_isolation_and_safe_cleanup(self):
        """Ensure LEGACY_SESSION and CCTV_1796713816471 stay completely isolated."""
        tbl_repo = TableRepository(self.db)
        tbl_repo.seed_from_config("config/rois.json")
        tbl_repo.seed_from_config("config/rois_1796713816471.json")

        ev_repo = EventRepository(self.db)
        an_repo = AnalyticsRepository(self.db)
        sess_repo = SessionRepository(self.db)

        t0 = datetime(2026, 12, 7, 13, 34, 27, tzinfo=timezone.utc)

        # Legacy record on table_1
        ev_repo.create_table_event("table_1", "VACANT", "OCCUPIED", occupant_count=3, timestamp=t0, session_id="LEGACY_SESSION")
        an_repo.create_snapshot(5, 1, 4, 20.0, queue_length=2, recorded_at=t0, session_id="LEGACY_SESSION")

        # New CCTV record on T2, T4, T5
        sess_repo.upsert_session(
            session_id="CCTV_1796713816471",
            video_source="1796713816471.mp4",
            roi_config_path="config/rois_1796713816471.json",
            queue_supported=False,
            entrance_supported=False,
            status="COMPLETED",
        )
        sess_repo.update_progress("CCTV_1796713816471", 100, 0, 0, 100.0, 10.0, 60.0, 3, "COMPLETED", True)
        ev_repo.create_table_event("T2", "VACANT", "OCCUPIED", occupant_count=2, timestamp=t0 + timedelta(seconds=5), session_id="CCTV_1796713816471")
        an_repo.create_snapshot(6, 1, 5, 16.7, queue_length=0, recorded_at=t0 + timedelta(seconds=10), session_id="CCTV_1796713816471")

        # Verify session listing includes both and filters properly
        sess_list = list_sessions(session_repo=sess_repo, live_service=self.live_service, db=self.db)
        listed_ids = {s["session_id"] for s in sess_list["sessions"]}
        self.assertIn("CCTV_1796713816471", listed_ids)
        self.assertIn("LEGACY_SESSION", listed_ids)

        # Tables endpoint filters to T1-T6 for CCTV_1796713816471 vs table_1-5 for LEGACY_SESSION
        new_tables = get_table_states(
            session_id="CCTV_1796713816471",
            table_repo=tbl_repo,
            event_repo=ev_repo,
            live_service=self.live_service,
        )
        self.assertEqual([t.table_id for t in new_tables.tables], ["T1", "T2", "T3", "T4", "T5", "T6"])
        self.assertEqual(new_tables.occupied_tables, 1)

        old_tables = get_table_states(
            session_id="LEGACY_SESSION",
            table_repo=tbl_repo,
            event_repo=ev_repo,
            live_service=self.live_service,
        )
        self.assertEqual(len(old_tables.tables), 5)
        self.assertTrue(all(t.table_id.startswith("table_") for t in old_tables.tables))

        # Events stay strictly separated
        new_evs = get_events(session_id="CCTV_1796713816471", event_repo=ev_repo, live_service=self.live_service)
        self.assertEqual(new_evs.total, 1)
        self.assertEqual(new_evs.items[0].table_id, "T2")

        # Confirm deletion guard & LEGACY_SESSION protection
        with self.assertRaises(HTTPException) as ctx1:
            delete_session("CCTV_1796713816471", confirm=False, current_user={"username": "owner", "role": "owner"}, session_repo=sess_repo)
        self.assertEqual(ctx1.exception.status_code, 400)

        with self.assertRaises(HTTPException) as ctx2:
            delete_session("LEGACY_SESSION", confirm=True, current_user={"username": "owner", "role": "owner"}, session_repo=sess_repo)
        self.assertEqual(ctx2.exception.status_code, 403)

        # Safe deletion removes only CCTV_1796713816471 rows, keeping LEGACY_SESSION untouched
        del_res = delete_session("CCTV_1796713816471", confirm=True, current_user={"username": "owner", "role": "owner"}, session_repo=sess_repo)
        self.assertEqual(del_res["table_events_deleted"], 1)
        old_evs, _ = ev_repo.get_events(session_id="LEGACY_SESSION")
        self.assertEqual(len(old_evs), 1)

    def test_05_unavailable_queue_and_entrance_semantics(self):
        """Ensure Unavailable capabilities return explicit flags/None instead of misleading 0."""
        sess_repo = SessionRepository(self.db)
        tbl_repo = TableRepository(self.db)
        q_repo = QueueRepository(self.db)
        ev_repo = EventRepository(self.db)
        an_repo = AnalyticsRepository(self.db)

        tbl_repo.seed_from_config("config/rois_1796713816471.json")
        sess_repo.upsert_session(
            session_id="CCTV_1796713816471",
            video_source="1796713816471.mp4",
            roi_config_path="config/rois_1796713816471.json",
            queue_supported=False,
            entrance_supported=False,
            status="COMPLETED",
        )

        q_curr = get_current_queue(session_id="CCTV_1796713816471", live_service=self.live_service, queue_repo=q_repo)
        self.assertFalse(q_curr.available)
        self.assertIsNone(q_curr.current_queue_length)

        q_stats = get_queue_statistics(session_id="CCTV_1796713816471", queue_repo=q_repo, live_service=self.live_service)
        self.assertFalse(q_stats.available)
        self.assertIsNone(q_stats.avg_waiting_seconds)

        ov = get_analytics_overview(
            session_id="CCTV_1796713816471",
            table_repo=tbl_repo,
            queue_repo=q_repo,
            analytics_repo=an_repo,
            live_service=self.live_service,
        )
        self.assertFalse(ov.queue_supported)
        self.assertFalse(ov.entrance_supported)
        self.assertIsNone(ov.current_queue_length)
        self.assertIsNone(ov.net_in_building)

        ff = get_footfall_events(session_id="CCTV_1796713816471", event_repo=ev_repo, live_service=self.live_service)
        self.assertEqual(ff.total, 0)

    def test_06_section9_utilization_turnover_and_export_math(self):
        """Validate Table Utilization %, Completed Avg Stay, UNKNOWN exclusion, & CSV/JSON export."""
        tbl_repo = TableRepository(self.db)
        tbl_repo.seed_from_config("config/rois_1796713816471.json")
        ev_repo = EventRepository(self.db)
        q_repo = QueueRepository(self.db)
        an_repo = AnalyticsRepository(self.db)
        sess_repo = SessionRepository(self.db)

        t0 = datetime(2026, 12, 7, 13, 0, 0, tzinfo=timezone.utc)
        sess_repo.upsert_session(
            session_id="CCTV_1796713816471",
            video_source="1796713816471.mp4",
            roi_config_path="config/rois_1796713816471.json",
            queue_supported=False,
            entrance_supported=False,
            status="COMPLETED",
        )
        sess_repo.update_progress("CCTV_1796713816471", 600, 0, 0, 100.0, 10.0, 50.0, 2, "COMPLETED", True)

        # T2: occupied 30s -> vacant (1 completed session = 30.0s, util 30.0%)
        ev_repo.create_table_event("T2", "VACANT", "OCCUPIED", 2, timestamp=t0 + timedelta(seconds=10), session_id="CCTV_1796713816471")
        ev_repo.create_table_event("T2", "OCCUPIED", "VACANT", 0, timestamp=t0 + timedelta(seconds=40), session_id="CCTV_1796713816471")
        # Brief UNKNOWN interval at 50s -> should NOT count as occupied
        ev_repo.create_table_event("T2", "VACANT", "UNKNOWN", 0, timestamp=t0 + timedelta(seconds=50), session_id="CCTV_1796713816471")
        ev_repo.create_table_event("T2", "UNKNOWN", "VACANT", 0, timestamp=t0 + timedelta(seconds=70), session_id="CCTV_1796713816471")

        # T4: occupied from 40s until video end at 100s (0 completed, 1 incomplete = 60.0s, util 60.0%)
        ev_repo.create_table_event("T4", "VACANT", "OCCUPIED", 3, timestamp=t0 + timedelta(seconds=40), session_id="CCTV_1796713816471")
        an_repo.create_snapshot(6, 1, 5, 16.7, 0, recorded_at=t0 + timedelta(seconds=100), session_id="CCTV_1796713816471")

        util_resp = get_table_utilization(
            session_id="CCTV_1796713816471",
            analytics_repo=an_repo,
            live_service=self.live_service,
        )
        by_id = {t.table_id: t for t in util_resp.tables}
        self.assertAlmostEqual(by_id["T2"].utilization_pct, 30.0, places=1)
        self.assertEqual(by_id["T2"].completed_occupancy_sessions, 1)
        self.assertAlmostEqual(by_id["T2"].avg_occupancy_duration_sec, 30.0, places=1)
        self.assertTrue(by_id["T2"].avg_completed_duration_available)

        self.assertAlmostEqual(by_id["T4"].utilization_pct, 60.0, places=1)
        self.assertEqual(by_id["T4"].completed_occupancy_sessions, 0)
        self.assertEqual(by_id["T4"].incomplete_occupancy_sessions, 1)
        self.assertFalse(by_id["T4"].avg_completed_duration_available)

        # Overall utilization = (30 + 60) / (100 * 6) * 100 = 15.0%
        self.assertAlmostEqual(util_resp.overall_utilization_pct, 15.0, places=1)

        # Export JSON reflects Unavailable queue & exact summary
        json_resp = export_operational_report(
            period="all",
            format="json",
            session_id="CCTV_1796713816471",
            current_user={"username": "manager1", "role": "manager"},
            analytics_repo=an_repo,
            queue_repo=q_repo,
            live_service=self.live_service,
        )
        payload = json.loads(json_resp.body.decode("utf-8"))
        self.assertEqual(payload["session_id"], "CCTV_1796713816471")
        self.assertFalse(payload["capabilities"]["queue_supported"])
        self.assertIsNone(payload["summary"]["avg_queue_wait_sec"])
        self.assertAlmostEqual(payload["summary"]["overall_utilization_pct"], 15.0, places=1)

    def test_07_worker_pause_resume_restart_controls(self):
        """Verify pause/resume/restart flags on VisionPipelineWorker without launching full inference."""
        worker = VisionPipelineWorker(
            video_source="1796713816471.mp4",
            rois_path="config/rois_1796713816471.json",
            session_id="CCTV_TEST_CTRL",
            loop=False,
        )
        worker._is_active = True
        worker._stop_event.clear()

        worker.pause()
        self.assertTrue(worker.is_paused())
        self.assertTrue(worker.live_service.get_runtime_telemetry()["is_paused"])

        worker.resume()
        self.assertFalse(worker.is_paused())
        self.assertFalse(worker.live_service.get_runtime_telemetry()["is_paused"])

        worker.restart()
        self.assertTrue(worker._restart_requested)


if __name__ == "__main__":
    unittest.main(verbosity=2)
