"""
DineSight AI - Event Adapter & Service Layer Unit Tests (Milestone 3)
=====================================================================
Verifies that PipelineEventAdapter bridges Phase 3 telemetry to SQLite:
1. No duplicate events logged on static un-transitioned frames.
2. State transitions (VACANT -> OCCUPIED, etc.) correctly logged.
3. Queue sessions persisted anonymously.
4. Periodic occupancy snapshots created according to interval timer.
5. LiveStateService updated atomically.
"""

from datetime import datetime, timedelta, timezone
import os
import sys
import time
import unittest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.app.db.base import Base
from backend.app.db.models import OccupancySnapshot, QueueSession, TableStateEvent
from backend.app.services.event_adapter import PipelineEventAdapter
from backend.app.services.live_state_service import LiveStateService


class DummyQueueSession:
    """Mock for completed QueuePersonSession from QueueMonitor."""

    def __init__(self, entry_time: float, exit_time: float):
        self.entry_time = entry_time
        self.exit_time = exit_time

    def elapsed_wait(self, now: float) -> float:
        return self.exit_time - self.entry_time


class TestEventService(unittest.TestCase):
    """Test suite for event adapter and live state service."""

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
        self.adapter = PipelineEventAdapter(
            db=self.db,
            snapshot_interval_sec=0.1,  # Short interval for fast test validation
            live_service=self.live_service,
        )
        # Pre-seed tables
        self.adapter.seed_tables_if_needed("config/rois.json")

    def tearDown(self):
        self.adapter.reset()
        self.db.close()
        Base.metadata.drop_all(bind=self.engine)

    def test_01_duplicate_frames_do_not_produce_events(self):
        """Verify consecutive frames with unchanged table states do NOT create duplicate events."""
        table_telemetry = {
            "table_1": {"state": "VACANT", "occupant_count": 0, "tableware_detected": False},
            "table_2": {"state": "VACANT", "occupant_count": 0, "tableware_detected": False},
        }

        # Frame 1: initial VACANT state
        res1 = self.adapter.process_telemetry(table_telemetry)
        self.assertEqual(res1["table_events_logged"], 0)

        # Frame 2: same state (unchanged)
        res2 = self.adapter.process_telemetry(table_telemetry)
        self.assertEqual(res2["table_events_logged"], 0)

        # Assert no table events in DB
        total_events = self.db.query(TableStateEvent).count()
        self.assertEqual(total_events, 0)

    def test_02_state_transition_logged(self):
        """Verify state change from VACANT -> OCCUPIED creates exactly 1 event."""
        # Initial frame (VACANT)
        self.adapter.process_telemetry({
            "table_1": {"state": "VACANT", "occupant_count": 0, "tableware_detected": False},
        })

        # Next frame: Patron sits down (VACANT -> OCCUPIED)
        res = self.adapter.process_telemetry({
            "table_1": {"state": "OCCUPIED", "occupant_count": 3, "tableware_detected": False},
        })
        self.assertEqual(res["table_events_logged"], 1)

        # Verify DB record
        ev = self.db.query(TableStateEvent).filter_by(table_id="table_1").first()
        self.assertIsNotNone(ev)
        self.assertEqual(ev.previous_state, "VACANT")
        self.assertEqual(ev.current_state, "OCCUPIED")
        self.assertEqual(ev.occupant_count, 3)

        # Subsequent frames staying OCCUPIED produce 0 new events
        res_repeat = self.adapter.process_telemetry({
            "table_1": {"state": "OCCUPIED", "occupant_count": 3, "tableware_detected": False},
        })
        self.assertEqual(res_repeat["table_events_logged"], 0)
        self.assertEqual(self.db.query(TableStateEvent).count(), 1)

    def test_03_queue_sessions_persisted(self):
        """Verify completed queue sessions are persisted without duplicates."""
        mock_sessions = [
            DummyQueueSession(entry_time=100.0, exit_time=125.0),
            DummyQueueSession(entry_time=110.0, exit_time=140.0),
        ]

        res = self.adapter.process_telemetry(
            table_statuses={"table_1": {"state": "VACANT"}},
            completed_queue_sessions=mock_sessions,
        )
        self.assertEqual(res["queue_sessions_logged"], 2)

        # Verify DB
        sessions = self.db.query(QueueSession).all()
        self.assertEqual(len(sessions), 2)
        self.assertAlmostEqual(sessions[0].waiting_duration_seconds, 25.0)
        self.assertAlmostEqual(sessions[1].waiting_duration_seconds, 30.0)

        # Processing same list again does NOT re-insert
        res2 = self.adapter.process_telemetry(
            table_statuses={"table_1": {"state": "VACANT"}},
            completed_queue_sessions=mock_sessions,
        )
        self.assertEqual(res2["queue_sessions_logged"], 0)
        self.assertEqual(self.db.query(QueueSession).count(), 2)

    def test_04_periodic_occupancy_snapshot(self):
        """Verify snapshots are recorded and respect the snapshot interval."""
        table_statuses = {
            "table_1": {"state": "OCCUPIED"},
            "table_2": {"state": "DINING"},
            "table_3": {"state": "VACANT"},
            "table_4": {"state": "VACANT"},
        }
        queue_metrics = {"current_queue_length": 1}

        # Snapshot 1 on first call
        res1 = self.adapter.process_telemetry(table_statuses, queue_metrics=queue_metrics)
        self.assertEqual(res1["snapshots_logged"], 1)

        # Immediate next call (interval not elapsed) -> 0 snapshots
        res2 = self.adapter.process_telemetry(table_statuses, queue_metrics=queue_metrics)
        self.assertEqual(res2["snapshots_logged"], 0)

        # Wait for interval to elapse
        time.sleep(0.12)
        res3 = self.adapter.process_telemetry(table_statuses, queue_metrics=queue_metrics)
        self.assertEqual(res3["snapshots_logged"], 1)

        # Total snapshots in DB should be 2
        snaps = self.db.query(OccupancySnapshot).all()
        self.assertEqual(len(snaps), 2)
        self.assertAlmostEqual(snaps[0].occupancy_percentage, 50.0)  # 2 of 4 occupied

    def test_05_footfall_entry_and_exit(self):
        """Verify incremental entrance crossings produce footfall records."""
        # Baseline
        self.adapter.process_telemetry(
            table_statuses={},
            entrance_metrics={"total_entries": 1, "total_exits": 0, "net_occupants": 1},
        )
        self.assertEqual(self.adapter.event_repo.get_footfall_events()[1], 1)

        # 2 more entries
        self.adapter.process_telemetry(
            table_statuses={},
            entrance_metrics={"total_entries": 3, "total_exits": 0, "net_occupants": 3},
        )
        self.assertEqual(self.adapter.event_repo.get_footfall_events()[1], 3)

    def test_06_live_state_service_telemetry(self):
        """Verify LiveStateService reflects current telemetry."""
        table_statuses = {"table_1": {"state": "WAITING_FOR_FOOD", "occupant_count": 2}}
        queue_metrics = {"current_queue_length": 3, "active_waiters": []}

        self.adapter.process_telemetry(
            table_statuses=table_statuses,
            queue_metrics=queue_metrics,
            current_fps=24.5,
        )

        overview = self.live_service.get_live_overview()
        self.assertTrue(overview["is_live"])
        self.assertEqual(overview["occupied_tables"], 1)
        self.assertEqual(overview["current_queue_length"], 3)
        self.assertEqual(overview["pipeline_fps"], 24.5)


if __name__ == "__main__":
    unittest.main()
