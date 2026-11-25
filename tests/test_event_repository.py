"""
DineSight AI - Repository Layer Unit Tests (Milestone 3)
=======================================================
Verifies TableRepository, EventRepository, QueueRepository, and AnalyticsRepository
using an isolated in-memory SQLite database.
"""

from datetime import datetime, timedelta, timezone
import os
import sys
import unittest
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.app.db.base import Base
from backend.app.repositories.analytics_repository import AnalyticsRepository
from backend.app.repositories.event_repository import EventRepository
from backend.app.repositories.queue_repository import QueueRepository
from backend.app.repositories.table_repository import TableRepository


class TestRepositories(unittest.TestCase):
    """Test suite for repository CRUD operations and aggregations."""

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
        self.table_repo = TableRepository(self.db)
        self.event_repo = EventRepository(self.db)
        self.queue_repo = QueueRepository(self.db)
        self.analytics_repo = AnalyticsRepository(self.db)

    def tearDown(self):
        self.db.close()
        Base.metadata.drop_all(bind=self.engine)

    def test_01_table_repo_crud(self):
        """Verify table creation, updating, and retrieval."""
        t1 = self.table_repo.create_or_update("table_1", "Table 1", max_capacity=4)
        self.assertEqual(t1.id, "table_1")
        self.assertEqual(t1.max_capacity, 4)

        # Update table capacity
        t1_updated = self.table_repo.create_or_update("table_1", "Table 1 Updated", max_capacity=6)
        self.assertEqual(t1_updated.max_capacity, 6)
        self.assertEqual(t1_updated.table_name, "Table 1 Updated")

        # Query all
        all_tables = self.table_repo.get_all(active_only=True)
        self.assertEqual(len(all_tables), 1)

    def test_02_seed_from_config(self):
        """Verify seeding tables from config/rois.json populates 5 tables."""
        seeded = self.table_repo.seed_from_config("config/rois.json")
        self.assertEqual(len(seeded), 5)
        self.assertEqual(self.table_repo.count_active(), 5)

        # Seed again (idempotent; should not create duplicates)
        seeded_again = self.table_repo.seed_from_config("config/rois.json")
        self.assertEqual(len(seeded_again), 5)
        self.assertEqual(self.table_repo.count_active(), 5)

    def test_03_create_and_get_latest_table_event(self):
        """Verify logging table state events and querying the latest state."""
        self.table_repo.create_or_update("table_1", "Table 1", 4)

        t0 = datetime.now(timezone.utc) - timedelta(minutes=5)
        t1 = datetime.now(timezone.utc)

        self.event_repo.create_table_event("table_1", "VACANT", "OCCUPIED", occupant_count=3, timestamp=t0)
        ev2 = self.event_repo.create_table_event("table_1", "OCCUPIED", "DINING", occupant_count=3, tableware_detected=True, timestamp=t1)

        latest = self.event_repo.get_latest_event_for_table("table_1")
        self.assertIsNotNone(latest)
        self.assertEqual(latest.id, ev2.id)
        self.assertEqual(latest.current_state, "DINING")
        self.assertTrue(latest.tableware_detected)

    def test_04_get_events_pagination_and_filtering(self):
        """Verify paginated event queries and state filtering."""
        self.table_repo.create_or_update("table_1", "Table 1", 4)
        self.table_repo.create_or_update("table_2", "Table 2", 2)

        for i in range(10):
            self.event_repo.create_table_event("table_1", "VACANT", "OCCUPIED", occupant_count=2)
            self.event_repo.create_table_event("table_2", "OCCUPIED", "DINING", occupant_count=1)

        # Query page 1 (limit 5)
        page1, total = self.event_repo.get_events(limit=5, offset=0)
        self.assertEqual(len(page1), 5)
        self.assertEqual(total, 20)

        # Query filtered by table
        t1_events, t1_total = self.event_repo.get_events(table_id="table_1", limit=50)
        self.assertEqual(t1_total, 10)
        self.assertTrue(all(e.table_id == "table_1" for e in t1_events))

    def test_05_footfall_events(self):
        """Verify creating and retrieving footfall crossing events."""
        self.event_repo.create_footfall_event("ENTRY", net_occupants=1)
        self.event_repo.create_footfall_event("ENTRY", net_occupants=2)
        self.event_repo.create_footfall_event("EXIT", net_occupants=1)

        events, total = self.event_repo.get_footfall_events(limit=10)
        self.assertEqual(total, 3)
        self.assertEqual(len(events), 3)

    def test_06_queue_sessions_and_statistics(self):
        """Verify completed QueueSession insertion and aggregate math."""
        # Empty stats baseline
        stats_empty = self.queue_repo.get_statistics()
        self.assertEqual(stats_empty["total_completed_sessions"], 0)
        self.assertEqual(stats_empty["avg_waiting_seconds"], 0.0)

        # Add 3 sessions
        now = datetime.now(timezone.utc)
        self.queue_repo.create_session(now - timedelta(seconds=10), now, 10.0)
        self.queue_repo.create_session(now - timedelta(seconds=20), now, 20.0)
        self.queue_repo.create_session(now - timedelta(seconds=30), now, 30.0)

        stats = self.queue_repo.get_statistics()
        self.assertEqual(stats["total_completed_sessions"], 3)
        self.assertAlmostEqual(stats["avg_waiting_seconds"], 20.0)
        self.assertAlmostEqual(stats["min_waiting_seconds"], 10.0)
        self.assertAlmostEqual(stats["max_waiting_seconds"], 30.0)

    def test_07_snapshots_and_utilization_summary(self):
        """Verify OccupancySnapshot logging and table utilization summary."""
        self.table_repo.create_or_update("table_1", "Table 1", 4)
        self.table_repo.create_or_update("table_2", "Table 2", 2)

        snap = self.analytics_repo.create_snapshot(
            total_tables=2,
            occupied_tables=1,
            vacant_tables=1,
            occupancy_percentage=50.0,
            queue_length=2,
        )
        self.assertEqual(snap.occupancy_percentage, 50.0)

        latest_snap = self.analytics_repo.get_latest_snapshot()
        self.assertIsNotNone(latest_snap)
        self.assertEqual(latest_snap.queue_length, 2)

        # Table utilization
        self.event_repo.create_table_event("table_1", "VACANT", "OCCUPIED", occupant_count=3)
        self.event_repo.create_table_event("table_1", "OCCUPIED", "DINING", occupant_count=3)

        util = self.analytics_repo.get_table_utilization()
        self.assertEqual(len(util), 2)
        t1_util = next(u for u in util if u["table_id"] == "table_1")
        self.assertEqual(t1_util["total_state_transitions"], 2)
        self.assertEqual(t1_util["latest_state"], "DINING")


if __name__ == "__main__":
    unittest.main()
