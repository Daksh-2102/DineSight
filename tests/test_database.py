"""
DineSight AI - Database Layer Unit Tests (Milestone 2)
======================================================
Verifies SQLite ORM models, relational mappings, foreign-key enforcement,
privacy guarantees, transaction rollbacks, and schema lifecycle.
Uses an isolated in-memory SQLite database to ensure the real production
database (data/dinesight.db) is NEVER touched during testing.
"""

from datetime import datetime, timedelta, timezone
import os
import sys
import unittest
from sqlalchemy import create_engine, event, select
from sqlalchemy.engine import Engine
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session, sessionmaker

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.app.db.base import Base
from backend.app.db.models import (
    FootfallEvent,
    OccupancySnapshot,
    QueueSession,
    RestaurantTable,
    TableStateEvent,
)


class TestDatabaseLayer(unittest.TestCase):
    """Test suite for SQLite models, constraints, and sessions."""

    @classmethod
    def setUpClass(cls):
        """Create an isolated in-memory SQLite database for the test suite."""
        cls.test_engine = create_engine(
            "sqlite:///:memory:",
            connect_args={"check_same_thread": False},
        )

        # Enforce foreign key constraints in SQLite
        @event.listens_for(cls.test_engine, "connect")
        def set_sqlite_pragma(dbapi_connection, connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        cls.TestSessionLocal = sessionmaker(
            autocommit=False,
            autoflush=False,
            bind=cls.test_engine,
        )

    def setUp(self):
        """Recreate all tables cleanly before every test method."""
        Base.metadata.create_all(bind=self.test_engine)
        self.db: Session = self.TestSessionLocal()

    def tearDown(self):
        """Close session and drop tables after every test method."""
        self.db.close()
        Base.metadata.drop_all(bind=self.test_engine)

    def test_01_create_all_tables(self):
        """Verify all 5 core tables exist in Base.metadata."""
        table_names = Base.metadata.tables.keys()
        expected_tables = {
            "restaurant_tables",
            "table_state_events",
            "queue_sessions",
            "occupancy_snapshots",
            "footfall_events",
        }
        for table in expected_tables:
            self.assertIn(table, table_names, f"Expected table '{table}' not registered in metadata.")

    def test_02_insert_and_query_restaurant_table(self):
        """Verify inserting and querying a RestaurantTable record."""
        table = RestaurantTable(
            id="table_1",
            table_name="Table 1 (Foreground Dining)",
            max_capacity=4,
            is_active=True,
        )
        self.db.add(table)
        self.db.commit()

        # Query back
        retrieved = self.db.query(RestaurantTable).filter_by(id="table_1").first()
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.id, "table_1")
        self.assertEqual(retrieved.table_name, "Table 1 (Foreground Dining)")
        self.assertEqual(retrieved.max_capacity, 4)
        self.assertTrue(retrieved.is_active)
        self.assertIsInstance(retrieved.created_at, datetime)

    def test_03_table_state_event_relational_mapping(self):
        """Verify TableStateEvent links properly to RestaurantTable via foreign key."""
        table = RestaurantTable(id="table_2", table_name="Table 2 (Center Dining)", max_capacity=2)
        self.db.add(table)
        self.db.commit()

        now = datetime.now(timezone.utc)
        event1 = TableStateEvent(
            table_id="table_2",
            previous_state="VACANT",
            current_state="OCCUPIED",
            occupant_count=2,
            tableware_detected=False,
            event_timestamp=now,
        )
        self.db.add(event1)
        self.db.commit()

        # Verify relationship from event to table
        retrieved_event = self.db.query(TableStateEvent).filter_by(table_id="table_2").first()
        self.assertIsNotNone(retrieved_event)
        self.assertEqual(retrieved_event.current_state, "OCCUPIED")
        self.assertEqual(retrieved_event.table.table_name, "Table 2 (Center Dining)")

        # Verify back-populated relationship from table to events list
        self.assertEqual(len(table.events), 1)
        self.assertEqual(table.events[0].id, retrieved_event.id)

    def test_04_foreign_key_violation_enforced(self):
        """Verify inserting an event referencing a nonexistent table raises IntegrityError."""
        event_invalid = TableStateEvent(
            table_id="nonexistent_table_999",
            previous_state="VACANT",
            current_state="OCCUPIED",
            occupant_count=1,
            tableware_detected=False,
            event_timestamp=datetime.now(timezone.utc),
        )
        self.db.add(event_invalid)
        with self.assertRaises(IntegrityError):
            self.db.commit()
        self.db.rollback()

    def test_05_queue_session_persistence_and_privacy(self):
        """Verify completed QueueSession stores duration and timestamps without personal tracking IDs."""
        entry_time = datetime.now(timezone.utc) - timedelta(seconds=45)
        exit_time = datetime.now(timezone.utc)

        session = QueueSession(
            entered_at=entry_time,
            exited_at=exit_time,
            waiting_duration_seconds=45.0,
        )
        self.db.add(session)
        self.db.commit()

        retrieved = self.db.query(QueueSession).first()
        self.assertIsNotNone(retrieved)
        self.assertAlmostEqual(retrieved.waiting_duration_seconds, 45.0)

        # Privacy verification: verify no tracking ID column exists on the model
        self.assertFalse(hasattr(retrieved, "track_id"))
        self.assertFalse(hasattr(retrieved, "person_id"))
        self.assertFalse(hasattr(retrieved, "customer_id"))

    def test_06_occupancy_snapshot_persistence(self):
        """Verify OccupancySnapshot correctly records aggregate metrics."""
        snapshot = OccupancySnapshot(
            total_tables=5,
            occupied_tables=3,
            vacant_tables=2,
            occupancy_percentage=60.0,
            queue_length=1,
            recorded_at=datetime.now(timezone.utc),
        )
        self.db.add(snapshot)
        self.db.commit()

        retrieved = self.db.query(OccupancySnapshot).first()
        self.assertIsNotNone(retrieved)
        self.assertEqual(retrieved.total_tables, 5)
        self.assertEqual(retrieved.occupied_tables, 3)
        self.assertAlmostEqual(retrieved.occupancy_percentage, 60.0)
        self.assertEqual(retrieved.queue_length, 1)

    def test_07_footfall_event_persistence(self):
        """Verify FootfallEvent stores directional crossings with correct ordering."""
        t1 = datetime.now(timezone.utc) - timedelta(seconds=10)
        t2 = datetime.now(timezone.utc)

        ev1 = FootfallEvent(direction="ENTRY", net_occupants=1, event_timestamp=t1)
        ev2 = FootfallEvent(direction="EXIT", net_occupants=0, event_timestamp=t2)
        self.db.add_all([ev1, ev2])
        self.db.commit()

        events = self.db.query(FootfallEvent).order_by(FootfallEvent.event_timestamp.asc()).all()
        self.assertEqual(len(events), 2)
        self.assertEqual(events[0].direction, "ENTRY")
        self.assertEqual(events[1].direction, "EXIT")

    def test_08_transaction_rollback(self):
        """Verify uncommitted transactions revert cleanly upon rollback."""
        table = RestaurantTable(id="table_rollback_test", table_name="Rollback Table", max_capacity=2)
        self.db.add(table)
        self.db.rollback()  # Explicitly rollback instead of commit

        count = self.db.query(RestaurantTable).filter_by(id="table_rollback_test").count()
        self.assertEqual(count, 0)

    def test_09_cascade_delete(self):
        """Verify deleting a table cascades to remove its associated state transition events."""
        table = RestaurantTable(id="table_to_delete", table_name="Delete Me", max_capacity=2)
        self.db.add(table)
        self.db.commit()

        event1 = TableStateEvent(
            table_id="table_to_delete",
            previous_state="VACANT",
            current_state="OCCUPIED",
            event_timestamp=datetime.now(timezone.utc),
        )
        self.db.add(event1)
        self.db.commit()

        # Delete the table
        self.db.delete(table)
        self.db.commit()

        # Events for table_to_delete should be cascade-deleted
        events_remaining = self.db.query(TableStateEvent).filter_by(table_id="table_to_delete").count()
        self.assertEqual(events_remaining, 0)


if __name__ == "__main__":
    unittest.main()
