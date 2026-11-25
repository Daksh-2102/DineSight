"""
DineSight AI - API Tables Endpoints Tests (Milestone 4)
=======================================================
Verifies table listing, current state resolution, and event history route handlers.
"""

from datetime import datetime, timezone
import os
import sys
import unittest
from fastapi import HTTPException
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.app.api.routes.tables import (
    get_table,
    get_table_history,
    get_table_states,
    get_tables,
)
from backend.app.db.base import Base
from backend.app.db.models import RestaurantTable, TableStateEvent
from backend.app.main import app
from backend.app.repositories.event_repository import EventRepository
from backend.app.repositories.table_repository import TableRepository
from backend.app.services.live_state_service import LiveStateService


class TestApiTables(unittest.TestCase):
    """Test suite for /api/tables route handlers and business logic."""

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
        self.live_service = LiveStateService()
        self.live_service.reset()

        # Seed test tables
        self.table_repo.create_or_update("table_1", "Table 1 (Foreground)", 4, True)
        self.table_repo.create_or_update("table_2", "Table 2 (Center)", 2, True)

    def tearDown(self):
        self.live_service.reset()
        self.db.close()
        Base.metadata.drop_all(bind=self.engine)

    def test_01_get_all_tables(self):
        """Verify get_tables returns registered tables."""
        tables = get_tables(active_only=True, table_repo=self.table_repo)
        self.assertEqual(len(tables), 2)
        self.assertEqual(tables[0].id, "table_1")
        self.assertEqual(tables[1].id, "table_2")

    def test_02_get_table_states_offline_fallback(self):
        """Verify get_table_states returns latest DB event state when video pipeline is offline."""
        self.event_repo.create_table_event(
            table_id="table_1",
            previous_state="VACANT",
            current_state="OCCUPIED",
            occupant_count=3,
            tableware_detected=False,
        )

        resp = get_table_states(
            table_repo=self.table_repo,
            event_repo=self.event_repo,
            live_service=self.live_service,
        )
        self.assertFalse(resp.is_live)
        self.assertEqual(resp.total_tables, 2)
        self.assertEqual(resp.occupied_tables, 1)
        self.assertEqual(resp.vacant_tables, 1)

        t1_state = next(t for t in resp.tables if t.table_id == "table_1")
        self.assertEqual(t1_state.current_state, "OCCUPIED")
        self.assertEqual(t1_state.occupant_count, 3)

    def test_03_get_table_states_live_telemetry(self):
        """Verify get_table_states prioritizes live telemetry when video pipeline is active."""
        self.live_service.update_live_telemetry(
            table_statuses={
                "table_1": {"state": "DINING", "occupant_count": 4, "tableware_detected": True},
                "table_2": {"state": "VACANT", "occupant_count": 0, "tableware_detected": False},
            },
            current_fps=22.5,
        )

        resp = get_table_states(
            table_repo=self.table_repo,
            event_repo=self.event_repo,
            live_service=self.live_service,
        )
        self.assertTrue(resp.is_live)
        self.assertEqual(resp.occupied_tables, 1)
        t1_state = next(t for t in resp.tables if t.table_id == "table_1")
        self.assertEqual(t1_state.current_state, "DINING")
        self.assertEqual(t1_state.occupant_count, 4)
        self.assertTrue(t1_state.tableware_detected)

    def test_04_get_table_by_id(self):
        """Verify get_table for valid and invalid IDs."""
        table = get_table("table_1", table_repo=self.table_repo)
        self.assertEqual(table.id, "table_1")

        with self.assertRaises(HTTPException) as ctx:
            get_table("nonexistent_table", table_repo=self.table_repo)
        self.assertEqual(ctx.exception.status_code, 404)

    def test_05_get_table_history(self):
        """Verify get_table_history returns paginated transition history."""
        for i in range(4):
            self.event_repo.create_table_event(
                table_id="table_1",
                previous_state="VACANT",
                current_state="OCCUPIED",
                occupant_count=i + 1,
            )

        resp = get_table_history(
            table_id="table_1",
            limit=2,
            offset=0,
            table_repo=self.table_repo,
            event_repo=self.event_repo,
        )
        self.assertEqual(resp.total, 4)
        self.assertEqual(resp.page_size, 2)
        self.assertEqual(len(resp.items), 2)

        # Invalid table ID -> 404
        with self.assertRaises(HTTPException) as ctx:
            get_table_history(
                table_id="unknown_table",
                table_repo=self.table_repo,
                event_repo=self.event_repo,
            )
        self.assertEqual(ctx.exception.status_code, 404)

    def test_06_route_registration(self):
        """Verify table endpoints are registered in FastAPI."""
        routes = [
            f"{r.include_context.prefix}{sr.path}"
            for r in app.routes if hasattr(r, "original_router")
            for sr in r.original_router.routes
        ]
        self.assertIn("/api/tables", routes)
        self.assertIn("/api/tables/states", routes)
        self.assertIn("/api/tables/{table_id}", routes)
        self.assertIn("/api/tables/{table_id}/history", routes)


if __name__ == "__main__":
    unittest.main()
