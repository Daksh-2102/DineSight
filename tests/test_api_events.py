"""
DineSight AI - API Events Endpoints Tests (Milestone 4)
=======================================================
Verifies event history querying, pagination, and footfall telemetry route handlers.
"""

from datetime import datetime, timezone
import os
import sys
import unittest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.app.api.routes.events import get_events, get_footfall_events
from backend.app.db.base import Base
from backend.app.db.models import RestaurantTable
from backend.app.main import app
from backend.app.repositories.event_repository import EventRepository
from backend.app.repositories.table_repository import TableRepository


class TestApiEvents(unittest.TestCase):
    """Test suite for /api/events route handlers."""

    @classmethod
    def setUpClass(cls):
        cls.engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
        cls.Session = sessionmaker(autocommit=False, autoflush=False, bind=cls.engine)

    def setUp(self):
        Base.metadata.create_all(bind=self.engine)
        self.db: Session = self.Session()
        self.table_repo = TableRepository(self.db)
        self.event_repo = EventRepository(self.db)

        self.table_repo.create_or_update("table_1", "Table 1", 4)
        self.table_repo.create_or_update("table_2", "Table 2", 2)

    def tearDown(self):
        self.db.close()
        Base.metadata.drop_all(bind=self.engine)

    def test_01_get_events_paginated_and_filtered(self):
        """Verify get_events filtering by table_id and current_state."""
        self.event_repo.create_table_event("table_1", "VACANT", "OCCUPIED", occupant_count=3)
        self.event_repo.create_table_event("table_1", "OCCUPIED", "DINING", occupant_count=3, tableware_detected=True)
        self.event_repo.create_table_event("table_2", "VACANT", "OCCUPIED", occupant_count=2)

        # All events
        all_ev = get_events(limit=50, offset=0, event_repo=self.event_repo)
        self.assertEqual(all_ev.total, 3)

        # Filter by table
        t1_ev = get_events(table_id="table_1", limit=50, offset=0, event_repo=self.event_repo)
        self.assertEqual(t1_ev.total, 2)
        self.assertTrue(all(e.table_id == "table_1" for e in t1_ev.items))

        # Filter by state
        dining_ev = get_events(event_type="DINING", limit=50, offset=0, event_repo=self.event_repo)
        self.assertEqual(dining_ev.total, 1)
        self.assertEqual(dining_ev.items[0].current_state, "DINING")

    def test_02_get_footfall_events(self):
        """Verify get_footfall_events returns crossing records."""
        self.event_repo.create_footfall_event("ENTRY", net_occupants=1)
        self.event_repo.create_footfall_event("ENTRY", net_occupants=2)
        self.event_repo.create_footfall_event("EXIT", net_occupants=1)

        resp = get_footfall_events(limit=2, offset=0, event_repo=self.event_repo)
        self.assertEqual(resp.total, 3)
        self.assertEqual(resp.page_size, 2)

    def test_03_route_registration(self):
        """Verify /api/events and /api/events/footfall are registered."""
        routes = [
            f"{r.include_context.prefix}{sr.path}"
            for r in app.routes if hasattr(r, "original_router")
            for sr in r.original_router.routes
        ]
        self.assertIn("/api/events", routes)
        self.assertIn("/api/events/footfall", routes)


if __name__ == "__main__":
    unittest.main()
