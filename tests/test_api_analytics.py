"""
DineSight AI - API Analytics Endpoints Tests (Milestone 4)
==========================================================
Verifies operational KPI overviews, longitudinal snapshots, and table utilization.
"""

from datetime import datetime, timezone
import os
import sys
import unittest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.app.api.routes.analytics import (
    get_analytics_overview,
    get_occupancy_history,
    get_table_utilization,
)
from backend.app.db.base import Base
from backend.app.main import app
from backend.app.repositories.analytics_repository import AnalyticsRepository
from backend.app.repositories.event_repository import EventRepository
from backend.app.repositories.queue_repository import QueueRepository
from backend.app.repositories.table_repository import TableRepository
from backend.app.services.live_state_service import LiveStateService


class TestApiAnalytics(unittest.TestCase):
    """Test suite for /api/analytics route handlers."""

    @classmethod
    def setUpClass(cls):
        cls.engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
        cls.Session = sessionmaker(autocommit=False, autoflush=False, bind=cls.engine)

    def setUp(self):
        Base.metadata.create_all(bind=self.engine)
        self.db: Session = self.Session()
        self.table_repo = TableRepository(self.db)
        self.event_repo = EventRepository(self.db)
        self.queue_repo = QueueRepository(self.db)
        self.analytics_repo = AnalyticsRepository(self.db)
        self.live_service = LiveStateService()
        self.live_service.reset()

        self.table_repo.create_or_update("table_1", "Table 1", 4)
        self.table_repo.create_or_update("table_2", "Table 2", 2)

    def tearDown(self):
        self.live_service.reset()
        self.db.close()
        Base.metadata.drop_all(bind=self.engine)

    def test_01_get_analytics_overview_offline(self):
        """Verify get_analytics_overview returns offline fallback metrics."""
        overview = get_analytics_overview(
            table_repo=self.table_repo,
            queue_repo=self.queue_repo,
            analytics_repo=self.analytics_repo,
            live_service=self.live_service,
        )
        self.assertEqual(overview.pipeline_status, "OFFLINE")
        self.assertEqual(overview.total_tables, 2)
        self.assertEqual(overview.occupied_tables, 0)
        self.assertEqual(overview.vacant_tables, 2)
        self.assertAlmostEqual(overview.occupancy_percentage, 0.0)

    def test_02_get_analytics_overview_live(self):
        """Verify get_analytics_overview reflects active video processing metrics."""
        self.live_service.update_live_telemetry(
            table_statuses={
                "table_1": {"state": "DINING"},
                "table_2": {"state": "VACANT"},
            },
            queue_metrics={"current_queue_length": 2},
            entrance_metrics={"net_occupants": 5},
            current_fps=25.0,
        )

        overview = get_analytics_overview(
            table_repo=self.table_repo,
            queue_repo=self.queue_repo,
            analytics_repo=self.analytics_repo,
            live_service=self.live_service,
        )
        self.assertEqual(overview.pipeline_status, "RUNNING")
        self.assertEqual(overview.total_tables, 2)
        self.assertEqual(overview.occupied_tables, 1)
        self.assertAlmostEqual(overview.occupancy_percentage, 50.0)
        self.assertEqual(overview.current_queue_length, 2)
        self.assertEqual(overview.net_in_building, 5)

    def test_03_get_occupancy_history(self):
        """Verify get_occupancy_history returns historical snapshots."""
        self.analytics_repo.create_snapshot(2, 1, 1, 50.0, queue_length=1)
        self.analytics_repo.create_snapshot(2, 2, 0, 100.0, queue_length=2)

        resp = get_occupancy_history(limit=10, offset=0, analytics_repo=self.analytics_repo)
        self.assertEqual(resp.total, 2)
        self.assertEqual(len(resp.items), 2)

    def test_04_get_table_utilization(self):
        """Verify get_table_utilization computes transition stats."""
        self.event_repo.create_table_event("table_1", "VACANT", "OCCUPIED")
        self.event_repo.create_table_event("table_1", "OCCUPIED", "DINING")

        resp = get_table_utilization(analytics_repo=self.analytics_repo)
        self.assertEqual(len(resp.tables), 2)
        t1 = next(t for t in resp.tables if t.table_id == "table_1")
        self.assertEqual(t1.total_state_transitions, 2)
        self.assertEqual(t1.latest_state, "DINING")

    def test_05_route_registration(self):
        """Verify analytics endpoints are registered in FastAPI."""
        routes = [
            f"{r.include_context.prefix}{sr.path}"
            for r in app.routes if hasattr(r, "original_router")
            for sr in r.original_router.routes
        ]
        self.assertIn("/api/analytics/overview", routes)
        self.assertIn("/api/analytics/occupancy", routes)
        self.assertIn("/api/analytics/table-utilization", routes)


if __name__ == "__main__":
    unittest.main()
