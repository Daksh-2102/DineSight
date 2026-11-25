"""
DineSight AI - API Queue Endpoints Tests (Milestone 4)
======================================================
Verifies live queue telemetry, wait statistics, and session history route handlers.
"""

from datetime import datetime, timedelta, timezone
import os
import sys
import unittest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.app.api.routes.queue import (
    get_current_queue,
    get_queue_history,
    get_queue_statistics,
)
from backend.app.db.base import Base
from backend.app.main import app
from backend.app.repositories.queue_repository import QueueRepository
from backend.app.services.live_state_service import LiveStateService


class TestApiQueue(unittest.TestCase):
    """Test suite for /api/queue route handlers."""

    @classmethod
    def setUpClass(cls):
        cls.engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
        cls.Session = sessionmaker(autocommit=False, autoflush=False, bind=cls.engine)

    def setUp(self):
        Base.metadata.create_all(bind=self.engine)
        self.db: Session = self.Session()
        self.queue_repo = QueueRepository(self.db)
        self.live_service = LiveStateService()
        self.live_service.reset()

    def tearDown(self):
        self.live_service.reset()
        self.db.close()
        Base.metadata.drop_all(bind=self.engine)

    def test_01_get_queue_current_offline(self):
        """Verify get_current_queue indicates offline when pipeline is not active."""
        resp = get_current_queue(live_service=self.live_service)
        self.assertFalse(resp.is_live)
        self.assertEqual(resp.current_queue_length, 0)
        self.assertEqual(len(resp.active_waiters), 0)

    def test_02_get_queue_current_live(self):
        """Verify get_current_queue provides live waiters when pipeline is running."""
        self.live_service.update_live_telemetry(
            table_statuses={},
            queue_metrics={
                "current_queue_length": 2,
                "counter_count": 1,
                "total_waiting_count": 3,
                "longest_current_wait_sec": 42.5,
                "current_service_time_sec": 15.0,
                "active_waiters": [
                    {"track_id": 7, "elapsed_sec": 42.5, "confirmed": True, "zone": "queue"},
                    {"track_id": 9, "elapsed_sec": 12.0, "confirmed": True, "zone": "queue"},
                ],
            },
            current_fps=25.0,
        )

        resp = get_current_queue(live_service=self.live_service)
        self.assertTrue(resp.is_live)
        self.assertEqual(resp.current_queue_length, 2)
        self.assertEqual(len(resp.active_waiters), 2)
        self.assertAlmostEqual(resp.longest_current_wait_sec, 42.5)

    def test_03_get_queue_statistics(self):
        """Verify get_queue_statistics computes correct aggregations."""
        now = datetime.now(timezone.utc)
        self.queue_repo.create_session(now - timedelta(seconds=20), now, 20.0)
        self.queue_repo.create_session(now - timedelta(seconds=40), now, 40.0)

        stats = get_queue_statistics(queue_repo=self.queue_repo)
        self.assertEqual(stats.total_completed_sessions, 2)
        self.assertAlmostEqual(stats.avg_waiting_seconds, 30.0)
        self.assertAlmostEqual(stats.min_waiting_seconds, 20.0)
        self.assertAlmostEqual(stats.max_waiting_seconds, 40.0)

    def test_04_get_queue_history(self):
        """Verify get_queue_history returns paginated completed sessions."""
        now = datetime.now(timezone.utc)
        for i in range(5):
            self.queue_repo.create_session(
                now - timedelta(seconds=10 * (i + 1)),
                now,
                10.0 * (i + 1),
            )

        resp = get_queue_history(limit=3, offset=0, queue_repo=self.queue_repo)
        self.assertEqual(resp.total, 5)
        self.assertEqual(resp.page_size, 3)

    def test_05_route_registration(self):
        """Verify queue endpoints are registered in FastAPI."""
        routes = [
            f"{r.include_context.prefix}{sr.path}"
            for r in app.routes if hasattr(r, "original_router")
            for sr in r.original_router.routes
        ]
        self.assertIn("/api/queue/current", routes)
        self.assertIn("/api/queue/statistics", routes)
        self.assertIn("/api/queue/history", routes)


if __name__ == "__main__":
    unittest.main()
