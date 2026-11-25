"""
DineSight AI - API Health & Root Tests (Milestone 4)
====================================================
Verifies health check and root index route handlers and route registration.
"""

import os
import sys
import unittest
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.app.api.routes.health import check_health
from backend.app.db.base import Base
from backend.app.main import app, root_index


class TestApiHealth(unittest.TestCase):
    """Test suite for health check and root endpoints."""

    @classmethod
    def setUpClass(cls):
        cls.engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})
        cls.Session = sessionmaker(autocommit=False, autoflush=False, bind=cls.engine)

    def setUp(self):
        Base.metadata.create_all(bind=self.engine)
        self.db: Session = self.Session()

    def tearDown(self):
        self.db.close()
        Base.metadata.drop_all(bind=self.engine)

    def test_01_root_endpoint(self):
        """Verify root_index handler returns project metadata and status."""
        resp = root_index()
        self.assertEqual(resp.status_code, 200)
        import json
        data = json.loads(resp.body.decode("utf-8"))
        self.assertEqual(data["project"], "DineSight AI")
        self.assertEqual(data["status"], "online")
        self.assertEqual(data["version"], "1.0.0")
        self.assertIn("docs_url", data)

    def test_02_health_endpoint(self):
        """Verify check_health validates database connectivity."""
        result = check_health(self.db)
        self.assertEqual(result["status"], "healthy")
        self.assertEqual(result["database"], "connected")
        self.assertEqual(result["app_name"], "DineSight AI Backend")
        self.assertEqual(result["version"], "1.0.0")

    def test_03_route_registration(self):
        """Verify /api/health and / are registered in FastAPI application."""
        all_routes = []
        for r in app.routes:
            if hasattr(r, "path"):
                all_routes.append(r.path)
            elif hasattr(r, "original_router"):
                for sr in r.original_router.routes:
                    all_routes.append(f"{r.include_context.prefix}{sr.path}")

        self.assertIn("/", all_routes)
        self.assertIn("/api/health", all_routes)


if __name__ == "__main__":
    unittest.main()
