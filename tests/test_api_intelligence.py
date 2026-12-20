"""
DineSight AI - Phase H Intelligence API, RBAC, DB Isolation & End-to-End Tests
==============================================================================
Verifies:
1. /api/intelligence/* FastAPI route registration and 401/403 RBAC enforcement.
2. Safe manifest video catalog validation and rejection of arbitrary/traversal IDs.
3. SQLite isolation (`intelligence_evaluations` vs operational `table_state_events`).
4. End-to-end API route execution across both a restaurant video (`ccvt3`)
   and a non-restaurant video (`sample_pedestrians`).
5. Batch results, status, annotated MP4 response, and CSV/JSON export endpoints.
"""

import os
import sys
import unittest
from fastapi import HTTPException
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.app.api.dependencies import get_current_user, require_role
from backend.app.api.routes.intelligence import (
    ClassifyVideoRequest,
    classify_single_video,
    download_annotated_video,
    export_batch_results,
    get_batch_results,
    get_batch_status,
    get_intelligence_result,
    list_intelligence_results,
    list_intelligence_videos,
)
from backend.app.db.base import Base
from backend.app.db.models import IntelligenceEvaluationRecord, TableStateEvent
from backend.app.main import app


class TestApiIntelligence(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = create_engine("sqlite:///:memory:", connect_args={"check_same_thread": False})

        @event.listens_for(cls.engine, "connect")
        def set_sqlite_pragma(dbapi_connection, connection_record):
            cursor = dbapi_connection.cursor()
            cursor.execute("PRAGMA foreign_keys=ON")
            cursor.close()

        Base.metadata.create_all(bind=cls.engine)
        cls.Session = sessionmaker(autocommit=False, autoflush=False, bind=cls.engine)
        cls.owner_user = {"username": "owner", "role": "owner", "full_name": "Restaurant Owner"}
        cls.manager_user = {"username": "manager", "role": "manager", "full_name": "Floor Manager"}
        cls.guest_user = {"username": "viewer", "role": "guest", "full_name": "Guest"}

    @classmethod
    def tearDownClass(cls):
        cls.engine.dispose()

    def test_01_route_registration_and_rbac_enforcement(self):
        """Verify /api/intelligence/* routes are registered and enforce 401/403 RBAC."""
        paths = {
            f"{r.include_context.prefix}{sr.path}"
            for r in app.routes if hasattr(r, "original_router")
            for sr in r.original_router.routes
        } | {getattr(r, "path", None) for r in app.routes if getattr(r, "path", None)}
        expected = {
            "/api/intelligence/videos",
            "/api/intelligence/classify",
            "/api/intelligence/results",
            "/api/intelligence/results/{video_id}",
            "/api/intelligence/batch/start",
            "/api/intelligence/batch/status",
            "/api/intelligence/batch/results",
            "/api/intelligence/batch/export",
            "/api/intelligence/annotated-video/{video_id}",
            "/api/intelligence/annotated-stream/{video_id}",
        }
        self.assertTrue(expected.issubset(paths))

        # Unauthenticated credential check -> 401
        with self.assertRaises(HTTPException) as ctx401:
            get_current_user(credentials=None)
        self.assertEqual(ctx401.exception.status_code, 401)

        # Non-owner/manager role check -> 403
        checker = require_role("owner", "manager")
        with self.assertRaises(HTTPException) as ctx403:
            checker(current_user=self.guest_user)
        self.assertEqual(ctx403.exception.status_code, 403)

        # Owner & Manager allowed cleanly
        self.assertEqual(checker(current_user=self.owner_user)["role"], "owner")
        cat = list_intelligence_videos(current_user=self.manager_user)
        self.assertGreaterEqual(cat["count"], 11)

    def test_02_invalid_video_id_rejected(self):
        """Path traversal and unknown video_ids fail cleanly with 400 or 404."""
        db = self.Session()
        try:
            with self.assertRaises(HTTPException) as ctx400:
                classify_single_video(
                    ClassifyVideoRequest(video_id="../secret.mp4"),
                    db=db,
                    current_user=self.owner_user,
                )
            self.assertEqual(ctx400.exception.status_code, 400)

            with self.assertRaises(HTTPException) as ctx404:
                classify_single_video(
                    ClassifyVideoRequest(video_id="nonexistent_video_999"),
                    db=db,
                    current_user=self.owner_user,
                )
            self.assertEqual(ctx404.exception.status_code, 404)
        finally:
            db.close()

    def test_03_e2e_restaurant_and_non_restaurant_and_db_isolation(self):
        """Run API classification on both restaurant (ccvt3) and non-restaurant (sample_pedestrians) clips."""
        db = self.Session()
        try:
            ops_before = db.query(TableStateEvent).count()

            # 1. Restaurant clip (ccvt3)
            res_rest = classify_single_video(
                ClassifyVideoRequest(video_id="ccvt3", max_annotated_frames=10),
                db=db,
                current_user=self.owner_user,
            )
            self.assertEqual(res_rest["scene_label"], "RESTAURANT")
            self.assertEqual(res_rest["occupancy_label"], "EMPTY")
            self.assertTrue(res_rest["has_annotated_video"])

            # 2. Non-restaurant clip (pedestrians_surveillance.mp4)
            res_non = classify_single_video(
                ClassifyVideoRequest(video_id="sample_pedestrians", max_annotated_frames=10),
                db=db,
                current_user=self.manager_user,
            )
            self.assertEqual(res_non["scene_label"], "NON_RESTAURANT")
            self.assertEqual(res_non["occupancy_label"], "NOT_APPLICABLE")

            # 3. Verify SQLite isolation & persistence queries
            intel_count = db.query(IntelligenceEvaluationRecord).count()
            ops_after = db.query(TableStateEvent).count()
            self.assertGreaterEqual(intel_count, 2)
            self.assertEqual(ops_before, ops_after)

            all_items = list_intelligence_results(db=db, current_user=self.manager_user)
            self.assertGreaterEqual(len(all_items["items"]), 2)
            detail = get_intelligence_result("ccvt3", db=db, current_user=self.manager_user)
            self.assertEqual(detail["video_id"], "ccvt3")

            # 4. Verify FileResponse annotated MP4 handler
            mp4_resp = download_annotated_video("ccvt3")
            self.assertTrue(os.path.exists(mp4_resp.path))
        finally:
            db.close()

    def test_04_batch_results_and_exports(self):
        """Verify batch status, combined results, and CSV/JSON export handlers."""
        st = get_batch_status(current_user=self.manager_user)
        self.assertIn("status", st)

        res = get_batch_results(current_user=self.manager_user)
        self.assertIn("available", res)
        if res.get("available"):
            csv_resp = export_batch_results(format="csv", current_user=self.owner_user)
            self.assertEqual(csv_resp.media_type, "text/csv")
            self.assertIn(b"video_id", csv_resp.body)

            json_resp = export_batch_results(format="json", current_user=self.manager_user)
            self.assertEqual(json_resp.media_type, "application/json")
            self.assertIn(b"scene_metrics", json_resp.body)


if __name__ == "__main__":
    unittest.main(verbosity=2)
