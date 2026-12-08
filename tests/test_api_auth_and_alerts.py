"""
DineSight AI - Role-Based Auth, Alerts, Peak Hours & Report Export Tests
========================================================================
Tests:
1. PBKDF2-HMAC-SHA256 hashing and HS256 JWT token lifecycle.
2. Owner & Manager login, get_current_user, and Owner-only RBAC guards (401/403).
3. Configurable SLA alert thresholds & /api/alerts/active evaluation.
4. Peak hours aggregation, occupancy session duration, and CSV/JSON report export.
5. FastAPI route registration for auth, alerts, peak hours, and export endpoints.
"""

from datetime import datetime, timedelta, timezone
import json
import os
import sys
import unittest
from fastapi import HTTPException
from fastapi.security import HTTPAuthorizationCredentials
from sqlalchemy import create_engine, event
from sqlalchemy.orm import Session, sessionmaker

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.app.api.dependencies import get_current_user, require_role
from backend.app.api.routes.alerts import (
    AlertThresholdSchema,
    get_active_alerts,
    get_alert_thresholds,
    update_alert_thresholds,
)
from backend.app.api.routes.analytics import (
    export_operational_report,
    get_peak_hours,
    get_table_utilization,
)
from backend.app.api.routes.auth import LoginRequest, get_me, list_users, login
from backend.app.db.base import Base
from backend.app.db.models import OccupancySnapshot, TableStateEvent
from backend.app.main import app
from backend.app.repositories.analytics_repository import AnalyticsRepository
from backend.app.repositories.queue_repository import QueueRepository
from backend.app.repositories.table_repository import TableRepository
from backend.app.services.auth_service import (
    create_access_token,
    decode_access_token,
    hash_password,
    seed_default_users,
    verify_password,
)
from backend.app.services.live_state_service import LiveStateService


class TestAuthAlertsAndAnalytics(unittest.TestCase):
    """Test suite for RBAC authentication, configurable alerts, peak hours, and exports."""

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
        seed_default_users(self.db)
        self.table_repo = TableRepository(self.db)
        self.queue_repo = QueueRepository(self.db)
        self.analytics_repo = AnalyticsRepository(self.db)
        self.table_repo.create_or_update("table_1", "Table 1", 4)
        self.table_repo.create_or_update("table_2", "Table 2", 2)
        self.live_service = LiveStateService()
        self.live_service.reset()

    def tearDown(self):
        self.live_service.reset()
        self.db.close()
        Base.metadata.drop_all(bind=self.engine)

    def test_01_password_hashing_and_jwt_primitives(self):
        """Verify salted PBKDF2 hashes and HS256 JWT signature verification."""
        hashed = hash_password("secret_pass")
        self.assertNotIn("secret_pass", hashed)
        self.assertTrue(hashed.startswith("pbkdf2_sha256$"))
        self.assertTrue(verify_password("secret_pass", hashed))
        self.assertFalse(verify_password("wrong_pass", hashed))

        token = create_access_token("owner", "owner", "Restaurant Owner")
        claims = decode_access_token(token)
        self.assertIsNotNone(claims)
        self.assertEqual(claims["sub"], "owner")
        self.assertEqual(claims["role"], "owner")
        self.assertIsNone(decode_access_token(token + "tamper"))

    def test_02_login_and_rbac_enforcement(self):
        """Verify owner & manager login and strict Owner-only RBAC guards (401/403)."""
        with self.assertRaises(HTTPException) as bad_ctx:
            login(LoginRequest(username="owner", password="bad"), db=self.db)
        self.assertEqual(bad_ctx.exception.status_code, 401)

        with self.assertRaises(HTTPException) as unauth_ctx:
            get_current_user(credentials=None)
        self.assertEqual(unauth_ctx.exception.status_code, 401)

        mgr_resp = login(LoginRequest(username="manager", password="manager123"), db=self.db)
        self.assertEqual(mgr_resp.user.role, "manager")
        mgr_claims = get_current_user(
            HTTPAuthorizationCredentials(scheme="Bearer", credentials=mgr_resp.access_token)
        )
        self.assertEqual(get_me(mgr_claims).username, "manager")

        # Manager forbidden from Owner-only dependency
        owner_guard = require_role("owner")
        with self.assertRaises(HTTPException) as forbid_ctx:
            owner_guard(current_user=mgr_claims)
        self.assertEqual(forbid_ctx.exception.status_code, 403)

        own_resp = login(LoginRequest(username="owner", password="owner123"), db=self.db)
        own_claims = get_current_user(
            HTTPAuthorizationCredentials(scheme="Bearer", credentials=own_resp.access_token)
        )
        owner_checked = owner_guard(current_user=own_claims)
        users = list_users(current_user=owner_checked, db=self.db)
        self.assertGreaterEqual(len(users), 2)

    def test_03_alerts_thresholds_and_live_triggers(self):
        """Verify SLA threshold updates and active alert triggering."""
        defaults = get_alert_thresholds(db=self.db)
        self.assertEqual(defaults.high_occupancy_pct, 80.0)

        owner_user = {"username": "owner", "role": "owner", "full_name": "Restaurant Owner"}
        updated = update_alert_thresholds(
            AlertThresholdSchema(high_occupancy_pct=50.0, queue_congestion_count=2, long_wait_sec=30.0),
            current_user=owner_user,
            db=self.db,
        )
        self.assertEqual(updated.high_occupancy_pct, 50.0)

        self.live_service.update_live_telemetry(
            table_statuses={"table_1": {"state": "OCCUPIED"}, "table_2": {"state": "VACANT"}},
            queue_metrics={"current_queue_length": 2, "longest_current_wait_sec": 45.0},
            entrance_metrics={"net_occupants": 4},
            current_fps=28.5,
        )

        active = get_active_alerts(
            db=self.db,
            table_repo=self.table_repo,
            analytics_repo=self.analytics_repo,
            live_service=self.live_service,
        )
        codes = {a.code for a in active.alerts}
        self.assertIn("HIGH_OCCUPANCY", codes)
        self.assertIn("QUEUE_CONGESTION", codes)
        self.assertIn("LONG_QUEUE_WAIT", codes)

    def test_04_peak_hours_duration_and_report_export(self):
        """Verify peak hours aggregation, occupancy duration, and CSV/JSON export."""
        t0 = datetime(2026, 12, 7, 13, 15, 0, tzinfo=timezone.utc)
        self.db.add(
            OccupancySnapshot(
                total_tables=2,
                occupied_tables=2,
                vacant_tables=0,
                occupancy_percentage=100.0,
                queue_length=3,
                recorded_at=t0,
            )
        )
        self.db.add(
            TableStateEvent(
                table_id="table_1",
                previous_state="VACANT",
                current_state="OCCUPIED",
                occupant_count=2,
                tableware_detected=False,
                event_timestamp=t0,
            )
        )
        self.db.add(
            TableStateEvent(
                table_id="table_1",
                previous_state="OCCUPIED",
                current_state="VACANT",
                occupant_count=0,
                tableware_detected=False,
                event_timestamp=t0 + timedelta(seconds=120),
            )
        )
        self.db.commit()

        peak_res = get_peak_hours(analytics_repo=self.analytics_repo)
        self.assertEqual(peak_res.peak_hour_label, "13:00")

        util_res = get_table_utilization(analytics_repo=self.analytics_repo)
        t1 = [t for t in util_res.tables if t.table_id == "table_1"][0]
        self.assertAlmostEqual(t1.avg_occupancy_duration_sec, 120.0, places=1)

        mgr_user = {"username": "manager", "role": "manager", "full_name": "Floor Manager"}
        json_resp = export_operational_report(
            period="all",
            format="json",
            current_user=mgr_user,
            analytics_repo=self.analytics_repo,
            queue_repo=self.queue_repo,
        )
        payload = json.loads(json_resp.body.decode("utf-8"))
        self.assertEqual(payload["period"], "all")
        self.assertEqual(payload["generated_by"], "manager")

        csv_resp = export_operational_report(
            period="all",
            format="csv",
            current_user=mgr_user,
            analytics_repo=self.analytics_repo,
            queue_repo=self.queue_repo,
        )
        self.assertEqual(csv_resp.media_type, "text/csv")

    def test_05_route_registration(self):
        """Verify all new auth, alerts, peak-hours, and export routes are registered."""
        routes = {
            f"{r.include_context.prefix}{sr.path}"
            for r in app.routes
            if hasattr(r, "original_router")
            for sr in r.original_router.routes
        }
        for expected in (
            "/api/auth/login",
            "/api/auth/me",
            "/api/auth/users",
            "/api/alerts/active",
            "/api/alerts/thresholds",
            "/api/analytics/peak-hours",
            "/api/analytics/export",
            "/api/video/status",
            "/api/video/start",
            "/api/video/stop",
        ):
            self.assertIn(expected, routes)


if __name__ == "__main__":
    unittest.main()
