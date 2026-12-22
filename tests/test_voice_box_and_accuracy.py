"""
DineSight AI - Tests for IoT Table Voice Box (Point 6), Service Desk Tracking (Point 3),
and Accuracy Regressions (Temporal Toe-Clip & Waiter-Reaching Behavior Guards).
"""

from datetime import datetime, timedelta, timezone
import os
import tempfile
import unittest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from backend.app.core.roi_manager import RegionOfInterest
from backend.app.core.supervisor.pose_behavior_analyzer import PoseBehaviorAnalyzer
from backend.app.core.supervisor.temporal_event_engine import TemporalEventEngine
from backend.app.core.supervisor.voice_box import parse_voice_command
from backend.app.core.supervisor.waiter_analytics import compute_waiter_service_metrics
from backend.app.db.base import Base
from backend.app.db.connection import get_db
from backend.app.db.models import OperationalIncidentRecord, TemporalEventRecord
from backend.app.main import app
from backend.app.services.auth_service import create_access_token, hash_password
from backend.app.db.models import UserAccount


class _DeskAndTableROI:
    def __init__(self):
        self.tables = {
            "T1": RegionOfInterest("T1", "Table 1", [[0.08, 0.25], [0.30, 0.25], [0.30, 0.55], [0.08, 0.55]], "table"),
            "T3": RegionOfInterest("T3", "Table 3 Foreground", [[0.10, 0.75], [0.27, 0.75], [0.27, 0.99], [0.10, 0.99]], "table"),
        }
        self.counter_region = RegionOfInterest(
            "counter_zone", "Service Desk", [[0.65, 0.15], [0.90, 0.15], [0.90, 0.45], [0.65, 0.45]], "service"
        )
        self.service_zones = {}

    def find_table_for_point(self, pt, w, h):
        for tid, roi in self.tables.items():
            if roi.contains_point(pt, w, h):
                return tid
        return None


class TestVoiceBoxServiceDeskAndAccuracy(unittest.TestCase):
    def setUp(self):
        fd, self.db_path = tempfile.mkstemp(suffix=".db")
        os.close(fd)
        self.engine = create_engine(f"sqlite:///{self.db_path}", connect_args={"check_same_thread": False})
        Base.metadata.create_all(bind=self.engine)
        self.SessionLocal = sessionmaker(bind=self.engine)

        db = self.SessionLocal()
        db.add(UserAccount(username="mgr_vb", password_hash=hash_password("pass"), role="manager", full_name="Mgr"))
        db.add(UserAccount(username="own_vb", password_hash=hash_password("pass"), role="owner", full_name="Own"))
        db.add(UserAccount(username="adm_vb", password_hash=hash_password("pass"), role="administrator", full_name="Adm"))
        db.commit()
        db.close()

        def _override_get_db():
            s = self.SessionLocal()
            try:
                yield s
            finally:
                s.close()

        app.dependency_overrides[get_db] = _override_get_db
        self.client = TestClient(app)
        self.mgr_headers = {"Authorization": f"Bearer {create_access_token('mgr_vb', 'manager', 'Mgr')}"}
        self.adm_headers = {"Authorization": f"Bearer {create_access_token('adm_vb', 'administrator', 'Adm')}"}

    def tearDown(self):
        app.dependency_overrides.clear()
        self.engine.dispose()
        if os.path.exists(self.db_path):
            os.remove(self.db_path)

    def test_01_voice_box_nlu_orders_and_complaints(self):
        ord_res = parse_voice_command("We would like two burgers and one cola please")
        self.assertEqual(ord_res["intent"], "ORDER_ITEM")
        self.assertEqual(ord_res["priority"], "high")
        names = {it["item"]: it["qty"] for it in ord_res["items"]}
        self.assertEqual(names.get("burger"), 2)
        self.assertEqual(names.get("cola"), 1)

        bill_res = parse_voice_command("Can we get the bill please?")
        self.assertEqual(bill_res["intent"], "REQUEST_BILL")

        comp_res = parse_voice_command("We have been waiting too long, call the manager")
        self.assertEqual(comp_res["intent"], "SERVICE_COMPLAINT")
        self.assertEqual(comp_res["priority"], "urgent")

    def test_02_voice_box_api_lifecycle_and_complaint_escalation(self):
        # RBAC check
        unauth = self.client.get("/api/voice-box/devices")
        self.assertEqual(unauth.status_code, 401)
        adm_deny = self.client.get("/api/voice-box/devices", headers=self.adm_headers)
        self.assertEqual(adm_deny.status_code, 403)

        dev_res = self.client.get("/api/voice-box/devices", headers=self.mgr_headers)
        self.assertEqual(dev_res.status_code, 200)
        self.assertGreater(len(dev_res.json()["devices"]), 0)

        # Submit order command
        cmd1 = self.client.post(
            "/api/voice-box/command",
            headers=self.mgr_headers,
            json={"table_id": "T2", "transcript": "Please bring two pasta and a water", "session_id": "VB_TEST"},
        )
        self.assertEqual(cmd1.status_code, 200)
        d1 = cmd1.json()
        self.assertEqual(d1["device_id"], "VBOX-T2")
        self.assertEqual(d1["intent"], "ORDER_ITEM")
        self.assertIsNone(d1["escalated_incident_id"])

        # Submit complaint -> must auto-create an urgent OperationalIncidentRecord
        cmd2 = self.client.post(
            "/api/voice-box/command",
            headers=self.mgr_headers,
            json={"table_id": "T4", "transcript": "Our food is cold and we are unhappy", "session_id": "VB_TEST"},
        )
        self.assertEqual(cmd2.status_code, 200)
        d2 = cmd2.json()
        self.assertEqual(d2["intent"], "SERVICE_COMPLAINT")
        self.assertIsNotNone(d2["escalated_incident_id"])

        # Fulfill order & confirm response latency recorded
        upd = self.client.post(
            f"/api/voice-box/requests/{d1['request_id']}/status",
            headers=self.mgr_headers,
            json={"status": "fulfilled"},
        )
        self.assertEqual(upd.status_code, 200)
        self.assertEqual(upd.json()["status"], "fulfilled")
        self.assertIsNotNone(upd.json()["response_time_sec"])

        db = self.SessionLocal()
        inc_cnt = db.query(OperationalIncidentRecord).filter_by(incident_id=d2["escalated_incident_id"]).count()
        evt_cnt = db.query(TemporalEventRecord).filter_by(event_type="VOICE_BOX_COMMAND").count()
        db.close()
        self.assertEqual(inc_cnt, 1)
        self.assertEqual(evt_cnt, 2)

    def test_03_service_desk_visit_and_dispatch_tracking(self):
        roi_mgr = _DeskAndTableROI()
        eng = TemporalEventEngine(
            camera_id="cam_desk",
            session_id="DESK_01",
            source_fps=10.0,
            seating_confirm_sec=0.5,
            min_seating_observations=1,
        )
        base = datetime(2026, 12, 22, 10, 0, 0, tzinfo=timezone.utc)
        # Staff S-7 visits service desk (normalized x=0.70..0.80, y=0.20..0.40 on 1000x1000)
        staff_at_desk = [{"track_id": 7, "class_name": "person", "bbox": [700, 200, 780, 420], "confidence": 0.9}]
        cust_t1 = [{"track_id": 11, "class_name": "person", "bbox": [120, 300, 220, 480], "confidence": 0.9}]
        staff_at_t1 = [{"track_id": 7, "class_name": "person", "bbox": [150, 310, 240, 490], "confidence": 0.9}]

        emitted = []
        for t in (1.0, 2.0, 3.5):
            emitted.extend(
                eng.process_frame_state(
                    t, base + timedelta(seconds=t), staff_at_desk + cust_t1,
                    {"T1": {"state": "OCCUPIED"}, "T3": {"state": "VACANT"}},
                    roi_mgr, 1000, 1000, role_by_track={7: "WAITER", 11: "CUSTOMER"}, role_conf_by_track={7: 0.9, 11: 0.9},
                )
            )
        # Staff leaves desk & approaches Table T1 at t=7.0s
        emitted.extend(
            eng.process_frame_state(
                7.0, base + timedelta(seconds=7.0), cust_t1 + staff_at_t1,
                {"T1": {"state": "OCCUPIED"}, "T3": {"state": "VACANT"}},
                roi_mgr, 1000, 1000, role_by_track={7: "WAITER", 11: "CUSTOMER"}, role_conf_by_track={7: 0.9, 11: 0.9},
            )
        )
        desk_evts = [e for e in emitted if e.event_type == "STAFF_AT_SERVICE_DESK"]
        self.assertEqual(len(desk_evts), 1)
        self.assertGreaterEqual(desk_evts[0].duration_sec, 2.0)

        app_evts = [e for e in emitted if e.event_type == "STAFF_APPROACHED_TABLE" and e.table_id == "T1"]
        self.assertGreaterEqual(len(app_evts), 1)
        self.assertIsNotNone(app_evts[0].evidence.get("service_desk_dispatch_sec"))

        report = compute_waiter_service_metrics([e.to_dict() for e in emitted])
        self.assertEqual(report["service_desk_metrics"]["staff_desk_visits"], 1)
        self.assertIsNotNone(report["service_desk_metrics"]["mean_dispatch_to_table_sec"])

    def test_04_toe_clip_rejection_prevents_false_t3_seating(self):
        roi_mgr = _DeskAndTableROI()
        eng = TemporalEventEngine(
            camera_id="cam_toe",
            session_id="TOE_01",
            source_fps=6.0,
            seating_confirm_sec=2.0,
            min_seating_observations=3,
        )
        base = datetime(2026, 12, 22, 11, 0, 0, tzinfo=timezone.utc)
        # Reproduces U-1 from 1796713816471.mp4 on 1920x1088: feet at y=826 inside T3(y>=816), overlap~0.011
        walker = [{"track_id": 1, "class_name": "person", "bbox": [372, 201, 585, 826], "confidence": 0.75}]
        evts = []
        for idx in range(10):
            t = idx * 0.5
            evts.extend(
                eng.process_frame_state(
                    t, base + timedelta(seconds=t), walker,
                    {"T1": {"state": "VACANT"}, "T3": {"state": "OCCUPIED"}},
                    roi_mgr, 1920, 1088, role_by_track={1: "UNKNOWN"},
                )
            )
        self.assertEqual([e for e in evts if e.event_type == "CUSTOMER_SEATED"], [])
