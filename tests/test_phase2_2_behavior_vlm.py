"""
Phase 2.2 Automated Verification Suite:
- 17-keypoint PoseBehaviorAnalyzer (standing, seated, bent/collapsed posture, raised-hand cue,
  wrist-velocity altercation candidate separation from normal dining)
- Incident folder video discovery (`dataset/videos/incidents/`)
- Local VLM adapter (`VLMDescriptionAdapter` w/ isolated errors, budget, and SmolVLM interface mock)
- Supervisor behavior-analyze endpoint DB persistence + RBAC + incident generation
"""

from datetime import datetime, timezone
import os
import tempfile
import unittest
from unittest.mock import patch

import cv2
import numpy as np
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from backend.app.api.routes.supervisor_events import (
    BehaviorAnalyzeRequest,
    analyze_behavior_and_vlm,
    get_manager_insights,
    list_supervisor_videos,
)
from backend.app.services.live_state_service import LiveStateService
from backend.app.core.supervisor.incident_engine import evaluate_events_into_incidents
from backend.app.core.supervisor.pose_behavior_analyzer import (
    PoseBehaviorAnalyzer,
    analyze_video_behavior,
)
from backend.app.core.supervisor.vlm_interface import VLMDescriptionAdapter
from backend.app.core.video_catalog import VIDEO_CATALOG
from backend.app.db.connection import init_db
from backend.app.db.models import OperationalIncidentRecord, TemporalEventRecord
from backend.app.services.audit_service import seed_srs_defaults
from backend.app.services.auth_service import seed_default_users


def _make_dummy_mp4(path: str, frames: int = 12, width: int = 320, height: int = 240, fps: float = 12.0):
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (width, height))
    try:
        for i in range(frames):
            img = np.full((height, width, 3), 40 + (i * 5) % 80, dtype=np.uint8)
            cv2.rectangle(img, (60, 40), (140, 200), (180, 120, 60), -1)
            writer.write(img)
    finally:
        writer.release()


class TestPhase22BehaviorAndVLM(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.db_path = os.path.join(cls.tmpdir.name, "test_beh_vlm.db")
        cls.engine = create_engine(
            f"sqlite:///{cls.db_path}",
            connect_args={"check_same_thread": False},
        )

        @event.listens_for(cls.engine, "connect")
        def _fk_on(dbapi_conn, _rec):
            cur = dbapi_conn.cursor()
            cur.execute("PRAGMA foreign_keys=ON")
            cur.close()

        init_db(cls.engine)
        cls.SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=cls.engine)
        db = cls.SessionLocal()
        try:
            seed_default_users(db)
            seed_srs_defaults(db)
        finally:
            db.close()

        cls.manager_user = {"username": "manager", "role": "manager", "full_name": "Floor Manager"}

    @classmethod
    def tearDownClass(cls):
        cls.engine.dispose()
        cls.tmpdir.cleanup()

    def test_01_pose_analyzer_wrist_speed_does_not_leak_within_single_frame(self):
        """Regression guard: two close people on frame 0 must NOT compare wrists across individuals."""
        analyzer = PoseBehaviorAnalyzer()
        # Fake ultralytics prediction result with 2 standing nearby people on dt_sec=None
        kps_a = np.zeros((17, 3), dtype=np.float32)
        kps_a[0] = [120, 50, 0.9]
        kps_a[5], kps_a[6] = [105, 80, 0.9], [135, 80, 0.9]
        kps_a[9], kps_a[10] = [100, 120, 0.9], [140, 120, 0.9]
        kps_a[11], kps_a[12] = [110, 150, 0.9], [130, 150, 0.9]
        kps_a[13], kps_a[14] = [110, 195, 0.9], [130, 195, 0.9]

        kps_b = kps_a.copy()
        kps_b[:, 0] += 55.0  # very close bystander (~0.07 diag away)

        class _Box:
            def __init__(self, coords, conf):
                self.xyxy = [type("T", (), {"cpu": lambda s: type("A", (), {"numpy": lambda s2: np.array(coords)})()})()]
                self.conf = [type("T", (), {"cpu": lambda s: type("A", (), {"numpy": lambda s2: np.float32(conf)})()})()]

        class _Kps:
            def __init__(self, arr):
                self.data = type("T", (), {"cpu": lambda s: type("A", (), {"numpy": lambda s2: arr})()})()

        class _Res:
            def __init__(self):
                self.boxes = [_Box([90, 40, 150, 220], 0.88), _Box([145, 40, 205, 220], 0.86)]
                self.keypoints = _Kps(np.stack([kps_a, kps_b], axis=0))

        class _FakeModel:
            def predict(self, **_kw):
                return [_Res()]

        analyzer._model = _FakeModel()
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        out = analyzer.analyze_frame(blank, annotate=False, dt_sec=None)

        self.assertEqual(len(out["persons"]), 2)
        for p in out["persons"]:
            self.assertEqual(p["wrist_speed_norm"], 0.0)
        self.assertEqual(len(out["interactions"]), 0)

    def test_02_pose_analyzer_detects_synthetic_altercation_and_raised_hand(self):
        """Synthetic high-velocity wrist strike + close proximity emits POSSIBLE_PHYSICAL_ALTERCATION."""
        analyzer = PoseBehaviorAnalyzer()

        def _make_person_kps(cx, wr_y, wr_x_shift=0.0):
            k = np.zeros((17, 3), dtype=np.float32)
            k[0] = [cx, 100, 0.9]
            k[5], k[6] = [cx - 20, 130, 0.9], [cx + 20, 130, 0.9]
            k[9], k[10] = [cx - 25 + wr_x_shift, wr_y, 0.9], [cx + 25 + wr_x_shift, wr_y, 0.9]
            k[11], k[12] = [cx - 15, 210, 0.9], [cx + 15, 210, 0.9]
            k[13], k[14] = [cx - 15, 280, 0.9], [cx + 15, 280, 0.9]
            return k

        class _Box:
            def __init__(self, coords, conf=0.9):
                self.xyxy = [type("T", (), {"cpu": lambda s: type("A", (), {"numpy": lambda s2: np.array(coords)})()})()]
                self.conf = [type("T", (), {"cpu": lambda s: type("A", (), {"numpy": lambda s2: np.float32(conf)})()})()]

        class _Kps:
            def __init__(self, arr):
                self.data = type("T", (), {"cpu": lambda s: type("A", (), {"numpy": lambda s2: arr})()})()

        # Frame 0: prime positions; Frame 1 (dt=0.2s): rapid wrist strike (~130px) + raised arm
        seq = [
            (
                [_Box([150, 80, 210, 320]), _Box([200, 80, 260, 320])],
                np.stack([_make_person_kps(180, 180, 0), _make_person_kps(230, 180, 0)], axis=0),
                None,
            ),
            (
                [_Box([150, 80, 210, 320]), _Box([200, 80, 260, 320])],
                np.stack([_make_person_kps(180, 90, 95), _make_person_kps(230, 110, -40)], axis=0),
                0.2,
            ),
        ]
        idx_holder = {"i": 0}

        class _SeqModel:
            def predict(self, **_kw):
                b, k, _ = seq[idx_holder["i"]]
                r = type("Res", (), {"boxes": b, "keypoints": _Kps(k)})()
                return [r]

        analyzer._model = _SeqModel()
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        analyzer.analyze_frame(blank, dt_sec=seq[0][2])
        idx_holder["i"] = 1
        out2 = analyzer.analyze_frame(blank, dt_sec=seq[1][2])

        self.assertGreaterEqual(len(out2["interactions"]), 1)
        self.assertEqual(out2["interactions"][0]["type"], "POSSIBLE_PHYSICAL_ALTERCATION")
        self.assertTrue(any(p["arms_raised"] for p in out2["persons"]))

    def test_03_vlm_adapter_budget_isolation_and_prefix(self):
        """VLM adapter prefixes model outputs clearly and isolates exceptions safely."""
        adapter = VLMDescriptionAdapter(
            enabled=True,
            hourly_cap=2,
            local_only=True,
            inference_fn=lambda **_kw: {"description": "Two customers seated at table T1.", "confidence": 0.74},
        )
        r1 = adapter.describe_clip("missing_clip.mp4", "UNUSUAL_INTERACTION", keyframes=[np.zeros((64, 64, 3), dtype=np.uint8)])
        self.assertEqual(r1.status, "completed")
        self.assertTrue(r1.description.startswith("[Model-generated VLM insight - verify visually]"))
        self.assertEqual(r1.confidence, 0.74)

        r2 = adapter.describe_clip("missing_clip.mp4", "BEHAVIOR_SUMMARY", keyframes=[np.zeros((64, 64, 3), dtype=np.uint8)])
        self.assertEqual(r2.status, "completed")
        r3 = adapter.describe_clip("missing_clip.mp4", "BEHAVIOR_SUMMARY", keyframes=[np.zeros((64, 64, 3), dtype=np.uint8)])
        self.assertEqual(r3.status, "budget_exhausted")

        broken = VLMDescriptionAdapter(
            enabled=True,
            inference_fn=lambda **_kw: (_ for _ in ()).throw(RuntimeError("OOM simulated")),
        )
        rb = broken.describe_clip("x.mp4", "UNUSUAL_INTERACTION", keyframes=[np.zeros((64, 64, 3), dtype=np.uint8)])
        self.assertEqual(rb.status, "error_isolated")
        self.assertIsNone(rb.description)

    def test_04_behavior_analyze_endpoint_and_incident_discovery(self):
        """End-to-end test of `/behavior-analyze` persistence & incident creation using isolated fake video."""
        inc_vid = os.path.join(self.tmpdir.name, "test_fight_clip.mp4")
        _make_dummy_mp4(inc_vid)

        fake_beh = {
            "video_path": inc_vid,
            "sampled_frames": 8,
            "elapsed_sec": 0.5,
            "posture_distribution": {"STANDING": 4, "SEATED": 2, "BENT_OR_LOW": 2},
            "top_body_language_cues": [{"cue": "rapid_upper_limb_motion", "count": 3}],
            "attention_raised_hand_events": 1,
            "low_posture_anomalies": 2,
            "altercation_candidates_count": 2,
            "altercation_candidates": [{"video_time_sec": 1.0, "type": "POSSIBLE_PHYSICAL_ALTERCATION", "confidence": 0.88}],
            "unusual_activity_flagged": True,
            "operational_insight": "Candidate unusual/physical altercation activity flagged (2 kinematic spikes, 2 low/bent postures).",
            "keyframes": [np.zeros((64, 64, 3), dtype=np.uint8)],
        }

        db = self.SessionLocal()
        try:
            with patch(
                "backend.app.api.routes.supervisor_events._discover_incident_videos",
                return_value={
                    "inc_test_fight_clip": {
                        "video_id": "inc_test_fight_clip",
                        "filename": "test_fight_clip.mp4",
                        "video_path": inc_vid,
                        "rois_path": "config/rois_incident_floor.json",
                        "session_id": "SUP_inc_test_fight_clip",
                        "category": "incident_upload",
                    }
                },
            ), patch(
                "backend.app.api.routes.supervisor_events.analyze_video_behavior",
                return_value=dict(fake_beh),
            ), patch(
                "backend.app.core.supervisor.vlm_interface.LocalSmolVLMEngine.infer_keyframes",
                return_value={"description": "Visible rapid arm confrontation near floor left.", "confidence": 0.72},
            ):
                listing = list_supervisor_videos(current_user=self.manager_user)
                self.assertTrue(any(v["video_id"] == "inc_test_fight_clip" for v in listing["videos"]))

                resp = analyze_behavior_and_vlm(
                    BehaviorAnalyzeRequest(
                        video_id="inc_test_fight_clip",
                        camera_id="cam_main",
                        max_sampled_frames=8,
                        use_local_vlm=True,
                    ),
                    db=db,
                    current_user=self.manager_user,
                )
                self.assertEqual(resp["vlm_insight"]["status"], "completed")
                self.assertIn("Visible rapid arm confrontation", resp["vlm_insight"]["description"])
                self.assertGreaterEqual(resp["incidents_created"], 1)

                ev_row = db.query(TemporalEventRecord).filter(TemporalEventRecord.event_id == resp["event_id"]).first()
                self.assertIsNotNone(ev_row)
                self.assertEqual(ev_row.event_type, "UNUSUAL_INTERACTION")
                inc_count = db.query(OperationalIncidentRecord).filter(
                    OperationalIncidentRecord.session_id == "SUP_inc_test_fight_clip"
                ).count()
                self.assertGreaterEqual(inc_count, 1)
        finally:
            db.close()

    def test_05_counter_gap_altercation_and_session_scoped_incidents(self):
        """Across-counter strike (dist ~0.24) flags altercation, and sessions keep separate incidents."""
        analyzer = PoseBehaviorAnalyzer()

        def _k(cx, wr_y, wr_x=0.0):
            k = np.zeros((17, 3), dtype=np.float32)
            k[0] = [cx, 100, 0.9]
            k[5], k[6] = [cx - 20, 130, 0.9], [cx + 20, 130, 0.9]
            k[9], k[10] = [cx - 25 + wr_x, wr_y, 0.9], [cx + 25 + wr_x, wr_y, 0.9]
            k[11], k[12] = [cx - 15, 210, 0.9], [cx + 15, 210, 0.9]
            k[13], k[14] = [cx - 15, 280, 0.9], [cx + 15, 280, 0.9]
            return k

        class _Box:
            def __init__(self, coords):
                self.xyxy = [type("T", (), {"cpu": lambda s: type("A", (), {"numpy": lambda s2: np.array(coords)})()})()]
                self.conf = [type("T", (), {"cpu": lambda s: type("A", (), {"numpy": lambda s2: np.float32(0.9)})()})()]

        class _Kps:
            def __init__(self, arr):
                self.data = type("T", (), {"cpu": lambda s: type("A", (), {"numpy": lambda s2: arr})()})()

        # Two people separated by ~0.24*diag across a counter (~190px apart in 800px diag)
        seq = [
            ([_Box([120, 80, 180, 320]), _Box([310, 80, 370, 320])], np.stack([_k(150, 170, 0), _k(340, 170, 0)]), None),
            ([_Box([120, 80, 180, 320]), _Box([310, 80, 370, 320])], np.stack([_k(150, 140, 90), _k(340, 160, -30)]), 0.2),
        ]
        holder = {"i": 0}
        analyzer._model = type("M", (), {"predict": lambda s, **_kw: [type("R", (), {"boxes": seq[holder["i"]][0], "keypoints": _Kps(seq[holder["i"]][1])})()]})()
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        analyzer.analyze_frame(blank, dt_sec=None)
        holder["i"] = 1
        out = analyzer.analyze_frame(blank, dt_sec=0.2)
        self.assertGreaterEqual(len(out["interactions"]), 1)

        # Verify two distinct sessions on same camera_id create 2 separate incident records
        db = self.SessionLocal()
        try:
            now = datetime.now(timezone.utc)
            ev1 = TemporalEventRecord(
                event_id="evt_s1_1", event_type="UNUSUAL_INTERACTION", camera_id="cam_shared",
                session_id="SESS_A", zone_label="dining_floor", track_ids_json="[]",
                start_ts=now, end_ts=now, duration_sec=0.0, method="pose", model_version="v1",
                confidence=0.82, severity="High", system_caption="Fight session A",
            )
            ev2 = TemporalEventRecord(
                event_id="evt_s2_1", event_type="UNUSUAL_INTERACTION", camera_id="cam_shared",
                session_id="SESS_B", zone_label="dining_floor", track_ids_json="[]",
                start_ts=now, end_ts=now, duration_sec=0.0, method="pose", model_version="v1",
                confidence=0.82, severity="High", system_caption="Fight session B",
            )
            db.add_all([ev1, ev2])
            db.flush()
            r1 = evaluate_events_into_incidents(db, [ev1], camera_id="cam_shared", session_id="SESS_A")
            r2 = evaluate_events_into_incidents(db, [ev2], camera_id="cam_shared", session_id="SESS_B")
            db.commit()
            self.assertEqual(len(r1), 1)
            self.assertEqual(len(r2), 1)
        finally:
            db.close()

    def test_06_video_catalog_registers_fighting_cctv_configs(self):
        """Fighting incident videos & matched ROI configs exist in catalog."""
        self.assertIn("cctv_fight_georgia_wing", VIDEO_CATALOG)
        self.assertIn("cctv_fight_clip1", VIDEO_CATALOG)
        self.assertTrue(os.path.exists(VIDEO_CATALOG["cctv_fight_georgia_wing"]["roi_config_path"]))
        self.assertTrue(os.path.exists(VIDEO_CATALOG["cctv_fight_clip1"]["roi_config_path"]))

    def test_07_manager_insights_covers_all_recordings_with_counts(self):
        """Manager role gets complete per-video customer/waiter counts and all catalog sources."""
        db = self.SessionLocal()
        try:
            sup_vids = list_supervisor_videos(current_user=self.manager_user)
            sup_ids = {v["video_id"] for v in sup_vids["videos"]}
            self.assertIn("inc_georgia_wing_fight", sup_ids)
            self.assertIn("sample_campus_restaurant", sup_ids)

            res = get_manager_insights(
                db=db,
                live_service=LiveStateService(),
                current_user=self.manager_user,
            )
            self.assertGreaterEqual(res["brief"]["total_recordings"], 15)
            by_src = {r["source_id"]: r for r in res["recordings"]}
            self.assertIn("cctv_waiter_ccvt8", by_src)
            self.assertGreaterEqual(by_src["cctv_waiter_ccvt8"]["waiter_count"], 1)
            self.assertEqual(by_src["sample_pedestrians"]["customer_count"], 0)
            self.assertEqual(by_src["sample_pedestrians"]["waiter_count"], 0)
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main()
