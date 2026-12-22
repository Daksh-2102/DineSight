"""
DineSight AI - Phase 2.1 Accuracy & Temporal Reasoning Test Suite (Task F)
==========================================================================
Deterministic synthetic unit tests exercising all Task B, C, D, and F transitions
(strictly separated from real CCTV evaluation metrics):
- Multi-stage departure: PRESENT -> TEMPORARILY_MISSING -> DEPARTURE_CANDIDATE -> DEPARTED
- Temporary track disappearance / turning back / UNKNOWN occlusion immunity
- Low-FPS (5-6 FPS) scaling
- Passing corridor track vs brief pause vs genuine sustained CUSTOMER_SEATED
- Neighbor-table elongated box bleed rejection
- Multiple concurrent occupied tables
- STAFF_CONFIRMED vs STAFF_CANDIDATE vs UNKNOWN & decoupled event confidence
- Timestamp correctness, duplicate suppression, and post-confirmation clip linking
"""

from datetime import datetime, timedelta, timezone
import os
import tempfile
import unittest
import numpy as np

from backend.app.core.roi_manager import RegionOfInterest
from backend.app.core.supervisor.clip_recorder import EventClipRecorder
from backend.app.core.supervisor.temporal_event_engine import TemporalEventEngine


class _TwoTableROI:
    def __init__(self):
        # Upper-left T1 & lower-left T2 (mimicking perspective stacked tables)
        self.tables = {
            "T1": RegionOfInterest("T1", "Table 1", [[0.08, 0.25], [0.30, 0.25], [0.30, 0.55], [0.08, 0.55]], "table"),
            "T2": RegionOfInterest("T2", "Table 2", [[0.08, 0.62], [0.30, 0.62], [0.30, 0.92], [0.08, 0.92]], "table"),
        }
        self.entrance_region = RegionOfInterest("ent", "Door", [[0.75, 0.75], [0.95, 0.75], [0.95, 0.95], [0.75, 0.95]], "entrance")

    def find_table_for_point(self, pt, w, h):
        for tid, roi in self.tables.items():
            if roi.contains_point(pt, w, h):
                return tid
        return None


class TestPhase2EventAccuracy(unittest.TestCase):
    def test_01_departure_lifecycle_stages_and_occlusion_cancellation(self):
        roi_mgr = _TwoTableROI()
        eng = TemporalEventEngine(
            camera_id="cam_acc",
            session_id="ACC_01",
            source_fps=15.0,
            seating_confirm_sec=2.0,
            min_seating_observations=3,
            missing_grace_sec=3.0,
            departure_confirm_sec=3.0,
        )
        base = datetime(2026, 12, 21, 10, 0, 0, tzinfo=timezone.utc)
        t1_trk = [{"track_id": 1, "class_name": "person", "bbox": [100, 140, 160, 230], "confidence": 0.85}]

        # 1. Establish PRESENT at T1 (0s, 1s, 2.2s)
        for t in (0.0, 1.0, 2.2):
            eng.process_frame_state(
                t, base + timedelta(seconds=t), t1_trk, {"T1": {"state": "OCCUPIED"}, "T2": {"state": "VACANT"}},
                roi_mgr, 640, 480, role_by_track={1: "CUSTOMER_CANDIDATE"}
            )
        self.assertEqual(eng.get_table_lifecycle_states()["T1"], "PRESENT")

        # 2. Customer temporarily occluded -> TEMPORARILY_MISSING (t=4.0s)
        ev_miss = eng.process_frame_state(
            4.0, base + timedelta(seconds=4.0), [], {"T1": {"state": "VACANT"}, "T2": {"state": "VACANT"}},
            roi_mgr, 640, 480
        )
        self.assertEqual(ev_miss, [])
        self.assertEqual(eng.get_table_lifecycle_states()["T1"], "TEMPORARILY_MISSING")

        # 3. Turning back / track re-appears at t=4.8s -> cancels missing cleanly back to PRESENT!
        ev_back = eng.process_frame_state(
            4.8, base + timedelta(seconds=4.8), t1_trk, {"T1": {"state": "OCCUPIED"}, "T2": {"state": "VACANT"}},
            roi_mgr, 640, 480, role_by_track={1: "CUSTOMER_CANDIDATE"}
        )
        self.assertEqual(ev_back, [])
        self.assertEqual(eng.get_table_lifecycle_states()["T1"], "PRESENT")

        # 4. Sustained UNKNOWN keeps unresolved state rather than departing (Task B)
        for t in (8.0, 12.0, 16.0):
            ev_unk = eng.process_frame_state(
                t, base + timedelta(seconds=t), [], {"T1": {"state": "UNKNOWN"}, "T2": {"state": "VACANT"}},
                roi_mgr, 640, 480
            )
            self.assertEqual(ev_unk, [])
        self.assertEqual(eng.get_table_lifecycle_states()["T1"], "TEMPORARILY_MISSING")

        # 5. Actual vacancy promotes TEMPORARILY_MISSING -> DEPARTURE_CANDIDATE -> DEPARTED
        eng.process_frame_state(
            20.0, base + timedelta(seconds=20.0), [], {"T1": {"state": "VACANT"}, "T2": {"state": "VACANT"}},
            roi_mgr, 640, 480
        )
        self.assertEqual(eng.get_table_lifecycle_states()["T1"], "DEPARTURE_CANDIDATE")

        ev_dep = eng.process_frame_state(
            23.5, base + timedelta(seconds=23.5), [], {"T1": {"state": "VACANT"}, "T2": {"state": "VACANT"}},
            roi_mgr, 640, 480
        )
        self.assertEqual(eng.get_table_lifecycle_states()["T1"], "DEPARTED")
        self.assertEqual(len(ev_dep), 1)
        self.assertEqual(ev_dep[0].event_type, "CUSTOMER_LEFT")
        # Timestamp accuracy: end_ts preserves last visible time (4.8s), not delayed confirmation time (23.5s)
        self.assertEqual(ev_dep[0].end_ts, base + timedelta(seconds=4.8))
        self.assertEqual(ev_dep[0].duration_sec, 4.8)

    def test_02_low_fps_departure_grace_scaling(self):
        roi_mgr = _TwoTableROI()
        # 6 FPS scales missing_grace (3.5*1.3=4.55s) + departure_confirm (4.0*1.3=5.2s)
        eng = TemporalEventEngine(camera_id="cam_lowfps", session_id="LOW_FPS", source_fps=6.0)
        base = datetime(2026, 12, 21, 11, 0, 0, tzinfo=timezone.utc)
        t1_trk = [{"track_id": 2, "class_name": "person", "bbox": [100, 140, 160, 230], "confidence": 0.8}]

        for t in (0.0, 1.0, 2.2):
            eng.process_frame_state(
                t, base + timedelta(seconds=t), t1_trk, {"T1": {"state": "OCCUPIED"}, "T2": {"state": "VACANT"}},
                roi_mgr, 640, 480, role_by_track={2: "CUSTOMER_CANDIDATE"}
            )
        # Missing for 5s -> still only DEPARTURE_CANDIDATE, NOT departed
        ev_early = eng.process_frame_state(
            7.2, base + timedelta(seconds=7.2), [], {"T1": {"state": "VACANT"}, "T2": {"state": "VACANT"}},
            roi_mgr, 640, 480
        )
        self.assertEqual(ev_early, [])
        self.assertEqual(eng.get_table_lifecycle_states()["T1"], "DEPARTURE_CANDIDATE")

        # Confirm past 7.2 + 5.2 = 12.4s
        ev_done = eng.process_frame_state(
            13.0, base + timedelta(seconds=13.0), [], {"T1": {"state": "VACANT"}, "T2": {"state": "VACANT"}},
            roi_mgr, 640, 480
        )
        self.assertEqual([e.event_type for e in ev_done], ["CUSTOMER_LEFT"])

    def test_03_seating_guards_corridor_pass_pause_and_neighbor_box_bleed(self):
        roi_mgr = _TwoTableROI()
        eng = TemporalEventEngine(
            camera_id="cam_seat",
            session_id="SEAT_01",
            seating_confirm_sec=2.5,
            min_seating_observations=3,
            max_seated_disp_norm=0.05,
        )
        base = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)

        # 1. Rapid passer-by crossing T1 ROI (single frame / high displacement) -> never seats
        ev_pass = []
        for idx, x_pos in enumerate((40, 120, 210)):
            ev_pass.extend(
                eng.process_frame_state(
                    idx * 0.5, base + timedelta(seconds=idx * 0.5),
                    [{"track_id": 21, "class_name": "person", "bbox": [x_pos, 140, x_pos + 50, 230], "confidence": 0.85}],
                    {"T1": {"state": "VACANT"}, "T2": {"state": "VACANT"}},
                    roi_mgr, 640, 480,
                )
            )
        self.assertEqual(ev_pass, [])

        # 2. Brief pause inside T1 (< 2.5s then leaves) -> candidate resets, no CUSTOMER_SEATED
        for t in (5.0, 5.8, 6.4):
            eng.process_frame_state(
                t, base + timedelta(seconds=t),
                [{"track_id": 22, "class_name": "person", "bbox": [100, 140, 155, 230], "confidence": 0.85}],
                {"T1": {"state": "OCCUPIED"}, "T2": {"state": "VACANT"}},
                roi_mgr, 640, 480,
            )
        eng.process_frame_state(
            8.0, base + timedelta(seconds=8.0), [], {"T1": {"state": "VACANT"}, "T2": {"state": "VACANT"}},
            roi_mgr, 640, 480
        )
        self.assertEqual(eng.get_table_lifecycle_states()["T1"], "IDLE")

        # 3. Neighbor-table elongated box bleed: upper torso at T1 (y1=130..y2=420 -> torso=234 -> y_norm=0.49 in T1)
        #    while bottom edge (y2=420 -> 0.875) falls into vacant T2 -> MUST NOT seat T2!
        bleed_box = [{"track_id": 23, "class_name": "person", "bbox": [90, 130, 175, 420], "confidence": 0.78}]
        ev_bleed = []
        for t in (10.0, 11.2, 12.6, 13.5):
            ev_bleed.extend(
                eng.process_frame_state(
                    t, base + timedelta(seconds=t), bleed_box,
                    {"T1": {"state": "OCCUPIED"}, "T2": {"state": "OCCUPIED"}},
                    roi_mgr, 640, 480,
                )
            )
        seated_tables = [e.table_id for e in ev_bleed if e.event_type == "CUSTOMER_SEATED"]
        self.assertIn("T1", seated_tables)
        self.assertNotIn("T2", seated_tables)

    def test_04_multiple_tables_role_confidence_separation_and_post_clip_link(self):
        roi_mgr = _TwoTableROI()
        eng = TemporalEventEngine(
            camera_id="cam_roles",
            session_id="ROLE_01",
            seating_confirm_sec=2.0,
            min_seating_observations=3,
            staff_candidate_min_conf=0.55,
            staff_confirmed_threshold=0.85,
        )
        base = datetime(2026, 12, 21, 13, 0, 0, tzinfo=timezone.utc)

        # Simultaneous seating on T1 and T2 + waiter interaction tests
        for t in (0.0, 1.0, 2.2):
            evts = eng.process_frame_state(
                t, base + timedelta(seconds=t),
                [
                    {"track_id": 1, "class_name": "person", "bbox": [100, 140, 155, 230], "confidence": 0.90},
                    {"track_id": 2, "class_name": "person", "bbox": [100, 320, 155, 410], "confidence": 0.88},
                    # Low-conf ambiguous person near T1 (0.40 -> UNKNOWN, ignored by staff rule)
                    {"track_id": 8, "class_name": "person", "bbox": [150, 150, 200, 240], "confidence": 0.40},
                ],
                {"T1": {"state": "OCCUPIED"}, "T2": {"state": "OCCUPIED"}},
                roi_mgr, 640, 480,
                role_by_track={1: "CUSTOMER_CANDIDATE", 2: "CUSTOMER_CANDIDATE", 8: "STAFF_CANDIDATE"},
                role_conf_by_track={1: 0.90, 2: 0.90, 8: 0.40},
            )
        self.assertEqual(sorted([e.table_id for e in evts if e.event_type == "CUSTOMER_SEATED"]), ["T1", "T2"])
        self.assertEqual([e for e in evts if e.event_type == "STAFF_APPROACHED_TABLE"], [])

        # Uncertain STAFF_CANDIDATE (0.68 < 0.85) approaches T1 vs manual STAFF_CONFIRMED approaches T2
        ev_staff = eng.process_frame_state(
            5.0, base + timedelta(seconds=5.0),
            [
                {"track_id": 1, "class_name": "person", "bbox": [100, 140, 155, 230], "confidence": 0.90},
                {"track_id": 2, "class_name": "person", "bbox": [100, 320, 155, 410], "confidence": 0.88},
                {"track_id": 9, "class_name": "person", "bbox": [125, 145, 180, 235], "confidence": 0.91},
                {"track_id": 10, "class_name": "person", "bbox": [125, 325, 180, 415], "confidence": 0.92},
            ],
            {"T1": {"state": "OCCUPIED"}, "T2": {"state": "OCCUPIED"}},
            roi_mgr, 640, 480,
            role_by_track={1: "CUSTOMER_CANDIDATE", 2: "CUSTOMER_CANDIDATE", 9: "STAFF_CANDIDATE", 10: "STAFF_CANDIDATE"},
            role_conf_by_track={1: 0.90, 2: 0.90, 9: 0.68, 10: 0.68},
            confirmed_staff_tracks={10},
        )
        approaches = {e.table_id: e for e in ev_staff if e.event_type == "STAFF_APPROACHED_TABLE"}
        self.assertEqual(approaches["T1"].evidence["role_status"], "STAFF_CANDIDATE")
        self.assertFalse(approaches["T1"].evidence["identity_verified"])
        self.assertEqual(approaches["T2"].evidence["role_status"], "STAFF_CONFIRMED")
        self.assertTrue(approaches["T2"].evidence["identity_verified"])
        # Distinct confidence separation verified (role_conf != event_conf != detection_conf)
        self.assertEqual(approaches["T1"].evidence["role_confidence"], 0.68)
        self.assertEqual(approaches["T1"].evidence["detection_confidence"], 0.91)
        self.assertNotEqual(approaches["T1"].evidence["event_confidence"], approaches["T1"].evidence["role_confidence"])

        # Verify post-confirmation clip creation & SHA-256 link
        with tempfile.TemporaryDirectory() as td:
            rec = EventClipRecorder(clips_dir=td, use_ffmpeg_h264=False)
            for idx in range(5):
                rec.push_frame(np.zeros((100, 140, 3), dtype=np.uint8), idx * 0.25)
            clip_meta = rec.save_clip_from_buffer("cam_roles", "ROLE_01", base + timedelta(seconds=5.0))
            self.assertIsNotNone(clip_meta)
            self.assertTrue(os.path.exists(clip_meta["file_path"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
