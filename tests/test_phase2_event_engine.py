"""
DineSight AI - Phase 2 Comprehensive Unit & Integration Test Suite (Task 7)
===========================================================================
Tests every requirement specified in Phase 2:
1. CUSTOMER_ENTERED entrance event detection
2. CUSTOMER_SEATED table occupancy detection & triggering evidence
3. STAFF_APPROACHED_TABLE (STAFF_CONFIRMED vs STAFF_CANDIDATE vs UNKNOWN guard)
4. CUSTOMER_LEFT customer departure after occlusion grace
5. Duplicate event suppression within cooldown window
6. Missing tracks & occlusion flicker immunity
7. Wall-clock & recorded-video offset timestamp correctness
8. Event-triggered clip creation, deduplication & authenticated retrieval
9. SQLite persistence & backward-compatible column migration
10. Owner/Manager/Administrator RBAC API permissions
11. Asynchronous VLM failure isolation
"""

from datetime import datetime, timedelta, timezone
import json
import os
import sqlite3
import tempfile
import unittest
import numpy as np
from fastapi import HTTPException
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from backend.app.api.dependencies import require_role
from backend.app.api.routes.supervisor_events import (
    get_clip_metadata,
    list_supervisor_events,
    stream_clip_video,
    trigger_event_vlm_describe,
)
from backend.app.core.roi_manager import RegionOfInterest
from backend.app.core.supervisor.clip_recorder import EventClipRecorder
from backend.app.core.supervisor.temporal_event_engine import TemporalEventEngine
from backend.app.core.supervisor.vlm_interface import VLMDescriptionAdapter
from backend.app.db.connection import init_db
from backend.app.db.models import TemporalEventRecord, VideoSegmentRecord
from backend.app.services.audit_service import seed_srs_defaults
from backend.app.services.auth_service import seed_default_users


class _MockROIManager:
    def __init__(self, tables, entrance=None):
        self.tables = tables
        self.entrance_region = entrance

    def find_table_for_point(self, pt, fw, fh):
        for tid, roi in self.tables.items():
            if roi.contains_point(pt, fw, fh):
                return tid
        return None


class TestPhase2TemporalEvents(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.db_path = os.path.join(cls.tmpdir.name, "phase2_test.db")
        cls.engine = create_engine(
            f"sqlite:///{cls.db_path}",
            connect_args={"check_same_thread": False},
        )

        @event.listens_for(cls.engine, "connect")
        def _fk(dbapi_conn, _rec):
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

        cls.owner_user = {"username": "owner", "role": "owner", "full_name": "Owner"}
        cls.manager_user = {"username": "manager", "role": "manager", "full_name": "Manager"}
        cls.admin_user = {"username": "admin", "role": "administrator", "full_name": "Admin"}

    @classmethod
    def tearDownClass(cls):
        cls.engine.dispose()
        cls.tmpdir.cleanup()

    def _build_rois(self):
        t1 = RegionOfInterest("T1", "Table 1", [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]], "table", reliably_visible=True)
        ent = RegionOfInterest("entrance", "Front Door", [[0.7, 0.7], [0.95, 0.7], [0.95, 0.98], [0.7, 0.98]], "entrance", reliably_visible=True)
        return _MockROIManager({"T1": t1}, entrance=ent)

    def test_01_entrance_and_duplicate_suppression(self):
        roi_mgr = self._build_rois()
        eng = TemporalEventEngine(camera_id="cam_p2", session_id="P2_S1", event_dedup_window_sec=10.0)
        base = datetime(2026, 12, 21, 14, 0, 0, tzinfo=timezone.utc)

        ev1 = eng.process_frame_state(
            video_time_sec=2.0,
            frame_utc=base + timedelta(seconds=2),
            tracks=[],
            table_statuses={"T1": {"state": "VACANT"}},
            roi_manager=roi_mgr,
            frame_width=640,
            frame_height=480,
            entrance_crossings=[{"track_id": 11, "direction": "ENTRY"}],
        )
        self.assertEqual(len(ev1), 1)
        self.assertEqual(ev1[0].event_type, "CUSTOMER_ENTERED")
        self.assertEqual(ev1[0].evidence["direction"], "ENTRY")

        # Duplicate entrance for same track must be suppressed
        ev2 = eng.process_frame_state(
            video_time_sec=4.0,
            frame_utc=base + timedelta(seconds=4),
            tracks=[],
            table_statuses={"T1": {"state": "VACANT"}},
            roi_manager=roi_mgr,
            frame_width=640,
            frame_height=480,
            entrance_crossings=[{"track_id": 11, "direction": "ENTRY"}],
        )
        self.assertEqual(len(ev2), 0)

    def test_02_seating_staff_approach_and_uncertain_role_guard(self):
        roi_mgr = self._build_rois()
        eng = TemporalEventEngine(
            camera_id="cam_p2",
            session_id="P2_S2",
            staff_role_min_conf=0.65,
            approach_cooldown_sec=12.0,
        )
        base = datetime(2026, 12, 21, 14, 5, 0, tzinfo=timezone.utc)

        # Frames 1-3: Sustained customer seated at T1 + low-confidence waiter prediction (0.45 -> UNKNOWN)
        tracks = [
            {"track_id": 5, "class_name": "person", "bbox": [110, 80, 170, 160], "confidence": 0.9},
            {"track_id": 9, "class_name": "person", "bbox": [150, 90, 210, 170], "confidence": 0.85},
        ]
        evts1 = []
        for t_sec in (5.0, 6.2, 7.4):
            evts1.extend(
                eng.process_frame_state(
                    video_time_sec=t_sec,
                    frame_utc=base + timedelta(seconds=t_sec),
                    tracks=tracks,
                    table_statuses={"T1": {"state": "OCCUPIED", "occupant_count": 1, "tableware_detected": False}},
                    roi_manager=roi_mgr,
                    frame_width=640,
                    frame_height=480,
                    role_by_track={5: "CUSTOMER_CANDIDATE", 9: "STAFF_CANDIDATE"},
                    role_conf_by_track={5: 0.88, 9: 0.45},
                )
            )
        types1 = [e.event_type for e in evts1]
        self.assertIn("CUSTOMER_SEATED", types1)
        # Crucial guard: low-confidence staff prediction must NOT emit STAFF_APPROACHED_TABLE
        self.assertNotIn("STAFF_APPROACHED_TABLE", types1)

        # Frame 4: Confident STAFF_CANDIDATE (0.80) approaches T1 -> emits STAFF_APPROACHED_TABLE
        evts2 = eng.process_frame_state(
            video_time_sec=12.0,
            frame_utc=base + timedelta(seconds=12),
            tracks=tracks,
            table_statuses={"T1": {"state": "OCCUPIED", "occupant_count": 1}},
            roi_manager=roi_mgr,
            frame_width=640,
            frame_height=480,
            role_by_track={5: "CUSTOMER_CANDIDATE", 9: "STAFF_CANDIDATE"},
            role_conf_by_track={5: 0.88, 9: 0.80},
        )
        staff_evts = [e for e in evts2 if e.event_type == "STAFF_APPROACHED_TABLE"]
        self.assertEqual(len(staff_evts), 1)
        self.assertEqual(staff_evts[0].evidence["role_status"], "STAFF_CANDIDATE")
        self.assertEqual(staff_evts[0].evidence["estimated_response_sec"], 7.0)

        # Frame 3: Repeated approach inside 12s cooldown must be suppressed
        evts3 = eng.process_frame_state(
            video_time_sec=16.0,
            frame_utc=base + timedelta(seconds=16),
            tracks=tracks,
            table_statuses={"T1": {"state": "OCCUPIED", "occupant_count": 1}},
            roi_manager=roi_mgr,
            frame_width=640,
            frame_height=480,
            role_by_track={5: "CUSTOMER_CANDIDATE", 9: "STAFF_CANDIDATE"},
            role_conf_by_track={5: 0.88, 9: 0.80},
        )
        self.assertEqual([e for e in evts3 if e.event_type == "STAFF_APPROACHED_TABLE"], [])

    def test_03_occlusion_flicker_immunity_departure_and_timestamps(self):
        roi_mgr = self._build_rois()
        eng = TemporalEventEngine(
            camera_id="cam_p2",
            session_id="P2_S3",
            occlusion_grace_sec=3.0,
            event_dedup_window_sec=6.0,
        )
        base = datetime(2026, 12, 21, 15, 0, 0, tzinfo=timezone.utc)

        # t=7s..10s sustained seating confirmation
        for t_sec in (7.0, 8.5, 10.0):
            eng.process_frame_state(
                video_time_sec=t_sec,
                frame_utc=base + timedelta(seconds=t_sec),
                tracks=[{"track_id": 1, "class_name": "person", "bbox": [110, 80, 170, 160], "confidence": 0.9}],
                table_statuses={"T1": {"state": "OCCUPIED", "occupant_count": 1}},
                roi_manager=roi_mgr,
                frame_width=640,
                frame_height=480,
                role_by_track={1: "CUSTOMER_CANDIDATE"},
            )
        # t=12s brief UNKNOWN occlusion -> no LEFT
        ev_unk = eng.process_frame_state(
            video_time_sec=12.0,
            frame_utc=base + timedelta(seconds=12),
            tracks=[],
            table_statuses={"T1": {"state": "UNKNOWN", "occupant_count": 0}},
            roi_manager=roi_mgr,
            frame_width=640,
            frame_height=480,
        )
        self.assertEqual(ev_unk, [])

        # t=13.5s brief VACANT dip (< total 3.0s grace) -> still suppressed
        ev_dip = eng.process_frame_state(
            video_time_sec=13.5,
            frame_utc=base + timedelta(seconds=13.5),
            tracks=[],
            table_statuses={"T1": {"state": "VACANT", "occupant_count": 0}},
            roi_manager=roi_mgr,
            frame_width=640,
            frame_height=480,
        )
        self.assertEqual(ev_dip, [])

        # t=16s..18s sustained VACANT -> emits CUSTOMER_LEFT with accurate start/last_visible timestamps
        ev_left = []
        for t_sec in (16.0, 18.0):
            ev_left.extend(
                eng.process_frame_state(
                    video_time_sec=t_sec,
                    frame_utc=base + timedelta(seconds=t_sec),
                    tracks=[],
                    table_statuses={"T1": {"state": "VACANT", "occupant_count": 0}},
                    roi_manager=roi_mgr,
                    frame_width=640,
                    frame_height=480,
                )
            )
        self.assertEqual(len(ev_left), 1)
        self.assertEqual(ev_left[0].event_type, "CUSTOMER_LEFT")
        self.assertEqual(ev_left[0].duration_sec, 3.0)
        self.assertEqual(ev_left[0].start_ts, base + timedelta(seconds=7))
        self.assertEqual(ev_left[0].end_ts, base + timedelta(seconds=10))

    def test_04_clip_deduplication_sqlite_migration_rbac_and_vlm_isolation(self):
        # Verify clip deduplication prevents writing duplicate MP4s for repeated triggers
        rec = EventClipRecorder(
            clips_dir=os.path.join(self.tmpdir.name, "p2_clips"),
            dedup_window_sec=10.0,
            use_ffmpeg_h264=False,
        )
        for i in range(6):
            rec.push_frame(np.zeros((120, 160, 3), dtype=np.uint8), i * 0.25)

        t0 = datetime(2026, 12, 21, 16, 0, 0, tzinfo=timezone.utc)
        c1 = rec.save_clip_from_buffer("cam_p2", "S_P2", t0, dedup_scope="T1:CUSTOMER_SEATED", ref_time_sec=5.0)
        c2 = rec.save_clip_from_buffer("cam_p2", "S_P2", t0 + timedelta(seconds=2), dedup_scope="T1:CUSTOMER_SEATED", ref_time_sec=7.0)
        self.assertFalse(c1["reused_existing"])
        self.assertTrue(c2["reused_existing"])
        self.assertEqual(c1["clip_id"], c2["clip_id"])

        # Verify SQLite migration adds new columns cleanly to a legacy temporal_events table
        mig_db = os.path.join(self.tmpdir.name, "legacy_upgrade.db")
        raw_conn = sqlite3.connect(mig_db)
        raw_conn.execute(
            "CREATE TABLE temporal_events ("
            "event_id VARCHAR(64) PRIMARY KEY, event_type VARCHAR(64), camera_id VARCHAR(64), "
            "session_id VARCHAR(64), system_caption TEXT, start_ts DATETIME, created_at DATETIME)"
        )
        raw_conn.commit()
        raw_conn.close()
        mig_engine = create_engine(f"sqlite:///{mig_db}", connect_args={"check_same_thread": False})
        init_db(mig_engine)
        cols = [r[1] for r in sqlite3.connect(mig_db).execute("PRAGMA table_info(temporal_events)").fetchall()]
        for expected_col in ("evidence_json", "vlm_model_name", "vlm_confidence", "vlm_status"):
            self.assertIn(expected_col, cols)
        mig_engine.dispose()

        # Verify VLM failure isolation: raising runtime error inside VLM never breaks pipeline
        def _broken_vlm(**kwargs):
            raise RuntimeError("Simulated GPU OOM / VLM crash")

        vlm = VLMDescriptionAdapter(enabled=True, hourly_cap=5, inference_fn=_broken_vlm)
        fut = vlm.analyze_clip_async(c1["file_path"], "CUSTOMER_SEATED", zone_label="T1")
        vlm_res = fut.result(timeout=5)
        self.assertEqual(vlm_res.status, "error_isolated")
        self.assertIsNone(vlm_res.description)
        self.assertIn("Simulated GPU OOM", vlm_res.error)

        # Verify SQLite persistence + authenticated API clip retrieval + RBAC
        db = self.SessionLocal()
        try:
            db.add(VideoSegmentRecord(
                clip_id=c1["clip_id"],
                camera_id="cam_p2",
                session_id="S_P2",
                start_ts=c1["start_ts"],
                end_ts=c1["end_ts"],
                duration_sec=c1["duration_sec"],
                file_path=c1["file_path"],
                sha256_checksum=c1["sha256_checksum"],
                file_size_bytes=c1["file_size_bytes"],
                retention_class="routine",
            ))
            db.flush()
            db.add(TemporalEventRecord(
                event_id="evt_p2_db_01",
                event_type="CUSTOMER_SEATED",
                camera_id="cam_p2",
                session_id="S_P2",
                zone_label="T1",
                table_id="T1",
                track_ids_json='["C-5"]',
                start_ts=t0,
                end_ts=t0,
                duration_sec=0.0,
                method="rule",
                model_version="temporal_rules_v1.1",
                confidence=0.86,
                severity="Informational",
                system_caption="Table T1 became OCCUPIED (1 occupants).",
                evidence_json=json.dumps({"trigger": "table_state_transition", "occupant_count": 1}),
                vlm_status="disabled",
                clip_id=c1["clip_id"],
            ))
            db.commit()

            # Manager and Owner allowed; Administrator denied
            ev_list = list_supervisor_events(camera_id="cam_p2", event_type=None, severity=None, limit=20, db=db, current_user=self.manager_user)
            self.assertEqual(ev_list["events"][0]["evidence"]["occupant_count"], 1)
            meta_res = get_clip_metadata(c1["clip_id"], db=db, current_user=self.owner_user)
            self.assertEqual(meta_res["sha256_checksum"], c1["sha256_checksum"])
            stream_res = stream_clip_video(c1["clip_id"], db=db, current_user=self.manager_user)
            self.assertEqual(stream_res.path, c1["file_path"])

            vlm_api_res = trigger_event_vlm_describe("evt_p2_db_01", db=db, current_user=self.manager_user)
            self.assertEqual(vlm_api_res["vlm_status"], "disabled")

            with self.assertRaises(HTTPException) as ctx:
                require_role("owner", "manager")(self.admin_user)
            self.assertEqual(ctx.exception.status_code, 403)
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
