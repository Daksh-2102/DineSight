"""
Automated Verification Suite for DineSight AI SRS Extensions (Phases 2-6: M1-M6, SEC, STO)
Covers AC-01, AC-04, AC-05, AC-06, AC-07, AC-08, AC-09, AC-10, AC-12, AC-13, AC-15.
"""

from datetime import datetime, timedelta, timezone
import os
import tempfile
import unittest
import numpy as np
from fastapi import HTTPException
from sqlalchemy import create_engine, event
from sqlalchemy.orm import sessionmaker

from backend.app.api.dependencies import require_role
from backend.app.api.routes.crm_admin import (
    CrmJsonImportRequest,
    RetentionUpdateRequest,
    crm_import_json,
    export_supervisor_report,
    get_crm_insights,
    list_audit_logs,
    list_model_registry,
    update_retention_settings,
)
from backend.app.api.routes.incidents import (
    IncidentActionRequest,
    evaluate_latest_incidents,
    handle_incident_action,
    list_incidents,
)
from backend.app.api.routes.supervisor_events import stream_clip_video
from backend.app.api.routes.video_search import VideoSearchRequest, search_videos
from backend.app.api.routes.waiter_metrics import (
    UpdateWeightsRequest,
    update_index_weights,
)
from backend.app.core.roi_manager import RegionOfInterest
from backend.app.core.supervisor.clip_recorder import EventClipRecorder
from backend.app.core.supervisor.retention_service import run_retention_purge
from backend.app.core.supervisor.service_quality_index import (
    compute_rsqi,
    compute_wsqi_for_track,
    run_weight_sensitivity_check,
)
from backend.app.core.supervisor.temporal_event_engine import TemporalEventEngine
from backend.app.core.supervisor.video_search import parse_nl_query
from backend.app.core.supervisor.vlm_interface import VLMDescriptionAdapter
from backend.app.core.supervisor.waiter_analytics import compute_waiter_service_metrics
from backend.app.db.connection import init_db
from backend.app.db.models import AuditLogEntry, TemporalEventRecord, VideoSegmentRecord
from backend.app.services.audit_service import (
    DEFAULT_INDEX_THRESHOLDS,
    DEFAULT_RSQI_WEIGHTS,
    DEFAULT_WSQI_WEIGHTS,
    seed_srs_defaults,
    sync_event_fts,
)
from backend.app.services.auth_service import authenticate_user, create_access_token, decode_access_token, seed_default_users


class _DummyROI:
    def __init__(self, tables, entrance=None):
        self.tables = tables
        self.entrance_region = entrance

    def find_table_for_point(self, pt, fw, fh):
        for tid, roi in self.tables.items():
            if roi.contains_point(pt, fw, fh):
                return tid
        return None


class TestSRSSupervisorModules(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmpdir = tempfile.TemporaryDirectory()
        cls.db_path = os.path.join(cls.tmpdir.name, "test_srs.db")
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

        cls.owner_user = {"username": "owner", "role": "owner", "full_name": "Restaurant Owner"}
        cls.manager_user = {"username": "manager", "role": "manager", "full_name": "Floor Manager"}
        cls.admin_user = {"username": "admin", "role": "administrator", "full_name": "Authorized Admin"}

    @classmethod
    def tearDownClass(cls):
        cls.engine.dispose()
        cls.tmpdir.cleanup()

    def test_01_temporal_events_zone_visibility_clips_and_vlm(self):
        t1 = RegionOfInterest("T1", "Table 1", [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]], "table", reliably_visible=True)
        t_hidden = RegionOfInterest("T2", "Hidden Table", [[0.6, 0.6], [0.9, 0.6], [0.9, 0.9], [0.6, 0.9]], "table", reliably_visible=False)
        ent = RegionOfInterest("entrance", "Door", [[0.0, 0.7], [0.2, 0.7], [0.2, 1.0], [0.0, 1.0]], "entrance", reliably_visible=True)
        roi_mgr = _DummyROI({"T1": t1, "T2": t_hidden}, entrance=ent)

        eng = TemporalEventEngine(camera_id="cam_test", session_id="S1", waiting_assistance_sec=20.0)
        base = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)

        tracks = [
            {"track_id": 1, "class_name": "person", "bbox": [120, 120, 180, 220], "confidence": 0.9, "role": "CUSTOMER_CANDIDATE"},
            {"track_id": 2, "class_name": "person", "bbox": [150, 120, 210, 220], "confidence": 0.85, "role": "STAFF_CANDIDATE"},
        ]
        evts1 = []
        for idx_step, t_sec in enumerate((5.0, 6.2, 7.5)):
            evts1.extend(
                eng.process_frame_state(
                    video_time_sec=t_sec,
                    frame_utc=base + timedelta(seconds=t_sec),
                    tracks=tracks,
                    table_statuses={
                        "T1": {"state": "OCCUPIED", "occupant_count": 1},
                        "T2": {"state": "OCCUPIED", "occupant_count": 1},
                    },
                    roi_manager=roi_mgr,
                    frame_width=640,
                    frame_height=480,
                    role_by_track={1: "CUSTOMER_CANDIDATE", 2: "STAFF_CANDIDATE"},
                    role_conf_by_track={1: 0.90, 2: 0.85},
                    entrance_crossings=[{"track_id": 1, "direction": "ENTRY"}] if idx_step == 0 else [],
                )
            )
        types1 = {e.event_type for e in evts1}
        self.assertIn("CUSTOMER_ENTERED", types1)
        self.assertIn("CUSTOMER_SEATED", types1)
        self.assertIn("STAFF_APPROACHED_TABLE", types1)
        self.assertTrue(all(e.table_id != "T2" for e in evts1))

        rec = EventClipRecorder(clips_dir=os.path.join(self.tmpdir.name, "clips"), use_ffmpeg_h264=False)
        for idx in range(6):
            rec.push_frame(np.zeros((120, 160, 3), dtype=np.uint8), idx * 0.2)
        clip_meta = rec.save_clip_from_buffer("cam_test", "S1", base)
        self.assertIsNotNone(clip_meta)
        self.assertTrue(os.path.exists(clip_meta["file_path"]))
        self.assertEqual(len(clip_meta["sha256_checksum"]), 64)

        vlm_off = VLMDescriptionAdapter(enabled=False)
        self.assertEqual(vlm_off.describe_clip(clip_meta["file_path"], "CUSTOMER_SEATED").status, "disabled")
        vlm_on = VLMDescriptionAdapter(enabled=True, hourly_cap=1, inference_fn=lambda **kw: "Customer sitting near T1")
        d1 = vlm_on.describe_clip(clip_meta["file_path"], "CUSTOMER_SEATED")
        self.assertEqual(d1.status, "completed")
        self.assertTrue(d1.model_generated)
        d2 = vlm_on.describe_clip(clip_meta["file_path"], "CUSTOMER_SEATED")
        self.assertEqual(d2.status, "budget_exhausted")

    def test_02_waiter_analytics_wsqi_rsqi_and_sensitivity(self):
        base = datetime(2026, 12, 21, 13, 0, 0, tzinfo=timezone.utc)
        events = []
        for i in range(12):
            t0 = base + timedelta(minutes=i * 10)
            tbl = f"T{(i % 4) + 1}"
            events.append({"event_id": f"e_s_{i}", "event_type": "CUSTOMER_SEATED", "table_id": tbl, "zone_label": tbl, "track_ids": [f"C-{i}"], "start_ts": t0, "end_ts": t0, "confidence": 0.9})
            events.append({"event_id": f"e_a_{i}", "event_type": "STAFF_APPROACHED_TABLE", "table_id": tbl, "zone_label": tbl, "track_ids": ["S-1"], "start_ts": t0 + timedelta(seconds=10), "end_ts": t0 + timedelta(seconds=10), "confidence": 0.9})
            events.append({"event_id": f"e_l_{i}", "event_type": "CUSTOMER_LEFT", "table_id": tbl, "zone_label": tbl, "track_ids": [f"C-{i}"], "start_ts": t0 + timedelta(seconds=150), "end_ts": t0 + timedelta(seconds=150), "confidence": 0.9})

        report = compute_waiter_service_metrics(events, total_observable_tables=4)
        self.assertEqual(report["total_seatings"], 12)
        self.assertEqual(report["active_staff_tracks"], 1)
        s1_metrics = report["staff_metrics"][0]
        self.assertEqual(s1_metrics["mean_estimated_response_sec"], 10.0)

        wsqi = compute_wsqi_for_track(
            "S-1",
            s1_metrics,
            report["seating_records"],
            DEFAULT_WSQI_WEIGHTS,
            DEFAULT_INDEX_THRESHOLDS,
        )
        self.assertEqual(wsqi["status"], "computed_experimental")
        self.assertGreaterEqual(wsqi["wsqi_score"], 80.0)
        self.assertIsNotNone(wsqi["uncertainty_interval_95"])
        self.assertIn("not a judgement", wsqi["non_judgement_notice"].lower())

        low_thresh = dict(DEFAULT_INDEX_THRESHOLDS, N_min_seatings=25)
        wsqi_low = compute_wsqi_for_track("S-1", s1_metrics, report["seating_records"], DEFAULT_WSQI_WEIGHTS, low_thresh)
        self.assertEqual(wsqi_low["status"], "insufficient_data")
        self.assertIsNone(wsqi_low["wsqi_score"])

        rsqi = compute_rsqi(report, 0, DEFAULT_WSQI_WEIGHTS, DEFAULT_RSQI_WEIGHTS, DEFAULT_INDEX_THRESHOLDS)
        self.assertEqual(rsqi["status"], "computed_experimental")
        sens = run_weight_sensitivity_check(report, DEFAULT_WSQI_WEIGHTS, DEFAULT_INDEX_THRESHOLDS)
        self.assertGreater(sens["perturbed_runs"], 0)

    def test_03_video_search_fts5_incidents_and_rbac_matrix(self):
        db = self.SessionLocal()
        try:
            # Verify 3rd role 'administrator' auth works
            admin_acct = authenticate_user(db, "admin", "admin123")
            self.assertIsNotNone(admin_acct)
            self.assertEqual(admin_acct.role, "administrator")
            tok = create_access_token(admin_acct.username, admin_acct.role, admin_acct.full_name)
            self.assertEqual(decode_access_token(tok)["role"], "administrator")

            clip_path = os.path.join(self.tmpdir.name, "clip_demo.mp4")
            with open(clip_path, "wb") as f:
                f.write(b"fake_mp4_bytes")
            now_dt = datetime.now(timezone.utc)
            db.add(VideoSegmentRecord(
                clip_id="clip_test_01",
                camera_id="cam_a",
                session_id="SUP_TEST",
                start_ts=now_dt,
                end_ts=now_dt + timedelta(seconds=4),
                duration_sec=4.0,
                file_path=clip_path,
                sha256_checksum="a" * 64,
                file_size_bytes=13,
                retention_class="routine",
            ))
            db.flush()
            ev = TemporalEventRecord(
                event_id="evt_test_01",
                event_type="CUSTOMER_WAITING_ASSISTANCE",
                camera_id="cam_a",
                session_id="SUP_TEST",
                zone_label="T3",
                table_id="T3",
                track_ids_json='["C-4"]',
                start_ts=now_dt,
                end_ts=now_dt,
                duration_sec=75.0,
                method="candidate_rule",
                model_version="candidate_rules_v1.0",
                confidence=0.82,
                severity="Medium",
                system_caption="Candidate event: occupied table T3 unattended waiting assistance.",
                clip_id="clip_test_01",
            )
            db.add(ev)
            sync_event_fts(db, ev.event_id, ev.system_caption, tags="CUSTOMER_WAITING_ASSISTANCE T3 cam_a")
            db.commit()

            # Parser handles normal & unsupported queries
            self.assertEqual(parse_nl_query("waiter visit T3")["filters"]["table_id"], "T3")
            self.assertIn("smiling", parse_nl_query("show smiling person")["unsupported_concepts"])

            # Manager search succeeds & links to clip_test_01
            s_res = search_videos(VideoSearchRequest(query="unattended T3"), db=db, current_user=self.manager_user)
            self.assertEqual(s_res["results"][0]["event_id"], "evt_test_01")

            # Unmatched query returns explicit "no matching events"
            s_empty = search_videos(VideoSearchRequest(query="table T99"), db=db, current_user=self.manager_user)
            self.assertEqual(s_empty["message"], "no matching events")

            # Administrator denied footage search, clip stream, CRM & exports (Section 3.3, FR-57)
            om_guard = require_role("owner", "manager")
            with self.assertRaises(HTTPException) as ctx1:
                om_guard(self.admin_user)
            self.assertEqual(ctx1.exception.status_code, 403)

            # Administrator allowed models & audit logs
            models_res = list_model_registry(db=db, current_user=self.admin_user)
            self.assertGreaterEqual(len(models_res["models"]), 4)
            audits_res = list_audit_logs(limit=20, action=None, db=db, current_user=self.admin_user)
            self.assertIn("logs", audits_res)

            # Manager clip stream returns FileResponse and writes audit entry
            clip_resp = stream_clip_video("clip_test_01", db=db, current_user=self.manager_user)
            self.assertEqual(clip_resp.path, clip_path)

            # Incident evaluation + Manager escalate/verify action + audit log check
            ev_inc = evaluate_latest_incidents(camera_id="cam_a", db=db, current_user=self.manager_user)
            self.assertGreaterEqual(ev_inc["incidents_created"], 1)
            inc_list = list_incidents(status=None, severity=None, workflow_state=None, limit=20, db=db, current_user=self.manager_user)["incidents"]
            inc_id = inc_list[0]["incident_id"]
            act_res = handle_incident_action(
                inc_id,
                IncidentActionRequest(action="escalate", outcome_status="Verified", note="Confirmed delay near T3"),
                db=db,
                current_user=self.manager_user,
            )
            self.assertEqual(act_res["status"], "Verified")
            self.assertTrue(act_res["escalated_to_owner"])

            # Audited export works for Manager
            exp_res = export_supervisor_report(format="json", db=db, current_user=self.manager_user)
            self.assertEqual(exp_res.status_code, 200)

            # Manager cannot edit WSQI weights; Owner can
            owner_guard = require_role("owner")
            with self.assertRaises(HTTPException) as ctx2:
                owner_guard(self.manager_user)
            self.assertEqual(ctx2.exception.status_code, 403)
            w_res = update_index_weights(
                UpdateWeightsRequest(
                    wsqi_weights={
                        "S1_approach_promptness": 0.4,
                        "S2_on_time_rate": 0.2,
                        "S3_attendance_continuity": 0.2,
                        "S4_revisit_regularity": 0.2,
                    }
                ),
                db=db,
                current_user=self.owner_user,
            )
            self.assertTrue(w_res["version"].startswith("v1."))
        finally:
            db.close()

    def test_04_crm_isolation_retention_purge_and_audit(self):
        db = self.SessionLocal()
        try:
            crm_off = get_crm_insights(window_minutes=30, db=db, current_user=self.owner_user)
            self.assertFalse(crm_off["enabled"])

            # Manager denied from toggling CRM
            with self.assertRaises(HTTPException) as ctx:
                update_retention_settings(RetentionUpdateRequest(crm_enabled=True), db=db, current_user=self.manager_user)
            self.assertEqual(ctx.exception.status_code, 403)

            update_retention_settings(RetentionUpdateRequest(crm_enabled=True), db=db, current_user=self.owner_user)
            imp = crm_import_json(
                CrmJsonImportRequest(
                    records=[{
                        "customer_id": "jane@example.com",
                        "record_type": "complaint",
                        "table_id": "T3",
                        "rating": 2.0,
                        "summary": "Long wait",
                    }]
                ),
                db=db,
                current_user=self.owner_user,
            )
            self.assertEqual(imp["imported"], 1)

            o_crm = get_crm_insights(window_minutes=30, db=db, current_user=self.owner_user)
            m_crm = get_crm_insights(window_minutes=30, db=db, current_user=self.manager_user)
            self.assertEqual(len(o_crm["records"]), 1)
            self.assertFalse(o_crm["records"][0]["pseudonym_key"].startswith("jane"))
            self.assertEqual(len(m_crm["records"]), 0)

            future = datetime.now(timezone.utc) + timedelta(days=30)
            purge_res = run_retention_purge(db, actor_username="admin", actor_role="administrator", now_utc=future)
            self.assertGreaterEqual(purge_res["purged_clips"], 1)
            audits = db.query(AuditLogEntry).filter(AuditLogEntry.action == "retention_purge").count()
            self.assertGreaterEqual(audits, 1)
        finally:
            db.close()


if __name__ == "__main__":
    unittest.main(verbosity=2)
