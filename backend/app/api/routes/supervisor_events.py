"""
DineSight AI - Supervisor Module 1 API Routes (Temporal Events, Zones & Authenticated Clips)
===========================================================================================
Covers FR-03, FR-06, FR-11 to FR-15, FR-36, FR-38, FR-59:
- Offline replay / analysis of recorded videos into TemporalEventRecord + EventClips + FTS5
- Camera-permission enforced event browser
- Authenticated clip streaming & thumbnails (Administrator denied footage access per Sec 3.3)
"""

from datetime import datetime, timezone
import json
import os
import re
import uuid
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.app.api.dependencies import assert_camera_permitted, get_live_service, get_permitted_cameras, require_role
from backend.app.core.intelligence.role_classifier import RoleClassifier
from backend.app.core.roi_manager import ROIManager
from backend.app.core.supervisor.clip_recorder import EventClipRecorder
from backend.app.core.supervisor.incident_engine import evaluate_events_into_incidents
from backend.app.core.supervisor.pose_behavior_analyzer import analyze_video_behavior
from backend.app.core.supervisor.service_quality_index import compute_rsqi
from backend.app.core.supervisor.temporal_event_engine import analyze_recorded_video_events
from backend.app.core.supervisor.vlm_interface import VLMDescriptionAdapter
from backend.app.core.supervisor.waiter_analytics import compute_waiter_service_metrics
from backend.app.core.video_catalog import VIDEO_CATALOG, infer_catalog_for_path, load_roi_capabilities
from backend.app.db.connection import SessionLocal, get_db
from backend.app.db.models import (
    IntelligenceEvaluationRecord,
    OperationalIncidentRecord,
    TemporalEventRecord,
    TrackSessionRecord,
    VideoSegmentRecord,
)
from backend.app.services.audit_service import (
    get_active_index_config,
    get_retention_policy,
    record_audit,
    sync_event_fts,
)
from backend.app.services.live_state_service import LiveStateService

router = APIRouter(prefix="/supervisor", tags=["Supervisor Events & Clips"])

INCIDENTS_VIDEO_DIR = os.path.join("dataset", "videos", "incidents")


class AnalyzeVideoRequest(BaseModel):
    video_id: str = Field(..., min_length=1, max_length=64)
    camera_id: str = Field(default="cam_main", min_length=1, max_length=64)
    max_frames: int = Field(default=120, ge=15, le=450)
    frame_stride: int = Field(default=2, ge=1, le=10)
    record_clips: bool = Field(default=True)


class BehaviorAnalyzeRequest(BaseModel):
    video_id: str = Field(..., min_length=1, max_length=96)
    camera_id: str = Field(default="cam_main", min_length=1, max_length=64)
    max_sampled_frames: int = Field(default=24, ge=4, le=60)
    use_local_vlm: bool = Field(default=False, description="Explicit opt-in for local SmolVLM-256M scene & behaviour description")


def _discover_incident_videos() -> Dict[str, Dict[str, str]]:
    found: Dict[str, Dict[str, str]] = {}
    if not os.path.isdir(INCIDENTS_VIDEO_DIR):
        return found
    for fname in sorted(os.listdir(INCIDENTS_VIDEO_DIR)):
        ext = os.path.splitext(fname)[1].lower()
        if ext not in (".mp4", ".avi", ".webm", ".mkv"):
            continue
        stem = re.sub(r"[^A-Za-z0-9_\-]+", "_", os.path.splitext(fname)[0]).strip("_")
        vid = f"inc_{stem}"[:64]
        custom_roi = "config/rois_incident_floor.json" if os.path.exists("config/rois_incident_floor.json") else "config/rois.json"
        low = stem.lower()
        if "fight_clip1" in low and os.path.exists("config/rois_fight_clip1.json"):
            custom_roi = "config/rois_fight_clip1.json"
        elif "georgia" in low and os.path.exists("config/rois_georgia_wing.json"):
            custom_roi = "config/rois_georgia_wing.json"
        found[vid] = {
            "video_id": vid,
            "filename": fname,
            "video_path": os.path.join(INCIDENTS_VIDEO_DIR, fname).replace("\\", "/"),
            "rois_path": custom_roi,
            "session_id": f"SUP_{vid}",
            "category": "incident_upload",
        }
    return found


def _resolve_video_and_roi(video_id: str) -> Dict[str, str]:
    inc_map = _discover_incident_videos()
    if video_id in inc_map:
        return inc_map[video_id]

    manifest_path = "dataset/manifests/videos.json"
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for v in data.get("videos", []):
            if v.get("video_id") == video_id:
                vpath = v.get("file_path", "")
                matched = infer_catalog_for_path(vpath)
                rois = (
                    matched["roi_config_path"]
                    if matched
                    else ("config/rois_1796713816471.json" if os.path.exists("config/rois_1796713816471.json") else "config/rois.json")
                )
                return {"video_path": vpath, "rois_path": rois, "session_id": f"SUP_{video_id}"}

    if video_id in VIDEO_CATALOG:
        entry = VIDEO_CATALOG[video_id]
        return {
            "video_path": entry["video_path"],
            "rois_path": entry["roi_config_path"],
            "session_id": entry.get("default_session_id", f"SUP_{video_id}"),
        }

    if video_id == "1796713816471" and os.path.exists("1796713816471.mp4"):
        return {
            "video_path": "1796713816471.mp4",
            "rois_path": "config/rois_1796713816471.json",
            "session_id": "SUP_1796713816471",
        }
    raise HTTPException(status_code=404, detail=f"Video '{video_id}' not found in manifest, catalog, or incidents folder.")


@router.get("/videos", summary="List Calibrated & Incident Videos Available for Event & Behavior Analysis")
def list_supervisor_videos(
    current_user: dict = Depends(require_role("owner", "manager")),
):
    items: List[Dict[str, Any]] = []
    seen = set()
    seen_paths = set()
    for vid, meta in _discover_incident_videos().items():
        items.append({
            "video_id": vid,
            "filename": meta["filename"],
            "file_path": meta["video_path"],
            "rois_path": meta["rois_path"],
            "exists": os.path.exists(meta["video_path"]),
            "category": "incident_upload",
        })
        seen.add(vid)
        seen_paths.add(os.path.normpath(meta["video_path"]).lower())

    manifest_path = "dataset/manifests/videos.json"
    if os.path.exists(manifest_path):
        with open(manifest_path, "r", encoding="utf-8") as f:
            data = json.load(f)
        for v in data.get("videos", []):
            vid = v.get("video_id")
            vpath = v.get("file_path", "")
            norm_p = os.path.normpath(vpath).lower()
            if vid in seen or norm_p in seen_paths or not os.path.exists(vpath):
                continue
            matched = infer_catalog_for_path(vpath)
            items.append({
                "video_id": vid,
                "filename": v.get("filename", os.path.basename(vpath)),
                "file_path": vpath,
                "rois_path": matched["roi_config_path"] if matched else "config/rois_1796713816471.json",
                "exists": True,
                "category": "cctv_dataset",
            })
            seen.add(vid)
            seen_paths.add(norm_p)

    for src_id, meta in VIDEO_CATALOG.items():
        vp = meta.get("video_path", "")
        norm_p = os.path.normpath(vp).lower()
        if src_id in seen or norm_p in seen_paths or not os.path.exists(vp):
            continue
        seen.add(src_id)
        seen_paths.add(norm_p)
        items.append({
            "video_id": src_id,
            "filename": os.path.basename(vp),
            "file_path": vp,
            "rois_path": meta["roi_config_path"],
            "exists": True,
            "category": "sample_catalog",
        })
    return {"videos": items, "incidents_folder": INCIDENTS_VIDEO_DIR.replace("\\", "/")}


@router.get("/manager-insights", summary="Unified Manager Operations Brief & Per-Recording Customer/Waiter Counts")
def get_manager_insights(
    db: Session = Depends(get_db),
    live_service: LiveStateService = Depends(get_live_service),
    current_user: dict = Depends(require_role("owner", "manager")),
):
    """
    Aggregates real customer & waiter counts (when present), scene/occupancy classifications,
    event & incident flags, and Service Quality (RSQI) across EVERY recording in the project
    so floor managers get immediate actionable visibility without hunting across pages.
    """
    inv_map: Dict[str, Any] = {}
    inv_path = "data/video_role_inventory.json"
    if os.path.exists(inv_path):
        try:
            with open(inv_path, "r", encoding="utf-8") as f:
                inv_map = json.load(f).get("videos", {}) or {}
        except Exception:
            inv_map = {}

    # Latest Phase 1 intelligence evaluations keyed by normalized file_path
    intel_by_path: Dict[str, IntelligenceEvaluationRecord] = {}
    for row in db.query(IntelligenceEvaluationRecord).order_by(IntelligenceEvaluationRecord.created_at.desc()).limit(100).all():
        np_k = os.path.normpath(row.file_path or "").lower()
        if np_k and np_k not in intel_by_path:
            intel_by_path[np_k] = row

    all_events = db.query(TemporalEventRecord).order_by(TemporalEventRecord.start_ts.desc()).limit(1500).all()
    all_incs = db.query(OperationalIncidentRecord).order_by(OperationalIncidentRecord.created_at.desc()).limit(300).all()

    open_incs_total = sum(1 for i in all_incs if (i.workflow_state or "open") in ("open", "escalated"))
    candidate_incs_total = sum(1 for i in all_incs if i.status == "Candidate")

    # Waiter / RSQI summary across indexed DB sessions
    ev_dicts = [
        {
            "event_id": r.event_id,
            "event_type": r.event_type,
            "zone_label": r.zone_label,
            "table_id": r.table_id,
            "track_ids": json.loads(r.track_ids_json or "[]"),
            "start_ts": r.start_ts,
            "end_ts": r.end_ts or r.start_ts,
            "confidence": r.confidence,
        }
        for r in reversed(all_events)
    ]
    w_rep = compute_waiter_service_metrics(events=ev_dicts)
    cfg = get_active_index_config(db)
    verified_cnt = db.query(OperationalIncidentRecord).filter(OperationalIncidentRecord.status == "Verified").count()
    rsqi = compute_rsqi(
        waiter_report=w_rep,
        verified_incidents_count=verified_cnt,
        wsqi_weights=json.loads(cfg.wsqi_weights_json),
        rsqi_weights=json.loads(cfg.rsqi_weights_json),
        thresholds=json.loads(cfg.thresholds_json),
        config_version=cfg.version,
    )

    # Map video_id alias for Behavior & VLM runner
    inc_by_path = {
        os.path.normpath(v["video_path"]).lower(): k
        for k, v in _discover_incident_videos().items()
    }
    manifest_by_path: Dict[str, str] = {}
    if os.path.exists("dataset/manifests/videos.json"):
        try:
            with open("dataset/manifests/videos.json", "r", encoding="utf-8") as mf:
                for mv in json.load(mf).get("videos", []):
                    manifest_by_path[os.path.normpath(mv.get("file_path", "")).lower()] = mv["video_id"]
        except Exception:
            pass

    live_rt = live_service.get_runtime_telemetry() if live_service else {}
    is_live_now = bool(live_service and live_service.is_pipeline_active())
    live_path_norm = os.path.normpath(str(live_rt.get("video_source") or "")).lower() if is_live_now else ""

    recordings: List[Dict[str, Any]] = []
    tot_cust = 0
    tot_waiters = 0
    waiter_videos = 0
    fight_flagged_videos = 0

    for src_id, meta in VIDEO_CATALOG.items():
        vp = meta.get("video_path", "")
        if not vp or not os.path.exists(vp):
            continue
        norm_p = os.path.normpath(vp).lower()
        caps = load_roi_capabilities(meta["roi_config_path"])
        inv = inv_map.get(src_id, {})
        intel_row = intel_by_path.get(norm_p)

        c_cnt = int(inv.get("customer_count", intel_row.customer_count if intel_row else 0) or 0)
        w_cnt = int(inv.get("waiter_count", intel_row.waiter_count if intel_row else 0) or 0)
        u_cnt = int(inv.get("unknown_count", intel_row.unknown_count if intel_row else 0) or 0)
        scene_lbl = inv.get("scene_label") or (intel_row.scene_label if intel_row else "RESTAURANT")
        occ_lbl = inv.get("occupancy_label") or (intel_row.occupancy_label if intel_row else ("NON_EMPTY" if c_cnt > 0 else "EMPTY"))
        if scene_lbl == "NON_RESTAURANT":
            c_cnt = 0
            w_cnt = 0
            occ_lbl = "NOT_APPLICABLE"

        stem = os.path.splitext(os.path.basename(vp))[0]
        def_sid = meta.get("default_session_id", "")
        matching_sids = {def_sid, f"{def_sid}_LIVE", f"SUP_{stem}", f"SUP_inc_{stem}", f"SUP_{src_id}"}
        if norm_p in manifest_by_path:
            matching_sids.add(f"SUP_{manifest_by_path[norm_p]}")

        vid_evts = [e for e in all_events if e.session_id in matching_sids]
        vid_incs = [i for i in all_incs if i.session_id in matching_sids]
        has_unusual = any(e.event_type == "UNUSUAL_INTERACTION" for e in vid_evts) or any(
            i.category == "possible_unusual_interaction" for i in vid_incs
        )
        vlm_note = next((e.vlm_description for e in vid_evts if e.vlm_description), None)

        tot_cust += c_cnt
        tot_waiters += w_cnt
        if w_cnt > 0:
            waiter_videos += 1
        if has_unusual:
            fight_flagged_videos += 1

        sup_vid = inc_by_path.get(norm_p) or manifest_by_path.get(norm_p) or src_id
        is_this_live = bool(is_live_now and live_path_norm == norm_p)

        if has_unusual:
            insight_line = "Unusual/altercation spikes flagged — inspect clip & verify incident."
        elif scene_lbl == "NON_RESTAURANT":
            insight_line = "Non-restaurant control stream (dining occupancy skipped)."
        elif occ_lbl == "EMPTY" and c_cnt == 0 and w_cnt == 0:
            insight_line = "Empty floor baseline — all configured tables vacant."
        elif w_cnt > 0:
            insight_line = f"Active service: {c_cnt} customers & {w_cnt} waiter(s) tracked."
        else:
            insight_line = f"Observed dining activity: {c_cnt} customers; no uniformed waiter detected in angle."

        recordings.append({
            "source_id": src_id,
            "supervisor_video_id": sup_vid,
            "session_id": def_sid,
            "label": meta["label"],
            "filename": os.path.basename(vp),
            "scene_label": scene_lbl,
            "occupancy_label": occ_lbl,
            "customer_count": c_cnt,
            "waiter_count": w_cnt,
            "unknown_count": u_cnt,
            "waiters_present": w_cnt > 0,
            "table_count": len(caps.get("table_ids", [])),
            "queue_supported": caps.get("queue_supported", False),
            "entrance_supported": caps.get("entrance_supported", False),
            "events_count": len(vid_evts),
            "incidents_count": len(vid_incs),
            "unusual_flagged": has_unusual,
            "vlm_summary": vlm_note,
            "insight": insight_line,
            "is_live": is_this_live,
        })

    recommended_actions: List[str] = []
    if open_incs_total > 0:
        recommended_actions.append(
            f"Review {open_incs_total} open candidate incident(s) (including fighting alerts) in Behavior, Fights & VLM -> Verify Incidents."
        )
    if waiter_videos > 0:
        recommended_actions.append(
            f"Waiters actively tracked across {waiter_videos} restaurant videos ({tot_waiters} waiter tracks total); monitor RSQI ({rsqi.get('rsqi_score')}) in Waiter & Service Quality."
        )
    if not recommended_actions:
        recommended_actions.append("All active cameras operating normally; switch feeds anytime in Floor & Camera.")

    return {
        "brief": {
            "total_recordings": len(recordings),
            "total_customers_detected": tot_cust,
            "total_waiters_detected": tot_waiters,
            "videos_with_waiters": waiter_videos,
            "fight_flagged_videos": fight_flagged_videos,
            "open_incidents": open_incs_total,
            "candidate_incidents": candidate_incs_total,
            "active_staff_tracks": w_rep.get("active_staff_tracks", 0),
            "observed_seatings": w_rep.get("total_seatings", 0),
            "rsqi_score": rsqi.get("rsqi_score"),
            "rsqi_status": rsqi.get("status"),
            "live_customer_count": live_rt.get("customer_count", 0) if is_live_now else None,
            "live_waiter_count": live_rt.get("waiter_count", 0) if is_live_now else None,
            "recommended_actions": recommended_actions,
        },
        "recordings": recordings,
    }


@router.post("/analyze-video", summary="Analyze Recorded Video into Temporal Events & Clips")
def analyze_video_endpoint(
    payload: AnalyzeVideoRequest,
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner", "manager")),
):
    assert_camera_permitted(payload.camera_id, current_user, db)
    info = _resolve_video_and_roi(payload.video_id)
    vpath = info["video_path"]
    if not os.path.exists(vpath):
        raise HTTPException(status_code=404, detail=f"Video file missing on disk: {vpath}")

    clip_rec = EventClipRecorder() if payload.record_clips else None
    role_clf = RoleClassifier()
    analysis = analyze_recorded_video_events(
        video_path=vpath,
        rois_path=info["rois_path"],
        camera_id=payload.camera_id,
        session_id=info["session_id"],
        max_frames=payload.max_frames,
        frame_stride=payload.frame_stride,
        role_classifier_fn=role_clf.as_occupancy_role_fn(),
    )

    stored_events: List[TemporalEventRecord] = []
    clips_created = 0
    for ev in analysis["events"]:
        clip_id = None
        if clip_rec is not None and ev["event_type"] in (
            "CUSTOMER_SEATED",
            "STAFF_APPROACHED_TABLE",
            "CUSTOMER_WAITING_ASSISTANCE",
            "UNUSUAL_INTERACTION",
            "CUSTOMER_LEFT",
        ):
            v_sec = float((ev.get("metadata") or {}).get("video_time_sec", 0.0))
            ev_dt = datetime.fromisoformat(ev["start_ts"])
            d_scope = f"{ev.get('table_id') or ev.get('zone_label') or 'floor'}:{ev['event_type']}"
            clip_meta = clip_rec.save_clip_from_video_window(
                video_path=vpath,
                camera_id=payload.camera_id,
                session_id=info["session_id"],
                center_time_sec=v_sec,
                event_ts=ev_dt,
                retention_class="routine",
                dedup_scope=d_scope,
            )
            if clip_meta:
                clip_id = clip_meta["clip_id"]
                if not clip_meta.get("reused_existing"):
                    db.add(
                        VideoSegmentRecord(
                            clip_id=clip_meta["clip_id"],
                            camera_id=clip_meta["camera_id"],
                            session_id=clip_meta["session_id"],
                            start_ts=clip_meta["start_ts"],
                            end_ts=clip_meta["end_ts"],
                            duration_sec=clip_meta["duration_sec"],
                            file_path=clip_meta["file_path"],
                            sha256_checksum=clip_meta["sha256_checksum"],
                            file_size_bytes=clip_meta["file_size_bytes"],
                            retention_class="routine",
                            thumbnails_json=json.dumps(clip_meta["thumbnails"]),
                        )
                    )
                    db.flush()
                    clips_created += 1

        rec = TemporalEventRecord(
            event_id=ev["event_id"],
            event_type=ev["event_type"],
            camera_id=ev["camera_id"],
            session_id=ev["session_id"],
            zone_label=ev.get("zone_label"),
            table_id=ev.get("table_id"),
            track_ids_json=json.dumps(ev.get("track_ids", [])),
            start_ts=datetime.fromisoformat(ev["start_ts"]),
            end_ts=datetime.fromisoformat(ev["end_ts"]) if ev.get("end_ts") else None,
            duration_sec=float(ev.get("duration_sec", 0.0)),
            method=ev.get("method", "rule"),
            model_version=ev.get("model_version", "temporal_rules_v1.1"),
            confidence=float(ev.get("confidence", 0.0)),
            severity=ev.get("severity", "Informational"),
            system_caption=ev["system_caption"],
            evidence_json=json.dumps(ev.get("evidence", {})),
            vlm_status="disabled",
            clip_id=clip_id,
        )
        db.add(rec)
        stored_events.append(rec)
        sync_event_fts(
            db,
            event_id=rec.event_id,
            caption=rec.system_caption,
            tags=f"{rec.event_type} {rec.table_id or ''} {rec.zone_label or ''} {rec.camera_id}",
        )

    # Persist anonymous track session summaries
    for anon_lbl, r_val in analysis.get("track_roles", {}).items():
        try:
            raw_tid = int(anon_lbl.split("-", 1)[1])
        except Exception:
            raw_tid = 0
        obs = analysis.get("track_observations", {}).get(raw_tid, 0)
        cov = min(1.0, obs / max(1, analysis["processed_frames"]))
        db.add(
            TrackSessionRecord(
                session_id=info["session_id"],
                camera_id=payload.camera_id,
                raw_track_id=raw_tid,
                anonymous_label=anon_lbl,
                role_label=r_val,
                label_source="heuristic",
                observation_count=obs,
                observation_coverage=round(cov, 3),
                quality_flag="ok" if cov >= 0.35 else "insufficient_data",
            )
        )

    db.commit()
    created_incidents = evaluate_events_into_incidents(
        db,
        stored_events,
        camera_id=payload.camera_id,
        session_id=info["session_id"],
    )

    return {
        "session_id": info["session_id"],
        "camera_id": payload.camera_id,
        "processed_frames": analysis["processed_frames"],
        "events_emitted": len(stored_events),
        "clips_saved": clips_created,
        "incidents_created": len(created_incidents),
        "elapsed_sec": analysis["elapsed_sec"],
    }


@router.get("/events", summary="Browse Indexed Temporal Events (Owner / Manager)")
def list_supervisor_events(
    camera_id: Optional[str] = Query(None),
    event_type: Optional[str] = Query(None),
    severity: Optional[str] = Query(None),
    search: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
    offset: int = Query(0, ge=0),
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner", "manager")),
):
    safe_search = search.strip() if isinstance(search, str) else ""
    safe_limit = limit if isinstance(limit, int) else 50
    safe_offset = offset if isinstance(offset, int) else 0
    perms = get_permitted_cameras(current_user, db)
    q = db.query(TemporalEventRecord)
    if perms is not None:
        if len(perms) == 0:
            return {"events": [], "count": 0, "total": 0, "limit": safe_limit, "offset": safe_offset, "has_more": False, "unique_clips": 0, "vlm_described": 0}
        q = q.filter(TemporalEventRecord.camera_id.in_(perms))
    if camera_id:
        assert_camera_permitted(camera_id, current_user, db)
        q = q.filter(TemporalEventRecord.camera_id == camera_id)
    if event_type:
        q = q.filter(TemporalEventRecord.event_type == event_type)
    if severity:
        q = q.filter(TemporalEventRecord.severity == severity)
    if safe_search:
        like_term = f"%{safe_search}%"
        q = q.filter(
            (TemporalEventRecord.system_caption.ilike(like_term))
            | (TemporalEventRecord.table_id.ilike(like_term))
            | (TemporalEventRecord.zone_label.ilike(like_term))
            | (TemporalEventRecord.event_type.ilike(like_term))
            | (TemporalEventRecord.vlm_description.ilike(like_term))
        )

    total = q.count()
    unique_clips = q.filter(TemporalEventRecord.clip_id.isnot(None)).count()
    vlm_described = (
        q.filter(TemporalEventRecord.vlm_description.isnot(None))
        .filter(TemporalEventRecord.vlm_description != "")
        .count()
    )
    rows = q.order_by(TemporalEventRecord.start_ts.desc()).offset(safe_offset).limit(safe_limit).all()
    return {
        "count": len(rows),
        "total": total,
        "limit": safe_limit,
        "offset": safe_offset,
        "has_more": (safe_offset + len(rows)) < total,
        "unique_clips": unique_clips,
        "vlm_described": vlm_described,
        "events": [
            {
                "event_id": r.event_id,
                "event_type": r.event_type,
                "camera_id": r.camera_id,
                "session_id": r.session_id,
                "zone_label": r.zone_label,
                "table_id": r.table_id,
                "track_ids": json.loads(r.track_ids_json or "[]"),
                "start_ts": r.start_ts.isoformat(),
                "end_ts": r.end_ts.isoformat() if r.end_ts else None,
                "duration_sec": r.duration_sec,
                "method": r.method,
                "model_version": r.model_version,
                "confidence": r.confidence,
                "severity": r.severity,
                "system_caption": r.system_caption,
                "evidence": json.loads(r.evidence_json) if r.evidence_json else {},
                "vlm_description": r.vlm_description,
                "vlm_model_name": r.vlm_model_name,
                "vlm_model_version": r.vlm_model_version,
                "vlm_confidence": r.vlm_confidence,
                "vlm_status": r.vlm_status or "disabled",
                "clip_id": r.clip_id,
            }
            for r in rows
        ],
    }


@router.post("/events/{event_id}/vlm-describe", summary="Queue Optional Async VLM Description for an Event Clip")
def trigger_event_vlm_describe(
    event_id: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner", "manager")),
):
    ev = db.query(TemporalEventRecord).filter(TemporalEventRecord.event_id == event_id).first()
    if not ev:
        raise HTTPException(status_code=404, detail=f"Event '{event_id}' not found.")
    assert_camera_permitted(ev.camera_id, current_user, db)
    if not ev.clip_id:
        return {"event_id": event_id, "vlm_status": "no_clip_attached", "vlm_description": None}

    seg = db.query(VideoSegmentRecord).filter(VideoSegmentRecord.clip_id == ev.clip_id).first()
    if not seg or seg.is_purged or not os.path.exists(seg.file_path):
        return {"event_id": event_id, "vlm_status": "clip_unavailable", "vlm_description": None}

    pol = get_retention_policy(db)
    adapter = VLMDescriptionAdapter(
        enabled=bool(pol.vlm_enabled),
        hourly_cap=int(pol.vlm_hourly_cap),
        local_only=True,
        use_local_smolvlm=True,
    )
    if not adapter.enabled:
        ev.vlm_status = "disabled"
        db.commit()
        return {"event_id": event_id, "vlm_status": "disabled", "vlm_description": None}

    def _on_done(res):
        s = SessionLocal()
        try:
            row = s.query(TemporalEventRecord).filter(TemporalEventRecord.event_id == event_id).first()
            if row:
                row.vlm_status = res.status
                row.vlm_model_name = res.model_name
                row.vlm_model_version = res.model_version
                row.vlm_confidence = res.confidence
                if res.description:
                    row.vlm_description = res.description
                    sync_event_fts(
                        s,
                        event_id=row.event_id,
                        caption=row.system_caption,
                        vlm_description=row.vlm_description,
                        tags=f"{row.event_type} {row.table_id or ''}",
                    )
                s.commit()
        finally:
            s.close()

    ev.vlm_status = "queued"
    db.commit()
    adapter.analyze_clip_async(seg.file_path, ev.event_type, zone_label=ev.zone_label, on_complete=_on_done)
    return {"event_id": event_id, "vlm_status": "queued"}


@router.post("/events/batch-vlm-describe", summary="Run Local SmolVLM on Up to N Undescribed Incident Events (CPU-Safe)")
def batch_vlm_describe_incidents(
    max_events: int = Query(3, ge=1, le=5),
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner", "manager")),
):
    """
    Lightweight, capped CPU batch helper: runs local SmolVLM-256M-Instruct on up to
    `max_events` priority events (UNUSUAL_INTERACTION / CUSTOMER_WAITING_ASSISTANCE)
    that have an attached clip and no `vlm_description` yet.
    """
    perms = get_permitted_cameras(current_user, db)
    q = (
        db.query(TemporalEventRecord)
        .filter(TemporalEventRecord.clip_id.isnot(None))
        .filter(
            (TemporalEventRecord.vlm_description.is_(None))
            | (TemporalEventRecord.vlm_description == "")
        )
        .filter(
            TemporalEventRecord.event_type.in_([
                "UNUSUAL_INTERACTION",
                "CUSTOMER_WAITING_ASSISTANCE",
                "SERVICE_DELIVERY_ACTIVITY",
                "STAFF_APPROACHED_TABLE",
            ])
        )
    )
    if perms is not None:
        if not perms:
            return {"processed": 0, "results": []}
        q = q.filter(TemporalEventRecord.camera_id.in_(perms))

    # Prefer highest severity (UNUSUAL_INTERACTION first)
    candidates = q.order_by(TemporalEventRecord.start_ts.desc()).limit(30).all()
    priority_order = {
        "UNUSUAL_INTERACTION": 0,
        "CUSTOMER_WAITING_ASSISTANCE": 1,
        "SERVICE_DELIVERY_ACTIVITY": 2,
        "STAFF_APPROACHED_TABLE": 3,
    }
    candidates.sort(key=lambda r: priority_order.get(r.event_type, 9))

    pol = get_retention_policy(db)
    adapter = VLMDescriptionAdapter(
        enabled=True,
        hourly_cap=max(int(pol.vlm_hourly_cap), max_events),
        local_only=True,
        use_local_smolvlm=True,
    )

    results = []
    for ev in candidates:
        if len(results) >= max_events:
            break
        seg = db.query(VideoSegmentRecord).filter(VideoSegmentRecord.clip_id == ev.clip_id).first()
        if not seg or seg.is_purged or not os.path.exists(seg.file_path):
            continue
        res = adapter.describe_clip(
            clip_path=seg.file_path,
            event_type=ev.event_type,
            zone_label=ev.zone_label,
        )
        ev.vlm_status = res.status
        ev.vlm_model_name = res.model_name
        ev.vlm_model_version = res.model_version
        ev.vlm_confidence = res.confidence
        if res.description:
            ev.vlm_description = res.description
            sync_event_fts(
                db,
                event_id=ev.event_id,
                caption=ev.system_caption,
                vlm_description=res.description,
                tags=f"{ev.event_type} {ev.table_id or ''} {ev.zone_label or ''}",
            )
        results.append({
            "event_id": ev.event_id,
            "event_type": ev.event_type,
            "status": res.status,
            "latency_ms": res.latency_ms,
            "description": res.description,
        })
    db.commit()
    return {"processed": len(results), "results": results}


@router.post("/behavior-analyze", summary="Run 17-Keypoint Pose Body Language & Optional Local VLM Scene Analysis")
def analyze_behavior_and_vlm(
    payload: BehaviorAnalyzeRequest,
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner", "manager")),
):
    """
    Phase 2.2 Point 1 Engine:
    - Extracts 17-keypoint body language, posture, attention signals, and altercation/fall candidates
    - Runs optional local SmolVLM-256M scene & behaviour description when `use_local_vlm=True`
      or system `vlm_enabled=True`
    - Saves structured event + clip evidence + candidate incident when unusual activity is detected
    """
    assert_camera_permitted(payload.camera_id, current_user, db)
    info = _resolve_video_and_roi(payload.video_id)
    vpath = info["video_path"]
    if not os.path.exists(vpath):
        raise HTTPException(status_code=404, detail=f"Video file not found: {vpath}")

    beh = analyze_video_behavior(vpath, max_sampled_frames=payload.max_sampled_frames)
    keyframes = beh.pop("keyframes", [])

    pol = get_retention_policy(db)
    vlm_active = bool(payload.use_local_vlm or pol.vlm_enabled)
    adapter = VLMDescriptionAdapter(
        enabled=vlm_active,
        hourly_cap=int(pol.vlm_hourly_cap),
        local_only=True,
        use_local_smolvlm=vlm_active,
    )

    ev_type = (
        "UNUSUAL_INTERACTION"
        if beh["unusual_activity_flagged"]
        else ("CUSTOMER_WAITING_ASSISTANCE" if (beh.get("needs_assistance_flagged") or beh["attention_raised_hand_events"] >= 2) else "BEHAVIOR_SUMMARY")
    )
    vlm_res = adapter.describe_clip(
        clip_path=vpath,
        event_type=ev_type,
        zone_label="dining_floor",
        keyframes=keyframes,
    )

    now_dt = datetime.now(timezone.utc)
    clip_rec = EventClipRecorder()
    clip_center = (
        float(beh["altercation_candidates"][0]["video_time_sec"])
        if beh["altercation_candidates"]
        else 3.0
    )
    clip_meta = clip_rec.save_clip_from_video_window(
        video_path=vpath,
        camera_id=payload.camera_id,
        session_id=info["session_id"],
        center_time_sec=clip_center,
        event_ts=now_dt,
        retention_class="routine",
        dedup_scope=f"{payload.video_id}:behavior:{ev_type}",
    )
    clip_id = None
    if clip_meta:
        clip_id = clip_meta["clip_id"]
        if not clip_meta.get("reused_existing"):
            db.add(
                VideoSegmentRecord(
                    clip_id=clip_meta["clip_id"],
                    camera_id=clip_meta["camera_id"],
                    session_id=clip_meta["session_id"],
                    start_ts=clip_meta["start_ts"],
                    end_ts=clip_meta["end_ts"],
                    duration_sec=clip_meta["duration_sec"],
                    file_path=clip_meta["file_path"],
                    sha256_checksum=clip_meta["sha256_checksum"],
                    file_size_bytes=clip_meta["file_size_bytes"],
                    retention_class="routine",
                    thumbnails_json=json.dumps(clip_meta["thumbnails"]),
                )
            )
            db.flush()

    ev_id = f"evt_beh_{uuid.uuid4().hex[:10]}"
    ev_row = TemporalEventRecord(
        event_id=ev_id,
        event_type=ev_type,
        camera_id=payload.camera_id,
        session_id=info["session_id"],
        zone_label="dining_floor",
        table_id=None,
        track_ids_json="[]",
        start_ts=now_dt,
        end_ts=now_dt,
        duration_sec=0.0,
        method="pose_kinematics_v1",
        model_version="yolov8n-pose",
        confidence=0.82 if beh["unusual_activity_flagged"] else 0.78,
        severity="High" if beh["unusual_activity_flagged"] else "Informational",
        system_caption=beh["operational_insight"],
        evidence_json=json.dumps(beh),
        vlm_description=vlm_res.description,
        vlm_model_name=vlm_res.model_name if vlm_res.description else None,
        vlm_model_version=vlm_res.model_version if vlm_res.description else None,
        vlm_confidence=vlm_res.confidence,
        vlm_status=vlm_res.status,
        clip_id=clip_id,
    )
    db.add(ev_row)
    sync_event_fts(
        db,
        event_id=ev_id,
        caption=ev_row.system_caption,
        vlm_description=vlm_res.description,
        tags=f"{ev_type} {payload.video_id} body_language pose",
    )
    db.commit()

    created_incs = evaluate_events_into_incidents(
        db,
        [ev_row],
        camera_id=payload.camera_id,
        session_id=info["session_id"],
    )

    return {
        "event_id": ev_id,
        "video_id": payload.video_id,
        "clip_id": clip_id,
        "incidents_created": len(created_incs),
        "behavior_insights": beh,
        "vlm_insight": {
            "status": vlm_res.status,
            "model_name": vlm_res.model_name,
            "model_version": vlm_res.model_version,
            "confidence": vlm_res.confidence,
            "latency_ms": vlm_res.latency_ms,
            "description": vlm_res.description,
            "error": vlm_res.error,
        },
    }


@router.get("/zones", summary="Inspect Configured Zones & Visibility Flags (FR-06)")
def list_roi_zones(
    rois_path: str = Query("config/rois_1796713816471.json"),
    current_user: dict = Depends(require_role("owner", "manager", "administrator")),
):
    target = rois_path if os.path.exists(rois_path) else "config/rois.json"
    mgr = ROIManager(config_path=target)
    zones = []
    for tid, t in mgr.tables.items():
        zones.append({
            "id": tid,
            "name": t.name,
            "kind": "table",
            "reliably_visible": t.reliably_visible,
            "polygon": t.polygon_normalized,
        })
    for label, roi in (
        ("queue", mgr.queue_region),
        ("entrance", mgr.entrance_region),
        ("counter", mgr.counter_region),
        ("waiting", mgr.waiting_region),
    ):
        if roi is not None:
            zones.append({
                "id": roi.region_id,
                "name": roi.name,
                "kind": label,
                "reliably_visible": roi.reliably_visible,
                "polygon": roi.polygon_normalized,
            })
    return {"rois_path": target, "zones": zones}


@router.get("/clips/{clip_id}", summary="Get Authenticated Clip Metadata & Checksum")
def get_clip_metadata(
    clip_id: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner", "manager")),
):
    seg = db.query(VideoSegmentRecord).filter(VideoSegmentRecord.clip_id == clip_id).first()
    if not seg or seg.is_purged:
        raise HTTPException(status_code=404, detail="Clip not found or purged under retention policy.")
    assert_camera_permitted(seg.camera_id, current_user, db)
    return {
        "clip_id": seg.clip_id,
        "camera_id": seg.camera_id,
        "session_id": seg.session_id,
        "start_ts": seg.start_ts.isoformat(),
        "end_ts": seg.end_ts.isoformat(),
        "duration_sec": seg.duration_sec,
        "sha256_checksum": seg.sha256_checksum,
        "retention_class": seg.retention_class,
        "stream_url": f"/api/supervisor/clips/{seg.clip_id}/stream",
    }


@router.get("/clips/{clip_id}/stream", summary="Stream Authenticated Event Clip (Audited Playback)")
def stream_clip_video(
    clip_id: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner", "manager")),
):
    seg = db.query(VideoSegmentRecord).filter(VideoSegmentRecord.clip_id == clip_id).first()
    if not seg or seg.is_purged or not os.path.exists(seg.file_path):
        raise HTTPException(status_code=404, detail="Event clip unavailable or purged.")
    assert_camera_permitted(seg.camera_id, current_user, db)

    record_audit(
        db,
        actor_username=current_user["username"],
        actor_role=current_user["role"],
        action="clip_playback",
        target_type="video_segment",
        target_id=clip_id,
        new_state={"camera_id": seg.camera_id, "checksum": seg.sha256_checksum},
    )
    return FileResponse(seg.file_path, media_type="video/mp4", filename=f"{clip_id}.mp4")
