"""
DineSight AI - Supervisor Module 2 API Routes (Waiter Analytics, WSQI & RSQI)
=============================================================================
Covers FR-18 to FR-29:
- Per-track service indicators with coverage & quality flags
- Manual audited role correction (STAFF_CANDIDATE / CUSTOMER_CANDIDATE / UNKNOWN)
- Versioned WSQI & RSQI computation with Owner-only weight updates
"""

from datetime import datetime
import json
from typing import Any, Dict, Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.app.api.dependencies import get_permitted_cameras, require_role
from backend.app.core.supervisor.service_quality_index import (
    compute_rsqi,
    run_weight_sensitivity_check,
)
from backend.app.core.supervisor.waiter_analytics import (
    apply_manual_role_correction,
    compute_waiter_service_metrics,
)
from backend.app.db.connection import get_db
from backend.app.db.models import (
    CrmRecordEntry,
    IndexConfigurationVersion,
    OperationalIncidentRecord,
    ServiceMetricRecord,
    TemporalEventRecord,
    TrackSessionRecord,
)
from backend.app.services.audit_service import (
    get_active_index_config,
    get_retention_policy,
    record_audit,
)

router = APIRouter(prefix="/supervisor", tags=["Waiter Analytics & Service Quality Indices"])


class RoleCorrectionRequest(BaseModel):
    session_id: str = Field(..., min_length=1, max_length=64)
    camera_id: str = Field(default="cam_main", min_length=1, max_length=64)
    raw_track_id: int = Field(..., ge=0)
    new_role: str = Field(..., pattern="^(STAFF_CANDIDATE|CUSTOMER_CANDIDATE|UNKNOWN)$")
    assigned_section: Optional[str] = None
    note: Optional[str] = None


class UpdateWeightsRequest(BaseModel):
    wsqi_weights: Dict[str, float]
    rsqi_weights: Optional[Dict[str, float]] = None
    thresholds: Optional[Dict[str, float]] = None
    change_note: str = Field(default="Owner index weight calibration")


def _load_waiter_report_from_db(db: Session, session_id: Optional[str], permitted_cameras: Optional[list]):
    q = db.query(TemporalEventRecord)
    if permitted_cameras is not None:
        if len(permitted_cameras) == 0:
            return {"total_seatings": 0, "staff_metrics": [], "seating_records": [], "excluded_unknown_seatings": 0, "unattended_alerts": []}
        q = q.filter(TemporalEventRecord.camera_id.in_(permitted_cameras))
    if session_id:
        q = q.filter(TemporalEventRecord.session_id == session_id)
    ev_rows = q.order_by(TemporalEventRecord.start_ts.asc()).limit(1000).all()

    events = [
        {
            "event_id": r.event_id,
            "session_id": r.session_id,
            "event_type": r.event_type,
            "zone_label": r.zone_label,
            "table_id": r.table_id,
            "track_ids": json.loads(r.track_ids_json or "[]"),
            "start_ts": r.start_ts,
            "end_ts": r.end_ts or r.start_ts,
            "duration_sec": r.duration_sec,
            "confidence": r.confidence,
            "evidence": json.loads(r.evidence_json or "{}"),
        }
        for r in ev_rows
    ]
    return compute_waiter_service_metrics(events=events)


def _persist_service_metrics_snapshot(
    db: Session,
    session_id: str,
    report: Dict[str, Any],
    rsqi: Optional[Dict[str, Any]] = None,
    config_version: str = "v1.0.0",
) -> None:
    """Persist compact latest staff_metrics & RSQI into `service_metrics` table (FR-23)."""
    try:
        sid = session_id or "ALL_SESSIONS"
        db.query(ServiceMetricRecord).filter(
            ServiceMetricRecord.session_id == sid,
            ServiceMetricRecord.period_key == "latest_snapshot",
        ).delete(synchronize_session=False)

        for sm in report.get("staff_metrics", []):
            db.add(
                ServiceMetricRecord(
                    session_id=sid,
                    camera_id="cam_main",
                    period_key="latest_snapshot",
                    scope="staff_track",
                    track_label=sm["track_label"],
                    metric_name="mean_estimated_response_sec",
                    value=sm.get("mean_estimated_response_sec"),
                    coverage=float(sm.get("observation_coverage", 0.0)),
                    observation_count=int(sm.get("table_visits_count", 0)),
                    quality_flag=str(sm.get("quality_flag", "ok")),
                    config_version=config_version,
                )
            )
        if rsqi is not None:
            db.add(
                ServiceMetricRecord(
                    session_id=sid,
                    camera_id="cam_main",
                    period_key="latest_snapshot",
                    scope="restaurant",
                    track_label=None,
                    metric_name="rsqi_score",
                    value=rsqi.get("rsqi_score"),
                    coverage=float(rsqi.get("available_weight_share", 0.0)),
                    observation_count=int(rsqi.get("total_seatings", 0)),
                    quality_flag="estimated" if rsqi.get("rsqi_score") is not None else "insufficient_data",
                    config_version=config_version,
                )
            )
        db.commit()
    except Exception:
        db.rollback()


@router.get("/waiters", summary="Waiter Performance Indicators & Track Sessions")
def get_waiter_analytics(
    session_id: Optional[str] = Query(None),
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner", "manager")),
):
    perms = get_permitted_cameras(current_user, db)
    report = _load_waiter_report_from_db(db, session_id, perms)

    tq = db.query(TrackSessionRecord)
    if session_id:
        tq = tq.filter(TrackSessionRecord.session_id == session_id)
    if perms is not None and perms:
        tq = tq.filter(TrackSessionRecord.camera_id.in_(perms))
    tracks = tq.order_by(TrackSessionRecord.created_at.desc()).limit(100).all()

    return {
        **report,
        "track_sessions": [
            {
                "id": t.id,
                "session_id": t.session_id,
                "camera_id": t.camera_id,
                "raw_track_id": t.raw_track_id,
                "anonymous_label": t.anonymous_label,
                "role_label": t.role_label,
                "label_source": t.label_source,
                "manual_override_by": t.manual_override_by,
                "observation_coverage": t.observation_coverage,
                "quality_flag": t.quality_flag,
                "assigned_section": t.assigned_section,
            }
            for t in tracks
        ],
    }


@router.post("/waiters/correct-role", summary="Manually Correct Track Role (Audited)")
def correct_waiter_role(
    payload: RoleCorrectionRequest,
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner", "manager")),
):
    rec = apply_manual_role_correction(
        db=db,
        session_id=payload.session_id,
        camera_id=payload.camera_id,
        raw_track_id=payload.raw_track_id,
        new_role=payload.new_role,
        actor_username=current_user["username"],
        actor_role=current_user["role"],
        assigned_section=payload.assigned_section,
        note=payload.note,
    )
    return {
        "anonymous_label": rec.anonymous_label,
        "role_label": rec.role_label,
        "label_source": rec.label_source,
        "manual_override_by": rec.manual_override_by,
    }


@router.get("/indices", summary="Get WSQI & RSQI Service Quality Reports (App. B)")
def get_service_quality_indices(
    session_id: Optional[str] = Query(None),
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner", "manager")),
):
    perms = get_permitted_cameras(current_user, db)
    waiter_report = _load_waiter_report_from_db(db, session_id, perms)
    cfg = get_active_index_config(db)
    wsqi_w = json.loads(cfg.wsqi_weights_json)
    rsqi_w = json.loads(cfg.rsqi_weights_json)
    thresh = json.loads(cfg.thresholds_json)

    ver_inc_q = db.query(OperationalIncidentRecord).filter(OperationalIncidentRecord.status == "Verified")
    if session_id:
        ver_inc_q = ver_inc_q.filter(OperationalIncidentRecord.session_id == session_id)
    verified_count = ver_inc_q.count()

    pol = get_retention_policy(db)
    crm_avg = None
    crm_cnt = 0
    if pol.crm_enabled:
        crm_rows = db.query(CrmRecordEntry).filter(CrmRecordEntry.rating.isnot(None)).all()
        crm_cnt = len(crm_rows)
        if crm_rows:
            crm_avg = sum(float(r.rating) for r in crm_rows) / crm_cnt

    rsqi = compute_rsqi(
        waiter_report=waiter_report,
        verified_incidents_count=verified_count,
        wsqi_weights=wsqi_w,
        rsqi_weights=rsqi_w,
        thresholds=thresh,
        config_version=cfg.version,
        crm_avg_rating=crm_avg,
        crm_rating_count=crm_cnt,
        crm_enabled=bool(pol.crm_enabled),
    )
    sensitivity = run_weight_sensitivity_check(waiter_report, wsqi_w, thresh)
    _persist_service_metrics_snapshot(db, session_id or "ALL_SESSIONS", waiter_report, rsqi=rsqi, config_version=cfg.version)
    return {
        "config_version": cfg.version,
        "updated_by": cfg.updated_by,
        "change_note": cfg.change_note,
        "thresholds": thresh,
        "rsqi": rsqi,
        "wsqi_tracks": rsqi.pop("wsqi_distribution", []),
        "sensitivity_analysis": sensitivity,
    }


@router.put("/wsqi/weights", summary="Update & Version WSQI/RSQI Weights (Owner Only)")
def update_index_weights(
    payload: UpdateWeightsRequest,
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner")),
):
    w_sum = sum(max(0.0, float(v)) for v in payload.wsqi_weights.values())
    if abs(w_sum - 1.0) > 0.05:
        raise HTTPException(status_code=400, detail=f"WSQI weights must sum to ~1.0 (got {w_sum:.3f}).")

    prev = get_active_index_config(db)
    old_state = {
        "version": prev.version,
        "wsqi_weights": json.loads(prev.wsqi_weights_json),
        "rsqi_weights": json.loads(prev.rsqi_weights_json),
    }
    prev.is_active = False

    next_num = db.query(IndexConfigurationVersion).count() + 1
    new_version = f"v1.{next_num}.0"
    new_rsqi = payload.rsqi_weights or json.loads(prev.rsqi_weights_json)
    new_thresh = payload.thresholds or json.loads(prev.thresholds_json)

    new_cfg = IndexConfigurationVersion(
        version=new_version,
        wsqi_weights_json=json.dumps(payload.wsqi_weights),
        rsqi_weights_json=json.dumps(new_rsqi),
        thresholds_json=json.dumps(new_thresh),
        is_active=True,
        updated_by=current_user["username"],
        change_note=payload.change_note,
    )
    db.add(new_cfg)
    db.commit()
    db.refresh(new_cfg)

    record_audit(
        db,
        actor_username=current_user["username"],
        actor_role=current_user["role"],
        action="index_weights_updated",
        target_type="index_configuration",
        target_id=new_version,
        old_state=old_state,
        new_state={"version": new_version, "wsqi_weights": payload.wsqi_weights, "rsqi_weights": new_rsqi},
        note=payload.change_note,
    )
    return {
        "version": new_cfg.version,
        "wsqi_weights": payload.wsqi_weights,
        "rsqi_weights": new_rsqi,
        "thresholds": new_thresh,
    }
