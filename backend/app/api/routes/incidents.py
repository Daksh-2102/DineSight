"""
DineSight AI - Supervisor Module 4 API Routes (Incidents, Lifecycle & Audit)
===========================================================================
Covers FR-39 to FR-48, AC-10, AC-12:
- List open & past incidents with neutral wording, severity & false-alarm metrics
- Manager / Owner workflow: acknowledge, dismiss, escalate (Owner), verify + audit trail
"""

from datetime import datetime, timezone
import json
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.app.api.dependencies import get_permitted_cameras, require_role
from backend.app.core.supervisor.incident_engine import (
    apply_incident_action,
    evaluate_events_into_incidents,
)
from backend.app.db.connection import get_db
from backend.app.db.models import AuditLogEntry, OperationalIncidentRecord, TemporalEventRecord

router = APIRouter(prefix="/supervisor", tags=["Incidents & Notifications"])


class IncidentActionRequest(BaseModel):
    action: str = Field(..., pattern="^(acknowledge|dismiss|escalate|verify)$")
    outcome_status: Optional[str] = Field(default=None, pattern="^(Candidate|Uncertain|Verified|False Positive)$")
    note: Optional[str] = Field(default=None, max_length=500)


@router.get("/incidents", summary="List Operational Incidents & Live Notification Summary")
def list_incidents(
    status: Optional[str] = Query(None),
    severity: Optional[str] = Query(None),
    workflow_state: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner", "manager")),
):
    perms = get_permitted_cameras(current_user, db)
    q = db.query(OperationalIncidentRecord)
    if perms is not None:
        if len(perms) == 0:
            return {"count": 0, "open_high_count": 0, "incidents": []}
        q = q.filter(OperationalIncidentRecord.camera_id.in_(perms))
    if status:
        q = q.filter(OperationalIncidentRecord.status == status)
    if severity:
        q = q.filter(OperationalIncidentRecord.severity == severity)
    if workflow_state:
        q = q.filter(OperationalIncidentRecord.workflow_state == workflow_state)

    rows = q.order_by(OperationalIncidentRecord.created_at.desc()).limit(limit).all()
    open_high = sum(
        1
        for r in rows
        if r.workflow_state in ("open", "escalated") and r.severity in ("Medium", "High", "Critical")
    )
    return {
        "count": len(rows),
        "open_high_count": open_high,
        "incidents": [
            {
                "incident_id": r.incident_id,
                "category": r.category,
                "severity": r.severity,
                "status": r.status,
                "workflow_state": r.workflow_state,
                "neutral_title": r.neutral_title,
                "neutral_summary": r.neutral_summary,
                "camera_id": r.camera_id,
                "session_id": r.session_id,
                "zone_label": r.zone_label,
                "trigger_rule": r.trigger_rule,
                "model_version": r.model_version,
                "confidence": r.confidence,
                "recurrence_count": r.recurrence_count,
                "clip_id": r.clip_id,
                "evidence_event_ids": json.loads(r.evidence_event_ids_json or "[]"),
                "outcome_note": r.outcome_note,
                "escalated_to_owner": r.escalated_to_owner,
                "created_at": r.created_at.isoformat(),
                "updated_at": r.updated_at.isoformat(),
            }
            for r in rows
        ],
    }


@router.get("/incidents/stats", summary="Incident Precision / False-Positive Summary")
def incident_statistics(
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner", "manager")),
):
    rows = db.query(OperationalIncidentRecord).all()
    total = len(rows)
    verified = sum(1 for r in rows if r.status == "Verified")
    false_pos = sum(1 for r in rows if r.status == "False Positive")
    uncertain = sum(1 for r in rows if r.status == "Uncertain")
    candidate = sum(1 for r in rows if r.status == "Candidate")
    reviewed = verified + false_pos
    fp_rate = round(false_pos / reviewed, 3) if reviewed > 0 else None

    audit_rows = (
        db.query(AuditLogEntry)
        .filter(AuditLogEntry.target_type == "incident")
        .order_by(AuditLogEntry.created_at.desc())
        .limit(40)
        .all()
    )
    return {
        "total_incidents": total,
        "candidate": candidate,
        "uncertain": uncertain,
        "verified_human": verified,
        "false_positive": false_pos,
        "false_positive_rate_reviewed": fp_rate,
        "recent_audit_trail": [
            {
                "id": a.id,
                "actor_username": a.actor_username,
                "actor_role": a.actor_role,
                "action": a.action,
                "target_id": a.target_id,
                "note": a.note,
                "created_at": a.created_at.isoformat(),
            }
            for a in audit_rows
        ],
    }


@router.post("/incidents/{incident_id}/action", summary="Acknowledge, Dismiss, Escalate or Verify Incident")
def handle_incident_action(
    incident_id: str,
    payload: IncidentActionRequest,
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner", "manager")),
):
    try:
        inc = apply_incident_action(
            db=db,
            incident_id=incident_id,
            action=payload.action,
            actor_username=current_user["username"],
            actor_role=current_user["role"],
            outcome_status=payload.outcome_status,
            note=payload.note,
        )
    except ValueError as exc:
        raise HTTPException(status_code=404 if "not found" in str(exc).lower() else 400, detail=str(exc))

    return {
        "incident_id": inc.incident_id,
        "status": inc.status,
        "workflow_state": inc.workflow_state,
        "escalated_to_owner": inc.escalated_to_owner,
        "outcome_note": inc.outcome_note,
        "updated_at": inc.updated_at.isoformat(),
    }


@router.post("/incidents/evaluate-latest", summary="Run Rule Evaluation on Latest Unprocessed Temporal Events")
def evaluate_latest_incidents(
    camera_id: str = Query("cam_main"),
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner", "manager")),
):
    evs = (
        db.query(TemporalEventRecord)
        .filter(TemporalEventRecord.camera_id == camera_id)
        .order_by(TemporalEventRecord.start_ts.desc())
        .limit(100)
        .all()
    )
    created = evaluate_events_into_incidents(db, evs, camera_id=camera_id)
    return {"evaluated_events": len(evs), "incidents_created": len(created)}
