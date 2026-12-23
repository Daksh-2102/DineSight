"""
DineSight AI - Supervisor Module 5, 6, SEC & STO API Routes
===========================================================
CRM Insights (FR-49 to FR-52), Audited Report Exports (FR-55),
Model Registry (NFR-12/14), Retention Policies & Purge (FR-60, NFR-11),
and Append-Only Audit Logs (NFR-09) enforcing Section 3.3 permission matrix.
"""

import csv
import io
import json
from typing import Any, Dict, List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from fastapi.responses import JSONResponse, StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.app.api.dependencies import get_permitted_cameras, require_role
from backend.app.core.supervisor.crm_adapter import (
    correlate_crm_with_service,
    delete_crm_subject,
    import_crm_payload,
    parse_crm_csv,
)
from backend.app.core.supervisor.retention_service import run_retention_purge
from backend.app.db.connection import get_db
from backend.app.db.models import (
    AuditLogEntry,
    ModelRegistryEntry,
    OperationalIncidentRecord,
    TemporalEventRecord,
)
from backend.app.services.audit_service import (
    get_active_index_config,
    get_retention_policy,
    record_audit,
)

router = APIRouter(prefix="/supervisor", tags=["CRM, Governance, Audit & Retention"])


class CrmJsonImportRequest(BaseModel):
    source_name: str = Field(default="manual_json_import", max_length=64)
    records: List[Dict[str, Any]] = Field(default_factory=list)


class CrmCsvImportRequest(BaseModel):
    source_name: str = Field(default="csv_import", max_length=64)
    csv_text: str = Field(..., min_length=1)


class RetentionUpdateRequest(BaseModel):
    routine_clip_days: Optional[int] = Field(default=None, ge=1, le=365)
    verified_incident_days: Optional[int] = Field(default=None, ge=1, le=1825)
    event_audit_months: Optional[int] = Field(default=None, ge=1, le=60)
    min_free_disk_mb: Optional[int] = Field(default=None, ge=64, le=102400)
    crm_enabled: Optional[bool] = None
    vlm_enabled: Optional[bool] = None
    vlm_hourly_cap: Optional[int] = Field(default=None, ge=1, le=500)
    smtp_enabled: Optional[bool] = None
    smtp_recipient: Optional[str] = None


class ModelStatusUpdateRequest(BaseModel):
    status: str = Field(..., pattern="^(active|baseline|exploratory|disabled)$")
    notes: Optional[str] = None


# ---------------------------------------------------------------------------
# CRM Integration (Section 3.3: Owner full; Manager aggregated; Admin 403)
# ---------------------------------------------------------------------------


@router.get("/crm/insights", summary="CRM Feedback & Temporal Service Correlation")
def get_crm_insights(
    window_minutes: int = Query(30, ge=5, le=240),
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner", "manager")),
):
    is_owner = current_user["role"].lower() == "owner"
    return correlate_crm_with_service(
        db=db,
        window_minutes=window_minutes,
        include_individual_records=is_owner,
    )


@router.post("/crm/import-json", summary="Import Vendor-Neutral CRM JSON Rows (Owner Only)")
def crm_import_json(
    payload: CrmJsonImportRequest,
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner")),
):
    return import_crm_payload(
        db=db,
        records=payload.records,
        source_name=payload.source_name,
        actor_username=current_user["username"],
        actor_role=current_user["role"],
    )


@router.post("/crm/import-csv", summary="Import Vendor-Neutral CRM CSV Text (Owner Only)")
def crm_import_csv(
    payload: CrmCsvImportRequest,
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner")),
):
    rows = parse_crm_csv(payload.csv_text)
    return import_crm_payload(
        db=db,
        records=rows,
        source_name=payload.source_name,
        actor_username=current_user["username"],
        actor_role=current_user["role"],
    )


@router.post("/crm/load-sample", summary="Enable CRM & Load Timestamp-Matched Anonymized Sample Feedback (Owner Only)")
def crm_load_sample_data(
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner")),
):
    from datetime import datetime, timedelta, timezone

    pol = get_retention_policy(db)
    pol.crm_enabled = True
    pol.updated_by = current_user["username"]
    db.commit()

    # Anchor sample feedback timestamps to actual stored events so ±30m correlation shows real matches
    recent_evs = (
        db.query(TemporalEventRecord)
        .filter(TemporalEventRecord.table_id.isnot(None))
        .order_by(TemporalEventRecord.start_ts.desc())
        .limit(6)
        .all()
    )
    now_utc = datetime.now(timezone.utc)
    base_times = [
        (ev.table_id, ev.start_ts if ev.start_ts.tzinfo else ev.start_ts.replace(tzinfo=timezone.utc))
        for ev in recent_evs
    ]
    while len(base_times) < 6:
        idx = len(base_times) + 1
        base_times.append((f"T{idx}", now_utc - timedelta(minutes=idx * 8)))

    templates = [
        ("guest_demo_01", "complaint", 2, "Waited longer than expected before first water service."),
        ("guest_demo_02", "feedback", 5, "Prompt greeting and attentive waiter check-ins throughout dinner."),
        ("guest_demo_03", "feedback", 4, "Good food and pleasant ambience; slightly busy around counter."),
        ("guest_demo_04", "complaint", 2, "Order took a while during rush hour; staff apologized politely."),
        ("guest_demo_05", "feedback", 5, "Table Voice Box made ordering drinks quick and effortless."),
        ("guest_demo_06", "feedback", 3, "Decent experience overall, check took a few extra minutes."),
    ]
    records = []
    for (table_id, ts), (gid, rtype, rating, summary) in zip(base_times, templates):
        records.append({
            "customer_id": gid,
            "record_type": rtype,
            "table_id": table_id,
            "rating": rating,
            "summary": summary,
            "timestamp": (ts + timedelta(minutes=4)).isoformat(),
        })

    return import_crm_payload(
        db=db,
        records=records,
        source_name="demo_sample_anonymized",
        actor_username=current_user["username"],
        actor_role=current_user["role"],
    )


@router.delete("/crm/subject/{pseudonym_key}", summary="Delete Pseudonymized CRM Subject (Owner Only, FR-51)")
def crm_delete_subject(
    pseudonym_key: str,
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner")),
):
    deleted = delete_crm_subject(db, pseudonym_key, current_user["username"], current_user["role"])
    return {"pseudonym_key": pseudonym_key, "deleted_rows": deleted}


# ---------------------------------------------------------------------------
# Technical Admin, Models, Retention & Audit Logs (Owner + Administrator)
# ---------------------------------------------------------------------------


@router.get("/admin/audit-logs", summary="View Append-Only Audit Trail")
def list_audit_logs(
    limit: int = Query(100, ge=1, le=500),
    action: Optional[str] = Query(None),
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner", "administrator", "manager")),
):
    q = db.query(AuditLogEntry)
    # Section 3.3: Manager views only own actions; Owner and Administrator view system audit trail
    if current_user["role"].lower() == "manager":
        q = q.filter(AuditLogEntry.actor_username == current_user["username"])
    if action:
        q = q.filter(AuditLogEntry.action == action)

    rows = q.order_by(AuditLogEntry.created_at.desc()).limit(limit).all()
    return {
        "count": len(rows),
        "logs": [
            {
                "id": r.id,
                "actor_username": r.actor_username,
                "actor_role": r.actor_role,
                "action": r.action,
                "target_type": r.target_type,
                "target_id": r.target_id,
                "old_state": json.loads(r.old_state_json) if r.old_state_json else None,
                "new_state": json.loads(r.new_state_json) if r.new_state_json else None,
                "note": r.note,
                "created_at": r.created_at.isoformat(),
            }
            for r in rows
        ],
    }


@router.get("/admin/models", summary="List Registered Models & Licenses (NFR-12, NFR-14)")
def list_model_registry(
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner", "administrator", "manager")),
):
    rows = db.query(ModelRegistryEntry).order_by(ModelRegistryEntry.model_name.asc()).all()
    return {
        "models": [
            {
                "model_name": m.model_name,
                "version": m.version,
                "capability": m.capability,
                "license_name": m.license_name,
                "status": m.status,
                "device": m.device,
                "notes": m.notes,
                "updated_at": m.updated_at.isoformat(),
            }
            for m in rows
        ]
    }


@router.put("/admin/models/{model_name}", summary="Update Model Status (Administrator / Owner)")
def update_model_status(
    model_name: str,
    payload: ModelStatusUpdateRequest,
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner", "administrator")),
):
    m = db.query(ModelRegistryEntry).filter(ModelRegistryEntry.model_name == model_name).first()
    if not m:
        raise HTTPException(status_code=404, detail=f"Model '{model_name}' not in registry.")
    old = {"status": m.status, "notes": m.notes}
    m.status = payload.status
    if payload.notes is not None:
        m.notes = payload.notes
    db.commit()
    db.refresh(m)
    record_audit(
        db,
        actor_username=current_user["username"],
        actor_role=current_user["role"],
        action="model_registry_updated",
        target_type="model_registry",
        target_id=model_name,
        old_state=old,
        new_state={"status": m.status, "notes": m.notes},
    )
    return {"model_name": m.model_name, "status": m.status, "notes": m.notes}


@router.get("/admin/retention", summary="Get Retention Policy & Feature Switches")
def get_retention_settings(
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner", "administrator", "manager")),
):
    pol = get_retention_policy(db)
    return {
        "routine_clip_days": pol.routine_clip_days,
        "verified_incident_days": pol.verified_incident_days,
        "event_audit_months": pol.event_audit_months,
        "min_free_disk_mb": pol.min_free_disk_mb,
        "crm_enabled": pol.crm_enabled,
        "vlm_enabled": pol.vlm_enabled,
        "vlm_hourly_cap": pol.vlm_hourly_cap,
        "smtp_enabled": pol.smtp_enabled,
        "smtp_recipient": pol.smtp_recipient,
        "updated_by": pol.updated_by,
        "updated_at": pol.updated_at.isoformat(),
    }


@router.put("/admin/retention", summary="Update Retention & Technical Settings")
def update_retention_settings(
    payload: RetentionUpdateRequest,
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner", "administrator")),
):
    # Section 3.3: CRM toggle strictly Owner-only
    if payload.crm_enabled is not None and current_user["role"].lower() != "owner":
        raise HTTPException(status_code=403, detail="Only the Restaurant Owner can change CRM settings.")

    pol = get_retention_policy(db)
    old = {
        "routine_clip_days": pol.routine_clip_days,
        "verified_incident_days": pol.verified_incident_days,
        "crm_enabled": pol.crm_enabled,
        "vlm_enabled": pol.vlm_enabled,
        "smtp_enabled": pol.smtp_enabled,
    }
    for field in (
        "routine_clip_days",
        "verified_incident_days",
        "event_audit_months",
        "min_free_disk_mb",
        "crm_enabled",
        "vlm_enabled",
        "vlm_hourly_cap",
        "smtp_enabled",
        "smtp_recipient",
    ):
        val = getattr(payload, field)
        if val is not None:
            setattr(pol, field, val)
    pol.updated_by = current_user["username"]
    db.commit()
    db.refresh(pol)

    record_audit(
        db,
        actor_username=current_user["username"],
        actor_role=current_user["role"],
        action="retention_policy_updated",
        target_type="retention_policy",
        target_id="1",
        old_state=old,
        new_state={
            "routine_clip_days": pol.routine_clip_days,
            "verified_incident_days": pol.verified_incident_days,
            "crm_enabled": pol.crm_enabled,
            "vlm_enabled": pol.vlm_enabled,
            "smtp_enabled": pol.smtp_enabled,
        },
    )
    return {"status": "updated", "updated_by": pol.updated_by}


@router.post("/admin/retention/purge", summary="Execute Retention Purge Now (Audited)")
def trigger_retention_purge(
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner", "administrator")),
):
    return run_retention_purge(db, actor_username=current_user["username"], actor_role=current_user["role"])


# ---------------------------------------------------------------------------
# Audited Unified Supervisor Report Export (FR-55, UC-10, Administrator 403)
# ---------------------------------------------------------------------------


@router.get("/reports/export", summary="Audited Supervisor Report Export (CSV or JSON)")
def export_supervisor_report(
    format: str = Query("json", pattern="^(json|csv)$"),
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner", "manager")),
):
    perms = get_permitted_cameras(current_user, db)
    if perms is not None and len(perms) == 0:
        raise HTTPException(status_code=403, detail="No camera permission for report export.")

    cfg = get_active_index_config(db)
    ev_q = db.query(TemporalEventRecord)
    inc_q = db.query(OperationalIncidentRecord)
    if perms is not None:
        ev_q = ev_q.filter(TemporalEventRecord.camera_id.in_(perms))
        inc_q = inc_q.filter(OperationalIncidentRecord.camera_id.in_(perms))

    events = ev_q.order_by(TemporalEventRecord.start_ts.desc()).limit(250).all()
    incidents = inc_q.order_by(OperationalIncidentRecord.created_at.desc()).limit(250).all()

    record_audit(
        db,
        actor_username=current_user["username"],
        actor_role=current_user["role"],
        action="report_exported",
        target_type="supervisor_report",
        target_id=format,
        new_state={"event_rows": len(events), "incident_rows": len(incidents), "config_version": cfg.version},
    )

    if format == "csv":
        buf = io.StringIO()
        writer = csv.writer(buf)
        writer.writerow(["record_kind", "id", "category_or_type", "camera_id", "zone_label", "severity", "status", "timestamp", "summary"])
        for e in events:
            writer.writerow(["event", e.event_id, e.event_type, e.camera_id, e.zone_label or "", e.severity, e.method, e.start_ts.isoformat(), e.system_caption])
        for inc in incidents:
            writer.writerow(["incident", inc.incident_id, inc.category, inc.camera_id, inc.zone_label or "", inc.severity, inc.status, inc.created_at.isoformat(), inc.neutral_summary])
        buf.seek(0)
        return StreamingResponse(
            iter([buf.getvalue()]),
            media_type="text/csv",
            headers={"Content-Disposition": "attachment; filename=dinesight_supervisor_report.csv"},
        )

    return JSONResponse({
        "methodology": "Deterministic rule-based temporal events + neutral candidate incidents (SRS FR-55).",
        "configuration_version": cfg.version,
        "coverage": {"events_included": len(events), "incidents_included": len(incidents)},
        "events": [
            {
                "event_id": e.event_id,
                "event_type": e.event_type,
                "camera_id": e.camera_id,
                "zone_label": e.zone_label,
                "confidence": e.confidence,
                "method": e.method,
                "start_ts": e.start_ts.isoformat(),
                "system_caption": e.system_caption,
            }
            for e in events
        ],
        "incidents": [
            {
                "incident_id": inc.incident_id,
                "category": inc.category,
                "severity": inc.severity,
                "status": inc.status,
                "workflow_state": inc.workflow_state,
                "neutral_title": inc.neutral_title,
                "created_at": inc.created_at.isoformat(),
            }
            for inc in incidents
        ],
    })
