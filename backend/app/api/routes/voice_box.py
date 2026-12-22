"""
DineSight AI - Module 6 API Routes (IoT Table Voice Box)
=========================================================
Provides table-mounted IoT Voice Box discovery (synced with active camera ROI tables),
natural-language / speech command intake, service dispatch queue, and fulfillment timing.
"""

import json
from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.app.api.dependencies import get_live_service, require_role
from backend.app.api.session_context import resolve_session_context
from backend.app.core.roi_manager import ROIManager
from backend.app.core.supervisor.voice_box import (
    dispatch_voice_box_command,
    update_voice_request_status,
)
from backend.app.db.connection import get_db
from backend.app.db.models import VoiceBoxRequestRecord
from backend.app.services.live_state_service import LiveStateService

router = APIRouter(prefix="/voice-box", tags=["IoT Table Voice Box"])


class VoiceCommandRequest(BaseModel):
    table_id: str = Field(..., min_length=1, max_length=32)
    transcript: str = Field(..., min_length=1, max_length=500)
    session_id: Optional[str] = None
    camera_id: str = Field(default="cam_main", max_length=64)
    source_mode: str = Field(default="iot_voice_box", max_length=24)


class VoiceStatusUpdateRequest(BaseModel):
    status: str = Field(..., pattern="^(acknowledged|fulfilled)$")


@router.get("/devices", summary="List IoT Voice Box Units Mapped to Calibrated Floor Tables")
def list_voice_box_devices(
    session_id: Optional[str] = Query(None),
    db: Session = Depends(get_db),
    live_service: LiveStateService = Depends(get_live_service),
    current_user: dict = Depends(require_role("owner", "manager")),
):
    ctx = resolve_session_context(session_id, live_service, db)
    resolved_sid = ctx.get("session_id") or "CCTV_1796713816471"
    roi_path = ctx.get("roi_config_path") or "config/rois_1796713816471.json"
    table_ids = ["T1", "T2", "T3", "T4"]
    table_names = {}
    try:
        roi = ROIManager(config_path=roi_path)
        if roi.tables:
            table_ids = list(roi.tables.keys())
            table_names = {tid: tbl.name for tid, tbl in roi.tables.items()}
    except Exception:
        pass

    pending_rows = (
        db.query(VoiceBoxRequestRecord)
        .filter(VoiceBoxRequestRecord.status != "fulfilled")
        .all()
    )
    pending_by_table = {}
    for r in pending_rows:
        pending_by_table[r.table_id] = pending_by_table.get(r.table_id, 0) + 1

    return {
        "session_id": resolved_sid,
        "roi_config_path": roi_path,
        "devices": [
            {
                "device_id": f"VBOX-{tid}",
                "table_id": tid,
                "table_name": table_names.get(tid, tid),
                "online": True,
                "pending_requests": pending_by_table.get(tid, 0),
            }
            for tid in table_ids
        ],
    }


@router.post("/command", summary="Submit IoT Table Voice Box Command / Order / Service Call")
def submit_voice_command(
    payload: VoiceCommandRequest,
    db: Session = Depends(get_db),
    live_service: LiveStateService = Depends(get_live_service),
    current_user: dict = Depends(require_role("owner", "manager")),
):
    ctx = resolve_session_context(payload.session_id, live_service, db)
    resolved_sid = ctx.get("session_id") or "CCTV_1796713816471"
    return dispatch_voice_box_command(
        db=db,
        table_id=payload.table_id,
        raw_transcript=payload.transcript,
        session_id=resolved_sid,
        camera_id=payload.camera_id,
        source_mode=payload.source_mode,
        actor_username=current_user["username"],
        actor_role=current_user["role"],
    )


@router.get("/requests", summary="List IoT Voice Box Orders, Service Calls & SLA Latency")
def list_voice_requests(
    status: Optional[str] = Query(None),
    table_id: Optional[str] = Query(None),
    limit: int = Query(50, ge=1, le=200),
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner", "manager")),
):
    q = db.query(VoiceBoxRequestRecord)
    if status:
        q = q.filter(VoiceBoxRequestRecord.status == status)
    if table_id:
        q = q.filter(VoiceBoxRequestRecord.table_id == table_id.upper())
    rows = q.order_by(VoiceBoxRequestRecord.created_at.desc()).limit(limit).all()

    all_rows = db.query(VoiceBoxRequestRecord).all()
    resp_vals = [float(r.response_time_sec) for r in all_rows if r.response_time_sec is not None]
    return {
        "count": len(rows),
        "summary": {
            "total_requests": len(all_rows),
            "pending_count": sum(1 for r in all_rows if r.status == "pending"),
            "acknowledged_count": sum(1 for r in all_rows if r.status == "acknowledged"),
            "fulfilled_count": sum(1 for r in all_rows if r.status == "fulfilled"),
            "urgent_complaints": sum(1 for r in all_rows if r.intent == "SERVICE_COMPLAINT"),
            "mean_response_sec": round(sum(resp_vals) / len(resp_vals), 2) if resp_vals else None,
        },
        "requests": [
            {
                "request_id": r.request_id,
                "device_id": r.device_id,
                "session_id": r.session_id,
                "camera_id": r.camera_id,
                "table_id": r.table_id,
                "raw_transcript": r.raw_transcript,
                "intent": r.intent,
                "parsed_items": json.loads(r.parsed_items_json or "[]"),
                "priority": r.priority,
                "status": r.status,
                "source_mode": r.source_mode,
                "confidence": r.confidence,
                "response_time_sec": r.response_time_sec,
                "handled_by": r.handled_by,
                "created_at": r.created_at.isoformat(),
                "acknowledged_at": r.acknowledged_at.isoformat() if r.acknowledged_at else None,
                "fulfilled_at": r.fulfilled_at.isoformat() if r.fulfilled_at else None,
            }
            for r in rows
        ],
    }


@router.post("/requests/{request_id}/status", summary="Acknowledge or Fulfill IoT Voice Box Request")
def act_on_voice_request(
    request_id: str,
    payload: VoiceStatusUpdateRequest,
    db: Session = Depends(get_db),
    current_user: dict = Depends(require_role("owner", "manager")),
):
    try:
        return update_voice_request_status(
            db=db,
            request_id=request_id,
            new_status=payload.status,
            actor_username=current_user["username"],
            actor_role=current_user["role"],
        )
    except ValueError as exc:
        raise HTTPException(status_code=404 if "not found" in str(exc).lower() else 400, detail=str(exc))
