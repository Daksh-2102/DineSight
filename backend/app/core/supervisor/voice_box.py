"""
DineSight AI - Module 6: IoT Table Voice Box NLU & Service Dispatch
===================================================================
Implements table-mounted IoT Voice Box command parsing, food/drink item extraction,
complaint escalation into OperationalIncidentRecord, and SQLite VoiceBoxRequestRecord
lifecycle tracking so each table can interact, place orders, and call service.
"""

from datetime import datetime, timezone
import json
import re
import uuid
from typing import Any, Dict, List, Optional
from sqlalchemy.orm import Session

from backend.app.db.models import (
    OperationalIncidentRecord,
    TemporalEventRecord,
    VoiceBoxRequestRecord,
)
from backend.app.services.audit_service import record_audit


MENU_ITEMS = (
    "burger", "burgers", "pizza", "pizzas", "pasta", "fries", "salad", "sandwich",
    "wings", "chicken", "steak", "soup", "coffee", "tea", "cola", "soda", "juice",
    "beer", "wine", "dessert", "cake", "bread", "rice", "noodles", "taco", "tacos",
)

QUANTITY_WORDS = {
    "a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4,
    "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10,
}


def parse_voice_command(raw_transcript: str) -> Dict[str, Any]:
    """
    Deterministic hospitality intent + menu-item parser for IoT table voice boxes.
    Returns intent, priority, extracted menu items, and match confidence.
    """
    text = (raw_transcript or "").strip()
    low = text.lower()
    if not low:
        return {
            "intent": "OTHER",
            "priority": "normal",
            "items": [],
            "confidence": 0.0,
            "summary": "Empty voice command",
        }

    # Check complaint / dissatisfaction first so negative experiences escalate immediately (Point 4 + 6)
    complaint_terms = (
        "complaint", "unhappy", "manager", "waiting too long", "waited forever",
        "cold food", "wrong order", "dirty", "delay", "late", "problem", "issue",
        "bad service", "rude", "terrible", "not fresh", "overcooked", "missing item",
    )
    if any(t in low for t in complaint_terms):
        return {
            "intent": "SERVICE_COMPLAINT",
            "priority": "urgent",
            "items": [],
            "confidence": 0.91,
            "summary": f"Urgent table voice complaint/escalation: {text}",
        }

    # Check bill / check request
    bill_terms = ("bill", "check please", "receipt", "pay", "card machine", "invoice", "check out")
    if any(t in low for t in bill_terms) or re.search(r"\bcheck\b", low):
        return {
            "intent": "REQUEST_BILL",
            "priority": "high",
            "items": [{"item": "bill_settlement", "qty": 1}],
            "confidence": 0.89,
            "summary": "Customer requested check / bill settlement via Table Voice Box.",
        }

    # Extract menu order quantities & items
    extracted_items: List[Dict[str, Any]] = []
    seen_items = set()
    for item in MENU_ITEMS:
        pat = rf"\b(?:(\d+|one|two|three|four|five|six|seven|eight|nine|ten|a|an)\s+)?{re.escape(item)}\b"
        m = re.search(pat, low)
        if m:
            norm = item[:-1] if item.endswith("s") and item not in ("fries", "wings") else item
            if norm in seen_items:
                continue
            seen_items.add(norm)
            q_tok = m.group(1)
            qty = int(q_tok) if (q_tok and q_tok.isdigit()) else QUANTITY_WORDS.get(q_tok or "", 1)
            extracted_items.append({"item": norm, "qty": max(1, min(20, qty))})

    order_verbs = ("order", "bring", "want", "like", "have", "get", "add", "extra")
    if extracted_items or any(v in low for v in order_verbs):
        if extracted_items:
            desc = ", ".join(f"{it['qty']}x {it['item']}" for it in extracted_items)
            return {
                "intent": "ORDER_ITEM",
                "priority": "high",
                "items": extracted_items,
                "confidence": 0.90,
                "summary": f"Voice order placed: {desc}.",
            }

    # Check water / tableware refill
    refill_terms = ("water", "refill", "napkin", "napkins", "cutlery", "fork", "spoon", "ice", "glass")
    if any(t in low for t in refill_terms):
        matched_refill = [t for t in refill_terms if t in low]
        return {
            "intent": "WATER_REFILL",
            "priority": "normal",
            "items": [{"item": r, "qty": 1} for r in matched_refill[:3]],
            "confidence": 0.87,
            "summary": f"Table refill request ({', '.join(matched_refill[:3])}).",
        }

    # Check waiter assistance
    waiter_terms = ("waiter", "server", "help", "assistance", "excuse me", "menu", "service", "clean")
    if any(t in low for t in waiter_terms):
        return {
            "intent": "CALL_WAITER",
            "priority": "high",
            "items": [],
            "confidence": 0.86,
            "summary": "Customer called waiter / requested table assistance via Voice Box.",
        }

    return {
        "intent": "OTHER",
        "priority": "normal",
        "items": [],
        "confidence": 0.65,
        "summary": f"General table voice inquiry: {text}",
    }


def dispatch_voice_box_command(
    db: Session,
    table_id: str,
    raw_transcript: str,
    session_id: str = "LEGACY_SESSION",
    camera_id: str = "cam_main",
    source_mode: str = "iot_voice_box",
    actor_username: str = "table_kiosk",
    actor_role: str = "manager",
) -> Dict[str, Any]:
    """
    Persist a table IoT voice-box command, record a linked TemporalEventRecord,
    and automatically escalate complaints into OperationalIncidentRecord.
    """
    now_dt = datetime.now(timezone.utc)
    norm_table = str(table_id).upper().strip()
    parsed = parse_voice_command(raw_transcript)
    req_id = f"vbox_{uuid.uuid4().hex[:12]}"
    dev_id = f"VBOX-{norm_table}"

    rec = VoiceBoxRequestRecord(
        request_id=req_id,
        device_id=dev_id,
        session_id=session_id,
        camera_id=camera_id,
        table_id=norm_table,
        raw_transcript=raw_transcript.strip(),
        intent=parsed["intent"],
        parsed_items_json=json.dumps(parsed["items"]),
        priority=parsed["priority"],
        status="pending",
        source_mode=source_mode,
        confidence=float(parsed["confidence"]),
        created_at=now_dt,
    )
    db.add(rec)

    # Link into structured TemporalEventRecord + FTS5 search index
    ev_id = f"evt_{uuid.uuid4().hex[:12]}"
    ev = TemporalEventRecord(
        event_id=ev_id,
        event_type="VOICE_BOX_COMMAND",
        camera_id=camera_id,
        session_id=session_id,
        zone_label=norm_table,
        table_id=norm_table,
        track_ids_json=json.dumps([dev_id]),
        start_ts=now_dt,
        end_ts=now_dt,
        duration_sec=0.0,
        method="iot_voice_nlu",
        model_version="voice_nlu_v1",
        confidence=float(parsed["confidence"]),
        severity="High" if parsed["intent"] == "SERVICE_COMPLAINT" else "Informational",
        system_caption=f"[{dev_id}] ({parsed['intent']}) {parsed['summary']}",
        evidence_json=json.dumps({
            "request_id": req_id,
            "device_id": dev_id,
            "raw_transcript": raw_transcript.strip(),
            "parsed_items": parsed["items"],
            "source_mode": source_mode,
        }),
        vlm_status="disabled",
    )
    db.add(ev)
    db.flush()

    try:
        from backend.app.core.supervisor.video_search import sync_event_fts
        sync_event_fts(
            db,
            ev_id,
            ev.system_caption,
            tags=f"VOICE_BOX_COMMAND {parsed['intent']} {norm_table} {raw_transcript[:120]}",
        )
    except Exception:
        pass

    incident_id: Optional[str] = None
    if parsed["intent"] == "SERVICE_COMPLAINT":
        incident_id = f"inc_{uuid.uuid4().hex[:12]}"
        inc = OperationalIncidentRecord(
            incident_id=incident_id,
            category="voice_box_complaint",
            severity="High",
            status="Candidate",
            workflow_state="open",
            neutral_title=f"IoT Voice Box urgent escalation at {norm_table}",
            neutral_summary=f"{dev_id} transcript: \"{raw_transcript.strip()[:220]}\"",
            camera_id=camera_id,
            session_id=session_id,
            zone_label=norm_table,
            trigger_rule="VOICE_BOX_SERVICE_COMPLAINT",
            model_version="voice_nlu_v1",
            confidence=float(parsed["confidence"]),
            recurrence_count=1,
            evidence_event_ids_json=json.dumps([ev_id]),
            escalated_to_owner=True,
            created_at=now_dt,
            updated_at=now_dt,
        )
        db.add(inc)

    db.commit()
    db.refresh(rec)

    record_audit(
        db,
        actor_username=actor_username,
        actor_role=actor_role,
        action="voice_box_command_received",
        target_type="voice_box",
        target_id=req_id,
        new_state={"table_id": norm_table, "intent": rec.intent, "priority": rec.priority},
        note=raw_transcript[:180],
    )

    return {
        "request_id": rec.request_id,
        "device_id": rec.device_id,
        "table_id": rec.table_id,
        "session_id": rec.session_id,
        "camera_id": rec.camera_id,
        "raw_transcript": rec.raw_transcript,
        "intent": rec.intent,
        "parsed_items": parsed["items"],
        "priority": rec.priority,
        "status": rec.status,
        "confidence": rec.confidence,
        "summary": parsed["summary"],
        "linked_event_id": ev_id,
        "escalated_incident_id": incident_id,
        "created_at": rec.created_at.isoformat(),
    }


def update_voice_request_status(
    db: Session,
    request_id: str,
    new_status: str,
    actor_username: str,
    actor_role: str,
) -> Dict[str, Any]:
    """Acknowledge or fulfill a pending table IoT voice request and record response latency."""
    norm = str(new_status).lower().strip()
    if norm not in ("acknowledged", "fulfilled"):
        raise ValueError("Status must be 'acknowledged' or 'fulfilled'.")

    rec = db.query(VoiceBoxRequestRecord).filter(VoiceBoxRequestRecord.request_id == request_id).first()
    if not rec:
        raise ValueError(f"Voice box request '{request_id}' not found.")

    now_dt = datetime.now(timezone.utc)
    created = rec.created_at if rec.created_at.tzinfo else rec.created_at.replace(tzinfo=timezone.utc)
    elapsed_sec = round(max(0.0, (now_dt - created).total_seconds()), 2)

    old_status = rec.status
    rec.status = norm
    rec.handled_by = actor_username
    if norm == "acknowledged":
        rec.acknowledged_at = now_dt
        if rec.response_time_sec is None:
            rec.response_time_sec = elapsed_sec
    elif norm == "fulfilled":
        if rec.acknowledged_at is None:
            rec.acknowledged_at = now_dt
        rec.fulfilled_at = now_dt
        rec.response_time_sec = elapsed_sec

    db.commit()
    db.refresh(rec)

    record_audit(
        db,
        actor_username=actor_username,
        actor_role=actor_role,
        action=f"voice_box_{norm}",
        target_type="voice_box",
        target_id=request_id,
        old_state={"status": old_status},
        new_state={"status": norm, "response_time_sec": rec.response_time_sec},
    )

    return {
        "request_id": rec.request_id,
        "device_id": rec.device_id,
        "table_id": rec.table_id,
        "status": rec.status,
        "handled_by": rec.handled_by,
        "response_time_sec": rec.response_time_sec,
        "acknowledged_at": rec.acknowledged_at.isoformat() if rec.acknowledged_at else None,
        "fulfilled_at": rec.fulfilled_at.isoformat() if rec.fulfilled_at else None,
    }
