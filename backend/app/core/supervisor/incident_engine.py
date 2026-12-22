"""
DineSight AI - Module 4: Incident Detection Rules, Lifecycle & Notification Engine
==================================================================================
Evaluates structured temporal events & telemetry into neutrally worded Candidate or
Uncertain incidents with deduplication, severity rules, human-only verification,
append-only audit trail, and optional disabled-by-default SMTP notification (FR-39 to FR-47).
"""

from datetime import datetime, timedelta, timezone
import json
import smtplib
from email.message import EmailMessage
import os
import uuid
from typing import Any, Dict, List, Optional
from sqlalchemy.orm import Session

from backend.app.db.models import OperationalIncidentRecord, TemporalEventRecord
from backend.app.services.audit_service import get_retention_policy, record_audit


SEVERITY_ORDER = ["Informational", "Low", "Medium", "High", "Critical"]


DEFAULT_INCIDENT_RULES: Dict[str, Dict[str, Any]] = {
    "CUSTOMER_WAITING_ASSISTANCE": {
        "category": "suspected_service_delay",
        "base_severity": "Medium",
        "min_confidence": 0.65,
        "dedup_window_sec": 120.0,
        "neutral_template": "Candidate event: table {zone} observed occupied without detected staff approach ({dur:.0f}s).",
    },
    "REPEATED_UNATTENDED_TABLE": {
        "category": "repeated_unattended_table",
        "base_severity": "High",
        "min_confidence": 0.70,
        "dedup_window_sec": 300.0,
        "neutral_template": "Candidate event: repeated unattended interval recorded near {zone}.",
    },
    "LONG_QUEUE": {
        "category": "long_queue",
        "base_severity": "Medium",
        "min_confidence": 0.75,
        "dedup_window_sec": 180.0,
        "neutral_template": "Candidate event: elevated queue occupancy ({count} patrons) in visible queue zone.",
    },
    "UNUSUAL_INTERACTION": {
        "category": "possible_unusual_interaction",
        "base_severity": "Medium",
        "min_confidence": 0.65,
        "dedup_window_sec": 90.0,
        "neutral_template": "Candidate event: possible unusual interaction near {zone} (requires human clip verification).",
    },
}


def evaluate_events_into_incidents(
    db: Session,
    events: List[TemporalEventRecord],
    queue_length: Optional[int] = None,
    queue_supported: bool = False,
    queue_threshold: int = 4,
    camera_id: str = "cam_main",
    session_id: str = "LEGACY_SESSION",
) -> List[OperationalIncidentRecord]:
    """
    Apply persistence, deduplication, severity & Uncertain rules to create neutral-worded
    incident candidates (FR-39 to FR-45). System NEVER sets status='Verified'.
    """
    now_dt = datetime.now(timezone.utc)
    created: List[OperationalIncidentRecord] = []

    def _recent_duplicate(cat: str, zone: Optional[str], window_sec: float) -> Optional[OperationalIncidentRecord]:
        cutoff = now_dt - timedelta(seconds=window_sec)
        q = db.query(OperationalIncidentRecord).filter(
            OperationalIncidentRecord.category == cat,
            OperationalIncidentRecord.camera_id == camera_id,
            OperationalIncidentRecord.session_id == session_id,
            OperationalIncidentRecord.created_at >= cutoff,
        )
        if zone:
            q = q.filter(OperationalIncidentRecord.zone_label == zone)
        return q.order_by(OperationalIncidentRecord.created_at.desc()).first()

    # Check repeated unattended table count within last 15 minutes
    wait_counts_by_zone: Dict[str, int] = {}
    for ev in events:
        if ev.event_type == "CUSTOMER_WAITING_ASSISTANCE" and (ev.zone_label or ev.table_id):
            z = str(ev.zone_label or ev.table_id)
            wait_counts_by_zone[z] = wait_counts_by_zone.get(z, 0) + 1

    for ev in events:
        rule = DEFAULT_INCIDENT_RULES.get(ev.event_type)
        if not rule:
            continue
        zone = ev.zone_label or ev.table_id or "dining_floor"
        cat = rule["category"]
        conf = float(ev.confidence or 0.0)

        # Low-confidence -> Uncertain, never High or Critical (FR-45)
        if conf < rule["min_confidence"]:
            status_val = "Uncertain"
            sev = "Low"
        else:
            status_val = "Candidate"
            sev = rule["base_severity"]

        existing = _recent_duplicate(cat, zone, rule["dedup_window_sec"])
        if existing is not None:
            existing.recurrence_count += 1
            existing.updated_at = now_dt
            ev_ids = json.loads(existing.evidence_event_ids_json or "[]")
            if ev.event_id not in ev_ids:
                ev_ids.append(ev.event_id)
            existing.evidence_event_ids_json = json.dumps(ev_ids)
            if existing.status == "Candidate" and existing.recurrence_count >= 2 and sev == "Medium":
                existing.severity = "High"
            db.commit()
            db.refresh(existing)
            continue

        title = f"Candidate event: {cat.replace('_', ' ')} near {zone}"
        summary = rule["neutral_template"].format(zone=zone, dur=ev.duration_sec or 0.0, count=0)
        inc = OperationalIncidentRecord(
            incident_id=f"inc_{uuid.uuid4().hex[:12]}",
            category=cat,
            severity=sev,
            status=status_val,
            workflow_state="open",
            neutral_title=title,
            neutral_summary=summary,
            camera_id=ev.camera_id,
            session_id=ev.session_id,
            zone_label=zone,
            trigger_rule=ev.event_type,
            model_version=ev.model_version,
            confidence=round(conf, 3),
            recurrence_count=1,
            clip_id=ev.clip_id,
            evidence_event_ids_json=json.dumps([ev.event_id]),
            created_at=now_dt,
            updated_at=now_dt,
        )
        db.add(inc)
        created.append(inc)

    # Repeated unattended table rule (FR-39)
    for z, cnt in wait_counts_by_zone.items():
        if cnt >= 2 and not _recent_duplicate("repeated_unattended_table", z, 300.0):
            rule = DEFAULT_INCIDENT_RULES["REPEATED_UNATTENDED_TABLE"]
            inc = OperationalIncidentRecord(
                incident_id=f"inc_{uuid.uuid4().hex[:12]}",
                category="repeated_unattended_table",
                severity=rule["base_severity"],
                status="Candidate",
                workflow_state="open",
                neutral_title=f"Candidate event: repeated unattended table intervals near {z}",
                neutral_summary=rule["neutral_template"].format(zone=z, dur=0.0, count=cnt),
                camera_id=camera_id,
                session_id=session_id,
                zone_label=z,
                trigger_rule="REPEATED_UNATTENDED_TABLE",
                model_version="incident_rules_v1",
                confidence=0.78,
                recurrence_count=cnt,
                evidence_event_ids_json="[]",
                created_at=now_dt,
                updated_at=now_dt,
            )
            db.add(inc)
            created.append(inc)

    # Long queue rule where queue is visibly supported (FR-39)
    if queue_supported and queue_length is not None and queue_length >= queue_threshold:
        if not _recent_duplicate("long_queue", "queue_zone", 180.0):
            rule = DEFAULT_INCIDENT_RULES["LONG_QUEUE"]
            inc = OperationalIncidentRecord(
                incident_id=f"inc_{uuid.uuid4().hex[:12]}",
                category="long_queue",
                severity=rule["base_severity"],
                status="Candidate",
                workflow_state="open",
                neutral_title=f"Candidate event: elevated queue length ({queue_length} patrons)",
                neutral_summary=rule["neutral_template"].format(zone="queue_zone", dur=0.0, count=queue_length),
                camera_id=camera_id,
                session_id=session_id,
                zone_label="queue_zone",
                trigger_rule="LONG_QUEUE",
                model_version="incident_rules_v1",
                confidence=0.82,
                recurrence_count=1,
                evidence_event_ids_json="[]",
                created_at=now_dt,
                updated_at=now_dt,
            )
            db.add(inc)
            created.append(inc)

    if created:
        db.commit()
        for inc in created:
            db.refresh(inc)
    return created


def dispatch_optional_email_notice(db: Session, incident: OperationalIncidentRecord) -> Dict[str, Any]:
    """
    Optional metadata-only SMTP notification (disabled by default, NEVER attaches video FR-46).
    Email failures never affect dashboard/pipeline operation (UC-08).
    """
    pol = get_retention_policy(db)
    if not pol.smtp_enabled or not pol.smtp_recipient:
        return {"sent": False, "reason": "smtp_disabled"}

    smtp_host = os.getenv("DINESIGHT_SMTP_HOST", "")
    smtp_port = int(os.getenv("DINESIGHT_SMTP_PORT", "587"))
    if not smtp_host:
        return {"sent": False, "reason": "smtp_host_unconfigured"}

    try:
        msg = EmailMessage()
        msg["Subject"] = f"[DineSight Candidate Incident - {incident.severity}] {incident.neutral_title}"
        msg["From"] = os.getenv("DINESIGHT_SMTP_FROM", "dinesight@localhost")
        msg["To"] = pol.smtp_recipient
        msg.set_content(
            f"Incident ID: {incident.incident_id}\n"
            f"Category: {incident.category}\n"
            f"Severity: {incident.severity}\n"
            f"Status: {incident.status}\n"
            f"Camera: {incident.camera_id} | Zone: {incident.zone_label}\n"
            f"Details: {incident.neutral_summary}\n"
            "(No video attachment included per FR-46 privacy policy.)\n"
        )
        with smtplib.SMTP(smtp_host, smtp_port, timeout=5) as server:
            user = os.getenv("DINESIGHT_SMTP_USER")
            pwd = os.getenv("DINESIGHT_SMTP_PASS")
            if user and pwd:
                server.starttls()
                server.login(user, pwd)
            server.send_message(msg)
        return {"sent": True, "recipient": pol.smtp_recipient}
    except Exception as exc:
        return {"sent": False, "reason": f"smtp_error_ignored: {exc}"}


def apply_incident_action(
    db: Session,
    incident_id: str,
    action: str,
    actor_username: str,
    actor_role: str,
    outcome_status: Optional[str] = None,
    note: Optional[str] = None,
) -> OperationalIncidentRecord:
    """
    Manager/Owner incident workflow: acknowledge, dismiss, escalate (notifies Owner),
    and human verification status setting with append-only audit log (FR-42, FR-47).
    """
    inc = db.query(OperationalIncidentRecord).filter(OperationalIncidentRecord.incident_id == incident_id).first()
    if not inc:
        raise ValueError(f"Incident '{incident_id}' not found.")

    old_state = {
        "status": inc.status,
        "workflow_state": inc.workflow_state,
        "escalated_to_owner": inc.escalated_to_owner,
        "outcome_note": inc.outcome_note,
    }

    act = action.lower()
    if act == "acknowledge":
        inc.workflow_state = "acknowledged"
    elif act == "dismiss":
        inc.workflow_state = "dismissed"
        if not outcome_status:
            inc.status = "False Positive"
    elif act == "escalate":
        inc.workflow_state = "escalated"
        inc.escalated_to_owner = True
    elif act == "verify":
        inc.status = "Verified"
        inc.workflow_state = "acknowledged"
    else:
        raise ValueError(f"Unsupported incident action: {action}")

    if outcome_status:
        if outcome_status not in ("Candidate", "Uncertain", "Verified", "False Positive"):
            raise ValueError(f"Invalid incident status: {outcome_status}")
        inc.status = outcome_status

    if note is not None:
        inc.outcome_note = note
    inc.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(inc)

    record_audit(
        db,
        actor_username=actor_username,
        actor_role=actor_role,
        action=f"incident_{act}",
        target_type="incident",
        target_id=inc.incident_id,
        old_state=old_state,
        new_state={
            "status": inc.status,
            "workflow_state": inc.workflow_state,
            "escalated_to_owner": inc.escalated_to_owner,
            "outcome_note": inc.outcome_note,
        },
        note=note,
    )
    if act == "escalate":
        dispatch_optional_email_notice(db, inc)
    return inc
