"""
DineSight AI - Module 5: Optional Vendor-Neutral CRM Adapter & Correlation
=========================================================================
Optional, disabled by default (FR-49 to FR-52).
- Pseudonymizes customer identifiers (no names, emails, or faces saved)
- Computes temporal associations with Service/Incident events + sample size
- Never implies proof of causality; CRM failure/absence leaves other modules unaffected
"""

import csv
from datetime import datetime, timedelta, timezone
import hashlib
import io
import json
import os
from typing import Any, Dict, List, Optional
from sqlalchemy.orm import Session

from backend.app.db.models import (
    CrmRecordEntry,
    OperationalIncidentRecord,
    TemporalEventRecord,
)
from backend.app.services.audit_service import get_retention_policy, record_audit


def pseudonymize_customer_key(raw_identifier: str) -> str:
    """One-way salted SHA-256 pseudonymization (FR-51)."""
    salt = os.getenv("DINESIGHT_CRM_SALT", "dinesight_local_crm_salt_v1")
    digest = hashlib.sha256(f"{salt}:{raw_identifier.strip()}".encode("utf-8")).hexdigest()
    return f"crm_{digest[:16]}"


def _parse_iso_dt(raw: Any) -> datetime:
    if isinstance(raw, datetime):
        return raw if raw.tzinfo else raw.replace(tzinfo=timezone.utc)
    if not raw:
        return datetime.now(timezone.utc)
    try:
        dt = datetime.fromisoformat(str(raw).replace("Z", "+00:00"))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return datetime.now(timezone.utc)


def import_crm_payload(
    db: Session,
    records: List[Dict[str, Any]],
    source_name: str,
    actor_username: str,
    actor_role: str,
) -> Dict[str, Any]:
    """Import vendor-neutral JSON/CSV CRM rows when CRM integration is enabled."""
    pol = get_retention_policy(db)
    if not pol.crm_enabled:
        return {
            "imported": 0,
            "status": "disabled",
            "message": "CRM integration is disabled by default (enable in Owner CRM settings first).",
        }

    created = 0
    for row in records:
        rtype = str(row.get("record_type", "feedback")).lower()
        if rtype not in ("feedback", "complaint", "reservation"):
            rtype = "feedback"
        raw_cust = str(row.get("customer_id") or row.get("email") or row.get("guest_ref") or f"anon_{created}")
        pseudo = pseudonymize_customer_key(raw_cust)
        rating_val = None
        if row.get("rating") not in (None, ""):
            try:
                rating_val = max(1.0, min(5.0, float(row["rating"])))
            except Exception:
                rating_val = None

        entry = CrmRecordEntry(
            record_type=rtype,
            pseudonym_key=pseudo,
            table_id=str(row["table_id"]).upper() if row.get("table_id") else None,
            rating=rating_val,
            summary=str(row.get("summary") or "")[:500],
            event_ts=_parse_iso_dt(row.get("event_ts") or row.get("timestamp")),
            source_name=source_name[:64],
        )
        db.add(entry)
        created += 1

    db.commit()
    record_audit(
        db,
        actor_username=actor_username,
        actor_role=actor_role,
        action="crm_import",
        target_type="crm_records",
        target_id=source_name,
        new_state={"imported_count": created},
    )
    return {"imported": created, "status": "ok", "source_name": source_name}


def parse_crm_csv(csv_text: str) -> List[Dict[str, Any]]:
    reader = csv.DictReader(io.StringIO(csv_text))
    return [dict(r) for r in reader]


def correlate_crm_with_service(
    db: Session,
    window_minutes: int = 30,
    include_individual_records: bool = True,
) -> Dict[str, Any]:
    """
    Temporally associate CRM feedback/complaints with observed service events & incidents (FR-50).
    Explicitly enforces fault isolation (FR-52) and privacy aggregation for Managers (Sec 3.3).
    """
    pol = get_retention_policy(db)
    if not pol.crm_enabled:
        return {
            "enabled": False,
            "status": "disabled",
            "message": "Optional CRM module is disabled by default; other modules remain active.",
            "sample_sizes": {"total_records": 0, "complaints": 0, "feedback": 0, "reservations": 0},
            "associations": [],
            "records": [],
        }

    try:
        rows = db.query(CrmRecordEntry).order_by(CrmRecordEntry.event_ts.desc()).limit(250).all()
    except Exception as exc:
        return {
            "enabled": True,
            "status": "unavailable",
            "message": f"CRM store unavailable cleanly without impacting operations: {exc}",
            "sample_sizes": {"total_records": 0},
            "associations": [],
            "records": [],
        }

    ratings = [r.rating for r in rows if r.rating is not None]
    avg_rating = round(sum(ratings) / len(ratings), 2) if ratings else None
    window = timedelta(minutes=max(1, int(window_minutes)))

    associations: List[Dict[str, Any]] = []
    for r in rows[:50]:
        ev_q = db.query(TemporalEventRecord).filter(
            TemporalEventRecord.start_ts >= (r.event_ts - window),
            TemporalEventRecord.start_ts <= (r.event_ts + window),
        )
        if r.table_id:
            ev_q = ev_q.filter(TemporalEventRecord.table_id == r.table_id)
        nearby_events = ev_q.limit(10).all()

        inc_q = db.query(OperationalIncidentRecord).filter(
            OperationalIncidentRecord.created_at >= (r.event_ts - window),
            OperationalIncidentRecord.created_at <= (r.event_ts + window),
        )
        if r.table_id:
            inc_q = inc_q.filter(OperationalIncidentRecord.zone_label == r.table_id)
        nearby_incs = inc_q.limit(5).all()

        associations.append({
            "crm_id": r.id,
            "pseudonym_key": r.pseudonym_key,
            "record_type": r.record_type,
            "table_id": r.table_id,
            "rating": r.rating,
            "event_ts": r.event_ts.isoformat(),
            "associated_event_count": len(nearby_events),
            "associated_incident_count": len(nearby_incs),
            "sample_note": f"Window +/-{window_minutes}m; temporal association only, not proof of causality.",
        })

    return {
        "enabled": True,
        "status": "ok" if len(rows) >= 5 else "small_sample",
        "disclaimer": "Temporal association only (configurable window); never presented as causal proof (FR-50).",
        "sample_sizes": {
            "total_records": len(rows),
            "rated_count": len(ratings),
            "complaints": sum(1 for r in rows if r.record_type == "complaint"),
            "feedback": sum(1 for r in rows if r.record_type == "feedback"),
            "reservations": sum(1 for r in rows if r.record_type == "reservation"),
        },
        "avg_rating": avg_rating,
        "associations": associations,
        "records": [
            {
                "id": r.id,
                "record_type": r.record_type,
                "pseudonym_key": r.pseudonym_key,
                "table_id": r.table_id,
                "rating": r.rating,
                "summary": r.summary,
                "event_ts": r.event_ts.isoformat(),
            }
            for r in rows
        ] if include_individual_records else [],
    }


def delete_crm_subject(
    db: Session,
    pseudonym_key: str,
    actor_username: str,
    actor_role: str,
) -> int:
    """Right-to-erasure deletion for a pseudonymized CRM subject (FR-51)."""
    deleted = (
        db.query(CrmRecordEntry)
        .filter(CrmRecordEntry.pseudonym_key == pseudonym_key)
        .delete(synchronize_session=False)
    )
    db.commit()
    record_audit(
        db,
        actor_username=actor_username,
        actor_role=actor_role,
        action="crm_subject_deleted",
        target_type="crm_records",
        target_id=pseudonym_key,
        new_state={"deleted_rows": int(deleted)},
    )
    return int(deleted)
