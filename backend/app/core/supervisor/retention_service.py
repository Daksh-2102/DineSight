"""
DineSight AI - STO: Configurable Retention & Logged Automatic Purge (FR-60, NFR-11)
===================================================================================
Enforces data-class retention defaults (routine clips: 14d, verified-incident clips: 90d,
events/audit metadata: 12 months) and writes an append-only audit record on purge.
"""

from datetime import datetime, timedelta, timezone
import json
import os
from typing import Any, Dict, Optional
from sqlalchemy.orm import Session

from backend.app.db.models import TemporalEventRecord, VideoSegmentRecord
from backend.app.services.audit_service import get_retention_policy, record_audit


def run_retention_purge(
    db: Session,
    actor_username: str = "system",
    actor_role: str = "system",
    now_utc: Optional[datetime] = None,
) -> Dict[str, Any]:
    """Purge expired clips/events strictly according to RetentionPolicyConfig (AC-13)."""
    pol = get_retention_policy(db)
    ref_now = now_utc or datetime.now(timezone.utc)

    routine_cutoff = ref_now - timedelta(days=int(pol.routine_clip_days))
    verified_cutoff = ref_now - timedelta(days=int(pol.verified_incident_days))
    event_cutoff = ref_now - timedelta(days=int(pol.event_audit_months) * 30)

    purged_clips = 0
    files_removed = 0

    candidates = db.query(VideoSegmentRecord).filter(VideoSegmentRecord.is_purged == False).all()  # noqa: E712
    for seg in candidates:
        seg_ts = seg.created_at
        if seg_ts.tzinfo is None:
            seg_ts = seg_ts.replace(tzinfo=timezone.utc)
        cutoff = verified_cutoff if seg.retention_class == "verified_incident" else routine_cutoff
        if seg_ts < cutoff:
            if seg.file_path and os.path.exists(seg.file_path):
                try:
                    os.remove(seg.file_path)
                    files_removed += 1
                except OSError:
                    pass
            if seg.thumbnails_json:
                try:
                    for tpath in json.loads(seg.thumbnails_json):
                        if tpath and os.path.exists(tpath):
                            os.remove(tpath)
                except Exception:
                    pass
            seg.is_purged = True
            purged_clips += 1

    purged_events = (
        db.query(TemporalEventRecord)
        .filter(TemporalEventRecord.start_ts < event_cutoff)
        .delete(synchronize_session=False)
    )
    db.commit()

    record_audit(
        db,
        actor_username=actor_username,
        actor_role=actor_role,
        action="retention_purge",
        target_type="storage_retention",
        target_id="policy_1",
        new_state={
            "purged_clips": purged_clips,
            "files_removed": files_removed,
            "purged_events": int(purged_events),
            "ref_now": ref_now.isoformat(),
        },
    )
    return {
        "purged_clips": purged_clips,
        "files_removed": files_removed,
        "purged_events": int(purged_events),
        "routine_cutoff": routine_cutoff.isoformat(),
        "verified_cutoff": verified_cutoff.isoformat(),
    }
