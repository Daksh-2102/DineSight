"""
DineSight AI - Module 2: Waiter Service Analytics Engine
=======================================================
Computes per-track waiter/staff indicators from TemporalEventRecord streams using
anonymous session-scoped labels (S-<id>), accompanying every metric with observation
coverage, uncertainty flags, and manual audited role correction (FR-18 to FR-23).
"""

from datetime import datetime, timezone
import json
import math
from typing import Any, Dict, List, Optional, Tuple
from sqlalchemy.orm import Session

from backend.app.db.models import TemporalEventRecord, TrackSessionRecord
from backend.app.services.audit_service import record_audit


def _parse_ts(val: Any) -> Optional[datetime]:
    if val is None:
        return None
    if isinstance(val, datetime):
        return val if val.tzinfo else val.replace(tzinfo=timezone.utc)
    try:
        dt = datetime.fromisoformat(str(val))
        return dt if dt.tzinfo else dt.replace(tzinfo=timezone.utc)
    except Exception:
        return None


def compute_waiter_service_metrics(
    events: List[Dict[str, Any]],
    total_observable_tables: int = 6,
    section_assignments: Optional[Dict[str, str]] = None,
    track_coverage_map: Optional[Dict[str, float]] = None,
    min_coverage: float = 0.70,
    unattended_alert_sec: float = 60.0,
) -> Dict[str, Any]:
    """
    Compute transparent staff-track and seating-level service indicators (FR-19 to FR-23).

    Attribution rule (SRS Appendix B.1):
    - If a table section assignment maps table_id -> staff_label, attribute seating to that track.
    - Otherwise attribute seating to the first anonymous staff track S-* that approaches it
      (explicitly marked in every output because shared sections can mis-attribute).
    """
    section_assignments = section_assignments or {}
    track_coverage_map = track_coverage_map or {}
    total_tables = max(1, int(total_observable_tables or 1))

    sorted_events = sorted(events, key=lambda e: _parse_ts(e.get("start_ts")) or datetime.min.replace(tzinfo=timezone.utc))

    # Split each session_id into continuous observation runs (gap > 30 min starts a new run)
    # so restarting a camera/clip hours or days later never stretches open seatings across days.
    GAP_SPLIT_SEC = 1800.0
    last_ts_by_sid: Dict[str, datetime] = {}
    run_idx_by_sid: Dict[str, int] = {}

    open_seatings: Dict[Tuple[str, str], Dict[str, Any]] = {}
    session_latest_ts: Dict[str, datetime] = {}
    seatings: List[Dict[str, Any]] = []
    staff_visits: Dict[str, List[Dict[str, Any]]] = {}
    desk_visits: List[Dict[str, Any]] = []
    dispatch_times: List[float] = []
    excluded_unknown = 0

    for ev in sorted_events:
        etype = str(ev.get("event_type", "")).upper()
        base_sid = str(ev.get("session_id") or "default_session")
        table_id = ev.get("table_id") or ev.get("zone_label")
        ts = _parse_ts(ev.get("start_ts"))
        end_ts = _parse_ts(ev.get("end_ts")) or ts
        if ts is None:
            continue
        prev_sid_ts = last_ts_by_sid.get(base_sid)
        if prev_sid_ts is not None and (ts - prev_sid_ts).total_seconds() > GAP_SPLIT_SEC:
            run_idx_by_sid[base_sid] = run_idx_by_sid.get(base_sid, 0) + 1
        last_ts_by_sid[base_sid] = max(prev_sid_ts, end_ts) if prev_sid_ts else end_ts
        sid = f"{base_sid}#r{run_idx_by_sid.get(base_sid, 0)}"

        prev_latest = session_latest_ts.get(sid)
        if prev_latest is None or end_ts > prev_latest:
            session_latest_ts[sid] = end_ts
        track_ids = ev.get("track_ids", [])
        if isinstance(track_ids, str):
            try:
                track_ids = json.loads(track_ids)
            except Exception:
                track_ids = []
        ev_evidence = ev.get("evidence") or {}
        if isinstance(ev_evidence, str):
            try:
                ev_evidence = json.loads(ev_evidence)
            except Exception:
                ev_evidence = {}

        if etype in ("STAFF_AT_SERVICE_DESK", "SERVICE_DESK_VISIT"):
            s_lbl = str(track_ids[0]) if track_ids else "UNKNOWN"
            dwell = float(ev.get("duration_sec") or ev_evidence.get("dwell_sec") or 0.0)
            desk_visits.append({
                "track_label": s_lbl,
                "zone_name": ev.get("zone_label") or ev_evidence.get("zone_name") or "Service Desk",
                "is_staff": etype == "STAFF_AT_SERVICE_DESK" or s_lbl.startswith("S-"),
                "dwell_sec": round(dwell, 2),
                "visited_at": ts.isoformat(),
            })
            continue

        skey = (sid, str(table_id)) if table_id else None

        if etype == "CUSTOMER_SEATED" and skey:
            if float(ev.get("confidence", 1.0) or 0.0) < 0.35:
                excluded_unknown += 1
                continue
            seating = {
                "session_id": sid,
                "table_id": str(table_id),
                "seated_ts": ts,
                "left_ts": None,
                "event_duration_sec": float(ev.get("duration_sec") or 0.0),
                "approaches": [],
                "attributed_staff": section_assignments.get(str(table_id)),
                "attribution_mode": "section_assignment" if str(table_id) in section_assignments else "first_approach_fallback",
            }
            open_seatings[skey] = seating
            seatings.append(seating)

        elif etype == "CUSTOMER_LEFT" and skey:
            s = open_seatings.pop(skey, None)
            if s is not None:
                s["left_ts"] = end_ts

        elif etype == "STAFF_APPROACHED_TABLE" and skey:
            disp_s = ev_evidence.get("service_desk_dispatch_sec")
            if disp_s is not None:
                try:
                    dispatch_times.append(float(disp_s))
                except Exception:
                    pass
            staff_lbls = [str(t) for t in track_ids if str(t).startswith("S-")]
            if not staff_lbls and track_ids:
                staff_lbls = [str(track_ids[0])]
            for s_lbl in staff_lbls:
                staff_visits.setdefault(s_lbl, []).append({"table_id": str(table_id), "ts": ts, "session_id": sid})
                s = open_seatings.get(skey)
                if s is not None:
                    s["approaches"].append((s_lbl, ts))
                    if s["attributed_staff"] is None:
                        s["attributed_staff"] = s_lbl

    # Compute per-seating metrics using each session's OWN end timestamp (never bleeding across days)
    seating_records: List[Dict[str, Any]] = []
    staff_seatings: Dict[str, List[Dict[str, Any]]] = {s_lbl: [] for s_lbl in staff_visits}
    unattended_intervals: List[Dict[str, Any]] = []

    fallback_ts = max(session_latest_ts.values(), default=datetime.now(timezone.utc))

    for s in seatings:
        sess_end = session_latest_ts.get(s["session_id"], fallback_ts)
        end_t = s["left_ts"] or sess_end
        duration_sec = max(s["event_duration_sec"], max(0.0, (end_t - s["seated_ts"]).total_seconds()))
        approaches = sorted(s["approaches"], key=lambda a: a[1])
        first_approach_sec: Optional[float] = None
        if approaches:
            first_approach_sec = round(max(0.0, (approaches[0][1] - s["seated_ts"]).total_seconds()), 2)
            unattended_sec = first_approach_sec
        else:
            unattended_sec = round(duration_sec, 2)

        delayed = unattended_sec >= float(unattended_alert_sec)
        if delayed:
            unattended_intervals.append({
                "table_id": s["table_id"],
                "unattended_sec": unattended_sec,
                "attributed_staff": s["attributed_staff"],
            })

        revisit_within_window = False
        if len(approaches) >= 2:
            gap_after_first = (approaches[1][1] - approaches[0][1]).total_seconds()
            if 5.0 <= gap_after_first <= 300.0:
                revisit_within_window = True

        rec = {
            "table_id": s["table_id"],
            "seated_at": s["seated_ts"].isoformat(),
            "left_at": s["left_ts"].isoformat() if s["left_ts"] else None,
            "occupied_duration_sec": round(duration_sec, 2),
            "time_to_first_approach_sec": first_approach_sec,
            "first_approach_is_estimate": True,
            "staff_visits_count": len(approaches),
            "unattended_duration_sec": unattended_sec,
            "delayed_service_flag": delayed,
            "revisit_within_window": revisit_within_window,
            "attributed_staff": s["attributed_staff"],
            "attribution_mode": s["attribution_mode"],
        }
        seating_records.append(rec)
        if s["attributed_staff"]:
            staff_seatings.setdefault(s["attributed_staff"], []).append(rec)

    # Compute per-staff-track indicators (FR-19 to FR-23)
    all_staff_keys = sorted(set(staff_visits.keys()) | set(staff_seatings.keys()))
    per_staff: List[Dict[str, Any]] = []
    for s_lbl in all_staff_keys:
        visits = sorted(staff_visits.get(s_lbl, []), key=lambda v: v["ts"])
        s_seatings = staff_seatings.get(s_lbl, [])
        inter_visit_gaps = [
            round((visits[i]["ts"] - visits[i - 1]["ts"]).total_seconds(), 2)
            for i in range(1, len(visits))
        ]
        t_firsts = [x["time_to_first_approach_sec"] for x in s_seatings if x["time_to_first_approach_sec"] is not None]
        mean_resp = round(sum(t_firsts) / len(t_firsts), 2) if t_firsts else None
        total_unatt = round(sum(x["unattended_duration_sec"] for x in s_seatings), 2)
        total_occ = round(sum(x["occupied_duration_sec"] for x in s_seatings), 2)
        unatt_share = round(total_unatt / total_occ, 4) if total_occ > 0 else None

        tables_served = sorted({v["table_id"] for v in visits})
        coverage_val = float(track_coverage_map.get(s_lbl, 0.85 if visits else 0.0))
        q_flag = "ok" if (coverage_val >= min_coverage and len(visits) >= 1) else "insufficient_data"

        per_staff.append({
            "track_label": s_lbl,
            "role_label": "STAFF_CANDIDATE",
            "anonymous_notice": "Session-scoped anonymous track ID (no biometric identity).",
            "attributed_seatings_count": len(s_seatings),
            "table_visits_count": len(visits),
            "tables_served": tables_served,
            "table_coverage_ratio": round(len(tables_served) / total_tables, 3),
            "mean_estimated_response_sec": mean_resp,
            "response_time_is_estimate": True,
            "inter_visit_intervals_sec": inter_visit_gaps,
            "mean_inter_visit_sec": round(sum(inter_visit_gaps) / len(inter_visit_gaps), 2) if inter_visit_gaps else None,
            "unattended_duration_sec": total_unatt,
            "occupied_section_sec": total_occ,
            "unattended_share": unatt_share,
            "observation_coverage": round(coverage_val, 3),
            "quality_flag": q_flag,
            "status_note": "insufficient data" if q_flag == "insufficient_data" else "reliable observation window",
            "attribution_method": "section_assignment_or_first_approach",
        })

    staff_desk_visits = [d for d in desk_visits if d["is_staff"]]
    desk_dwells = [d["dwell_sec"] for d in desk_visits if d["dwell_sec"] > 0.0]
    desk_by_staff: Dict[str, Dict[str, Any]] = {}
    for d in staff_desk_visits:
        entry = desk_by_staff.setdefault(d["track_label"], {"track_label": d["track_label"], "visits": 0, "total_dwell_sec": 0.0})
        entry["visits"] += 1
        entry["total_dwell_sec"] = round(entry["total_dwell_sec"] + d["dwell_sec"], 2)

    return {
        "total_seatings": len(seating_records),
        "excluded_unknown_seatings": excluded_unknown,
        "delayed_service_seatings": len(unattended_intervals),
        "active_staff_tracks": len(all_staff_keys),
        "attribution_notice": (
            "Where table sections are unassigned, seatings are attributed to the first "
            "approaching staff track; shared sections may cross-attribute."
        ),
        "staff_metrics": per_staff,
        "service_desk_metrics": {
            "total_desk_visits": len(desk_visits),
            "staff_desk_visits": len(staff_desk_visits),
            "patron_counter_visits": len(desk_visits) - len(staff_desk_visits),
            "mean_desk_dwell_sec": round(sum(desk_dwells) / len(desk_dwells), 2) if desk_dwells else None,
            "mean_dispatch_to_table_sec": round(sum(dispatch_times) / len(dispatch_times), 2) if dispatch_times else None,
            "staff_breakdown": sorted(desk_by_staff.values(), key=lambda x: x["visits"], reverse=True),
            "recent_visits": desk_visits[-10:],
        },
        "seating_records": seating_records,
        "unattended_alerts": unattended_intervals,
    }


def apply_manual_role_correction(
    db: Session,
    session_id: str,
    camera_id: str,
    raw_track_id: int,
    new_role: str,
    actor_username: str,
    actor_role: str,
    assigned_section: Optional[str] = None,
    note: Optional[str] = None,
) -> TrackSessionRecord:
    """
    Manual audited correction of provisional STAFF_CANDIDATE / CUSTOMER_CANDIDATE / UNKNOWN
    track roles (FR-18, UC-04).
    """
    valid_roles = {"STAFF_CANDIDATE", "CUSTOMER_CANDIDATE", "UNKNOWN"}
    norm_role = str(new_role).upper()
    if norm_role not in valid_roles:
        raise ValueError(f"Role must be one of {sorted(valid_roles)}")

    prefix = "S" if norm_role == "STAFF_CANDIDATE" else ("C" if norm_role == "CUSTOMER_CANDIDATE" else "U")
    rec = (
        db.query(TrackSessionRecord)
        .filter(
            TrackSessionRecord.session_id == session_id,
            TrackSessionRecord.camera_id == camera_id,
            TrackSessionRecord.raw_track_id == int(raw_track_id),
        )
        .first()
    )
    old_state = None
    if rec is None:
        rec = TrackSessionRecord(
            session_id=session_id,
            camera_id=camera_id,
            raw_track_id=int(raw_track_id),
            anonymous_label=f"{prefix}-{int(raw_track_id)}",
            role_label=norm_role,
            label_source="manual_override",
            manual_override_by=actor_username,
            observation_coverage=1.0,
            quality_flag="ok",
            assigned_section=assigned_section,
        )
        db.add(rec)
    else:
        old_state = {
            "role_label": rec.role_label,
            "anonymous_label": rec.anonymous_label,
            "assigned_section": rec.assigned_section,
        }
        rec.role_label = norm_role
        rec.anonymous_label = f"{prefix}-{int(raw_track_id)}"
        rec.label_source = "manual_override"
        rec.manual_override_by = actor_username
        if assigned_section is not None:
            rec.assigned_section = assigned_section

    db.commit()
    db.refresh(rec)

    record_audit(
        db,
        actor_username=actor_username,
        actor_role=actor_role,
        action="track_role_corrected",
        target_type="track_session",
        target_id=f"{session_id}:{camera_id}:{raw_track_id}",
        old_state=old_state,
        new_state={
            "role_label": rec.role_label,
            "anonymous_label": rec.anonymous_label,
            "assigned_section": rec.assigned_section,
        },
        note=note,
    )
    return rec
