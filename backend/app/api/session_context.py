"""
DineSight AI - API Session Context Resolver
===========================================
Resolves active or requested test-session IDs, camera capabilities
(queue_supported, entrance_supported), and table IDs without mixing
historical/sample records across video sessions.
"""

from typing import Any, Dict, List, Optional
from sqlalchemy.orm import Session

from backend.app.core.video_catalog import load_roi_capabilities, resolve_roi_for_session
from backend.app.repositories.session_repository import SessionRepository


def resolve_session_context(
    session_id: Optional[str],
    live_service: Any,
    db: Optional[Any],
) -> Dict[str, Any]:
    """
    Determine effective `session_id`, whether live in-memory telemetry applies
    to this session, and camera capability flags from its calibrated ROI file.
    """
    sess_repo = SessionRepository(db) if isinstance(db, Session) else None
    runtime: Dict[str, Any] = {}
    is_live = False

    if live_service is not None:
        is_live = bool(live_service.is_pipeline_active())
        if hasattr(live_service, "get_runtime_telemetry"):
            rt = live_service.get_runtime_telemetry()
            if isinstance(rt, dict):
                runtime = rt

    active_live_session = runtime.get("active_session_id") if is_live else None

    if session_id:
        target_session_id: Optional[str] = session_id
        use_live = bool(is_live and active_live_session == session_id)
    else:
        if is_live and active_live_session:
            target_session_id = active_live_session
            use_live = True
        elif sess_repo is not None:
            latest = sess_repo.get_latest_session()
            target_session_id = latest.session_id if latest else None
            use_live = False if target_session_id else is_live
        else:
            target_session_id = None
            use_live = is_live

    sess_row = (
        sess_repo.get_session(target_session_id)
        if (sess_repo is not None and target_session_id)
        else None
    )

    roi_path: Optional[str] = None
    if use_live and runtime.get("roi_config_path"):
        roi_path = runtime.get("roi_config_path")
    elif sess_row and sess_row.roi_config_path:
        roi_path = sess_row.roi_config_path
    elif target_session_id:
        roi_path = resolve_roi_for_session(target_session_id)
        if not roi_path:
            if target_session_id == "CCTV_1796713816471":
                roi_path = "config/rois_1796713816471.json"
            elif target_session_id in ("LEGACY_SESSION", "SAMPLE_RESTAURANT_CCTV"):
                roi_path = "config/rois.json"

    table_ids: Optional[List[str]] = None
    queue_supported = True
    entrance_supported = True
    queue_reason: Optional[str] = None
    entrance_reason: Optional[str] = None

    if roi_path:
        caps = load_roi_capabilities(roi_path)
        if caps.get("table_ids"):
            table_ids = caps["table_ids"]
        queue_supported = bool(caps.get("queue_supported", True))
        entrance_supported = bool(caps.get("entrance_supported", True))
        queue_reason = caps.get("queue_unavailable_reason")
        entrance_reason = caps.get("entrance_unavailable_reason")

    if sess_row is not None:
        if not sess_row.queue_supported:
            queue_supported = False
            queue_reason = queue_reason or "Queue analytics not supported for this camera view."
        if not sess_row.entrance_supported:
            entrance_supported = False
            entrance_reason = entrance_reason or "Entrance crossing line not visible in this camera view."

    return {
        "session_id": target_session_id,
        "use_live": use_live,
        "is_live": is_live,
        "runtime": runtime,
        "session_row": sess_row,
        "roi_config_path": roi_path,
        "table_ids": table_ids,
        "queue_supported": queue_supported,
        "entrance_supported": entrance_supported,
        "queue_unavailable_reason": queue_reason,
        "entrance_unavailable_reason": entrance_reason,
    }
