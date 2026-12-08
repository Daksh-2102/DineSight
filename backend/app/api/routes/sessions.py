"""
DineSight AI - Video Test Session Management API Routes
======================================================
Lists isolated CCTV test sessions and supports safe, Owner-only deletion of a
specific test session without erasing LEGACY_SESSION or other video runs.
"""

from typing import Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy.orm import Session

from backend.app.api.dependencies import get_live_service, get_session_repo, require_role
from backend.app.db.connection import get_db
from backend.app.repositories.session_repository import SessionRepository
from backend.app.services.live_state_service import LiveStateService

router = APIRouter(prefix="/sessions", tags=["Sessions"])


@router.get("", summary="List Recorded Video Processing Sessions")
def list_sessions(
    session_repo: SessionRepository = Depends(get_session_repo),
    live_service: LiveStateService = Depends(get_live_service),
    db: Session = Depends(get_db),
):
    """Return all recorded CCTV test sessions plus LEGACY_SESSION summary."""
    sessions = session_repo.list_sessions()
    runtime = live_service.get_runtime_telemetry()
    active_sid = runtime.get("active_session_id") if live_service.is_pipeline_active() else None

    result = []
    seen_ids = set()
    for s in sessions:
        seen_ids.add(s.session_id)
        result.append({
            "session_id": s.session_id,
            "video_source": s.video_source,
            "roi_config_path": s.roi_config_path,
            "status": "PAUSED" if (active_sid == s.session_id and runtime.get("is_paused")) else s.status,
            "is_active": active_sid == s.session_id,
            "queue_supported": s.queue_supported,
            "entrance_supported": s.entrance_supported,
            "source_fps": s.source_fps,
            "total_frames": s.total_frames,
            "processed_frames": s.processed_frames,
            "skipped_frames": s.skipped_frames,
            "dropped_frames": s.dropped_frames,
            "duration_seconds": s.duration_seconds,
            "processed_duration_seconds": s.processed_duration_seconds,
            "avg_pipeline_fps": s.avg_pipeline_fps,
            "mean_inference_ms": s.mean_inference_ms,
            "peak_occupancy_tables": s.peak_occupancy_tables,
            "device_name": s.device_name,
            "started_at": s.started_at.isoformat() if s.started_at else None,
            "completed_at": s.completed_at.isoformat() if s.completed_at else None,
        })

    # Always expose LEGACY_SESSION if pre-existing legacy rows exist
    if "LEGACY_SESSION" not in seen_ids:
        from backend.app.db.models import TableStateEvent
        legacy_count = db.query(TableStateEvent).filter(TableStateEvent.session_id == "LEGACY_SESSION").count()
        if legacy_count > 0:
            result.append({
                "session_id": "LEGACY_SESSION",
                "video_source": "data/sample_videos/restaurant_cctv_sample.mp4",
                "roi_config_path": "config/rois.json",
                "status": "HISTORICAL",
                "is_active": False,
                "queue_supported": True,
                "entrance_supported": True,
                "source_fps": 25.0,
                "total_frames": 0,
                "processed_frames": 0,
                "skipped_frames": 0,
                "dropped_frames": 0,
                "duration_seconds": 59.0,
                "processed_duration_seconds": 59.0,
                "avg_pipeline_fps": 0.0,
                "mean_inference_ms": 0.0,
                "peak_occupancy_tables": 0,
                "device_name": "CPU",
                "started_at": None,
                "completed_at": None,
            })

    return {
        "active_session_id": active_sid,
        "sessions": result,
    }


@router.delete("/{session_id}", summary="Delete Specific Test Session (Owner Only)")
def delete_session(
    session_id: str,
    confirm: bool = Query(False, description="Must be true to confirm isolated session cleanup"),
    current_user: dict = Depends(require_role("owner")),
    session_repo: SessionRepository = Depends(get_session_repo),
):
    """
    Safely delete records belonging to a specific test session (never LEGACY_SESSION).
    Requires Owner authentication and explicit `confirm=true`.
    """
    if not confirm:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Explicit confirmation required (?confirm=true) before deleting session records.",
        )
    if session_id == "LEGACY_SESSION":
        raise HTTPException(
            status_code=status.HTTP_403_FORBIDDEN,
            detail="LEGACY_SESSION historical records are protected and cannot be bulk-deleted.",
        )

    counts = session_repo.delete_session_data(session_id=session_id, include_session_row=True)
    return {
        "status": "deleted",
        "session_id": session_id,
        "deleted_by": current_user["username"],
        **counts,
    }
