"""
DineSight AI - Queue API Routes (Module 4: API)
===============================================
Endpoints for live queue monitoring, aggregate wait-time statistics, and session history.
"""

from datetime import datetime
from typing import Optional
from fastapi import APIRouter, Depends, Query

from backend.app.api.dependencies import get_live_service, get_queue_repo
from backend.app.api.session_context import resolve_session_context
from backend.app.repositories.queue_repository import QueueRepository
from backend.app.schemas.event import PaginatedResponse
from backend.app.schemas.queue import (
    QueueCurrentResponse,
    QueueSessionRead,
    QueueStatisticsResponse,
)
from backend.app.services.live_state_service import LiveStateService

router = APIRouter(prefix="/queue", tags=["Queue"])


@router.get("/current", response_model=QueueCurrentResponse, summary="Get Live Queue Status")
def get_current_queue(
    session_id: Optional[str] = None,
    live_service: LiveStateService = Depends(get_live_service),
    queue_repo: QueueRepository = Depends(get_queue_repo),
):
    """
    Return current in-memory queue telemetry from the active computer vision pipeline.
    Explicitly reports `available: False` when the camera view lacks a queue region.
    """
    db = getattr(queue_repo, "db", None)
    ctx = resolve_session_context(session_id=session_id, live_service=live_service, db=db)
    target_sid = ctx["session_id"]

    if not ctx["queue_supported"]:
        return QueueCurrentResponse(
            is_live=ctx["use_live"],
            available=False,
            session_id=target_sid,
            current_queue_length=None,
            counter_count=None,
            total_waiting_count=None,
            longest_current_wait_sec=None,
            current_service_time_sec=None,
            active_waiters=[],
            message=ctx["queue_unavailable_reason"] or "Queue monitoring unavailable for this camera view.",
        )

    if session_id and not ctx["use_live"]:
        return QueueCurrentResponse(
            is_live=False,
            available=True,
            session_id=target_sid,
            current_queue_length=0,
            active_waiters=[],
            message="Video processing pipeline is not currently running for this session.",
        )

    data = live_service.get_live_queue_metrics()
    return QueueCurrentResponse(session_id=target_sid, **data)


@router.get("/statistics", response_model=QueueStatisticsResponse, summary="Get Aggregate Wait Statistics")
def get_queue_statistics(
    start_time: Optional[datetime] = None,
    end_time: Optional[datetime] = None,
    session_id: Optional[str] = None,
    queue_repo: QueueRepository = Depends(get_queue_repo),
    live_service: LiveStateService = Depends(get_live_service),
):
    """
    Calculate summary statistics across completed queue waiting sessions.
    Returns `available: False` when the session's camera view lacks a queue ROI.
    """
    live_svc = live_service if hasattr(live_service, "is_pipeline_active") else None
    ctx = resolve_session_context(
        session_id=session_id,
        live_service=live_svc,
        db=getattr(queue_repo, "db", None),
    )
    target_sid = ctx["session_id"]

    if not ctx["queue_supported"]:
        return QueueStatisticsResponse(
            available=False,
            session_id=target_sid,
            total_completed_sessions=None,
            avg_waiting_seconds=None,
            min_waiting_seconds=None,
            max_waiting_seconds=None,
            message=ctx["queue_unavailable_reason"] or "Queue monitoring unavailable for this camera view.",
        )

    if target_sid:
        stats = queue_repo.get_statistics(
            start_time=start_time, end_time=end_time, session_id=target_sid
        )
    else:
        stats = queue_repo.get_statistics(start_time=start_time, end_time=end_time)
    return QueueStatisticsResponse(available=True, session_id=target_sid, **stats)


@router.get("/history", response_model=PaginatedResponse[QueueSessionRead], summary="Get Historical Queue Sessions")
def get_queue_history(
    start_time: Optional[datetime] = None,
    end_time: Optional[datetime] = None,
    session_id: Optional[str] = None,
    limit: int = Query(50, ge=1, le=200, description="Items per page"),
    offset: int = Query(0, ge=0, description="Page offset"),
    queue_repo: QueueRepository = Depends(get_queue_repo),
    live_service: LiveStateService = Depends(get_live_service),
):
    """Retrieve completed anonymous queue sessions with pagination."""
    live_svc = live_service if hasattr(live_service, "is_pipeline_active") else None
    ctx = resolve_session_context(
        session_id=session_id,
        live_service=live_svc,
        db=getattr(queue_repo, "db", None),
    )
    target_sid = ctx["session_id"]
    safe_limit = limit if isinstance(limit, int) else 50
    safe_offset = offset if isinstance(offset, int) else 0

    if not ctx["queue_supported"]:
        return PaginatedResponse(total=0, page_size=0, offset=safe_offset, items=[])

    if target_sid:
        items, total = queue_repo.get_sessions(
            start_time=start_time,
            end_time=end_time,
            limit=safe_limit,
            offset=safe_offset,
            session_id=target_sid,
        )
    else:
        items, total = queue_repo.get_sessions(
            start_time=start_time,
            end_time=end_time,
            limit=safe_limit,
            offset=safe_offset,
        )
    return PaginatedResponse(
        total=total,
        page_size=len(items),
        offset=safe_offset,
        items=items,
    )
