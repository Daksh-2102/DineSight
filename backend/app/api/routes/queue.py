"""
DineSight AI - Queue API Routes (Module 4: API)
===============================================
Endpoints for live queue monitoring, aggregate wait-time statistics, and session history.
"""

from datetime import datetime
from typing import Optional
from fastapi import APIRouter, Depends, Query

from backend.app.api.dependencies import get_live_service, get_queue_repo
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
    live_service: LiveStateService = Depends(get_live_service),
):
    """
    Return current in-memory queue telemetry from the active computer vision pipeline.
    If the video processor is offline, clearly reports is_live: False.
    """
    data = live_service.get_live_queue_metrics()
    return QueueCurrentResponse(**data)


@router.get("/statistics", response_model=QueueStatisticsResponse, summary="Get Aggregate Wait Statistics")
def get_queue_statistics(
    start_time: Optional[datetime] = None,
    end_time: Optional[datetime] = None,
    queue_repo: QueueRepository = Depends(get_queue_repo),
):
    """
    Calculate summary statistics across all completed queue waiting sessions:
    - Average wait time (seconds)
    - Minimum wait time (seconds)
    - Maximum wait time (seconds)
    - Total completed sessions
    """
    stats = queue_repo.get_statistics(start_time=start_time, end_time=end_time)
    return QueueStatisticsResponse(**stats)


@router.get("/history", response_model=PaginatedResponse[QueueSessionRead], summary="Get Historical Queue Sessions")
def get_queue_history(
    start_time: Optional[datetime] = None,
    end_time: Optional[datetime] = None,
    limit: int = Query(50, ge=1, le=200, description="Items per page"),
    offset: int = Query(0, ge=0, description="Page offset"),
    queue_repo: QueueRepository = Depends(get_queue_repo),
):
    """Retrieve completed anonymous queue sessions with pagination."""
    items, total = queue_repo.get_sessions(
        start_time=start_time,
        end_time=end_time,
        limit=limit,
        offset=offset,
    )
    return PaginatedResponse(
        total=total,
        page_size=len(items),
        offset=offset,
        items=items,
    )
