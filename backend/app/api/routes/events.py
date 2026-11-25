"""
DineSight AI - Events API Routes (Module 4: API)
================================================
Endpoints for paginated operational events and customer footfall telemetry.
"""

from datetime import datetime
from typing import Optional
from fastapi import APIRouter, Depends, Query

from backend.app.api.dependencies import get_event_repo
from backend.app.repositories.event_repository import EventRepository
from backend.app.schemas.event import (
    FootfallEventRead,
    PaginatedResponse,
    TableStateEventRead,
)

router = APIRouter(prefix="/events", tags=["Events"])


@router.get("", response_model=PaginatedResponse[TableStateEventRead], summary="Get Operational Table Events")
def get_events(
    table_id: Optional[str] = None,
    event_type: Optional[str] = None,
    start_time: Optional[datetime] = None,
    end_time: Optional[datetime] = None,
    limit: int = Query(50, ge=1, le=200, description="Number of events to return"),
    offset: int = Query(0, ge=0, description="Offset for pagination"),
    event_repo: EventRepository = Depends(get_event_repo),
):
    """Retrieve historical table state transitions with pagination and filtering."""
    items, total = event_repo.get_events(
        table_id=table_id,
        event_type=event_type,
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


@router.get("/footfall", response_model=PaginatedResponse[FootfallEventRead], summary="Get Footfall Crossings")
def get_footfall_events(
    limit: int = Query(50, ge=1, le=200, description="Items per page"),
    offset: int = Query(0, ge=0, description="Page offset"),
    event_repo: EventRepository = Depends(get_event_repo),
):
    """Retrieve historical customer entrance and exit crossing events."""
    items, total = event_repo.get_footfall_events(limit=limit, offset=offset)
    return PaginatedResponse(
        total=total,
        page_size=len(items),
        offset=offset,
        items=items,
    )
