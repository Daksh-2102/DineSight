"""
DineSight AI - Events API Routes (Module 4: API)
================================================
Endpoints for paginated operational events and customer footfall telemetry.
"""

from datetime import datetime
from typing import Optional
from fastapi import APIRouter, Depends, Query

from backend.app.api.dependencies import get_event_repo, get_live_service
from backend.app.api.session_context import resolve_session_context
from backend.app.repositories.event_repository import EventRepository
from backend.app.schemas.event import (
    FootfallEventRead,
    PaginatedResponse,
    TableStateEventRead,
)
from backend.app.services.live_state_service import LiveStateService

router = APIRouter(prefix="/events", tags=["Events"])


@router.get("", response_model=PaginatedResponse[TableStateEventRead], summary="Get Operational Table Events")
def get_events(
    table_id: Optional[str] = None,
    event_type: Optional[str] = None,
    start_time: Optional[datetime] = None,
    end_time: Optional[datetime] = None,
    session_id: Optional[str] = None,
    limit: int = Query(50, ge=1, le=200, description="Number of events to return"),
    offset: int = Query(0, ge=0, description="Offset for pagination"),
    event_repo: EventRepository = Depends(get_event_repo),
    live_service: LiveStateService = Depends(get_live_service),
):
    """Retrieve historical table state transitions with pagination, session, and event filters."""
    live_svc = live_service if hasattr(live_service, "is_pipeline_active") else None
    ctx = resolve_session_context(
        session_id=session_id,
        live_service=live_svc,
        db=getattr(event_repo, "db", None),
    )
    target_sid = ctx["session_id"]
    safe_limit = limit if isinstance(limit, int) else 50
    safe_offset = offset if isinstance(offset, int) else 0

    if target_sid:
        items, total = event_repo.get_events(
            table_id=table_id,
            event_type=event_type,
            start_time=start_time,
            end_time=end_time,
            limit=safe_limit,
            offset=safe_offset,
            session_id=target_sid,
        )
    else:
        items, total = event_repo.get_events(
            table_id=table_id,
            event_type=event_type,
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


@router.get("/footfall", response_model=PaginatedResponse[FootfallEventRead], summary="Get Footfall Crossings")
def get_footfall_events(
    session_id: Optional[str] = None,
    limit: int = Query(50, ge=1, le=200, description="Items per page"),
    offset: int = Query(0, ge=0, description="Page offset"),
    event_repo: EventRepository = Depends(get_event_repo),
    live_service: LiveStateService = Depends(get_live_service),
):
    """Retrieve historical customer entrance and exit crossing events."""
    live_svc = live_service if hasattr(live_service, "is_pipeline_active") else None
    ctx = resolve_session_context(
        session_id=session_id,
        live_service=live_svc,
        db=getattr(event_repo, "db", None),
    )
    target_sid = ctx["session_id"]

    safe_limit = limit if isinstance(limit, int) else 50
    safe_offset = offset if isinstance(offset, int) else 0
    if not ctx["entrance_supported"]:
        return PaginatedResponse(total=0, page_size=0, offset=safe_offset, items=[])

    if target_sid:
        items, total = event_repo.get_footfall_events(
            limit=safe_limit, offset=safe_offset, session_id=target_sid
        )
    else:
        items, total = event_repo.get_footfall_events(limit=safe_limit, offset=safe_offset)
    return PaginatedResponse(
        total=total,
        page_size=len(items),
        offset=safe_offset,
        items=items,
    )
