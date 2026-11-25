"""
DineSight AI - Tables API Routes (Module 4: API)
================================================
Endpoints for dining tables, current table occupancy states, and state transition history.
"""

from datetime import datetime, timezone
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status

from backend.app.api.dependencies import get_event_repo, get_live_service, get_table_repo
from backend.app.repositories.event_repository import EventRepository
from backend.app.repositories.table_repository import TableRepository
from backend.app.schemas.event import PaginatedResponse, TableStateEventRead
from backend.app.schemas.table import (
    RestaurantTableRead,
    TableLiveState,
    TableStatesResponse,
)
from backend.app.services.live_state_service import LiveStateService

router = APIRouter(prefix="/tables", tags=["Tables"])


@router.get("", response_model=List[RestaurantTableRead], summary="Get All Configured Tables")
def get_tables(
    active_only: bool = Query(True, description="Filter for active tables only"),
    table_repo: TableRepository = Depends(get_table_repo),
):
    """Retrieve all physical dining tables configured in the restaurant layout."""
    return table_repo.get_all(active_only=active_only)


@router.get("/states", response_model=TableStatesResponse, summary="Get Current State of All Tables")
def get_table_states(
    table_repo: TableRepository = Depends(get_table_repo),
    event_repo: EventRepository = Depends(get_event_repo),
    live_service: LiveStateService = Depends(get_live_service),
):
    """
    Return the current occupancy and dining state for every table.
    Merges in-memory live telemetry if the video pipeline is running,
    otherwise falls back cleanly to the latest recorded SQLite state event.
    """
    tables = table_repo.get_all(active_only=True)
    is_live = live_service.is_pipeline_active()
    live_data = live_service.get_live_table_states()["tables"] if is_live else {}

    table_states_list: List[TableLiveState] = []
    occupied_count = 0

    for tbl in tables:
        if is_live and tbl.id in live_data:
            # Sourced from active video processing loop
            t_status = live_data[tbl.id]
            curr_state = t_status.get("state", "VACANT")
            occupants = t_status.get("occupant_count", 0)
            has_tw = t_status.get("tableware_detected", False)
            last_ts = datetime.now(timezone.utc)
        else:
            # Sourced from database event log
            latest_ev = event_repo.get_latest_event_for_table(tbl.id)
            if latest_ev:
                curr_state = latest_ev.current_state
                occupants = latest_ev.occupant_count
                has_tw = latest_ev.tableware_detected
                last_ts = latest_ev.event_timestamp
            else:
                curr_state = "VACANT"
                occupants = 0
                has_tw = False
                last_ts = tbl.created_at

        if curr_state not in ("VACANT", "NONE"):
            occupied_count += 1

        table_states_list.append(
            TableLiveState(
                table_id=tbl.id,
                table_name=tbl.table_name,
                max_capacity=tbl.max_capacity,
                current_state=curr_state,
                occupant_count=occupants,
                tableware_detected=has_tw,
                last_updated=last_ts,
            )
        )

    total_tbls = len(tables)
    return TableStatesResponse(
        is_live=is_live,
        total_tables=total_tbls,
        occupied_tables=occupied_count,
        vacant_tables=max(0, total_tbls - occupied_count),
        tables=table_states_list,
    )


@router.get("/{table_id}", response_model=RestaurantTableRead, summary="Get Table by ID")
def get_table(
    table_id: str,
    table_repo: TableRepository = Depends(get_table_repo),
):
    """Retrieve metadata for a specific dining table."""
    table = table_repo.get_by_id(table_id)
    if not table:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Table '{table_id}' not found.",
        )
    return table


@router.get("/{table_id}/history", response_model=PaginatedResponse[TableStateEventRead], summary="Get Table Event History")
def get_table_history(
    table_id: str,
    limit: int = Query(50, ge=1, le=200, description="Items per page"),
    offset: int = Query(0, ge=0, description="Page offset"),
    table_repo: TableRepository = Depends(get_table_repo),
    event_repo: EventRepository = Depends(get_event_repo),
):
    """Retrieve historical state transitions for a specific table."""
    table = table_repo.get_by_id(table_id)
    if not table:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Table '{table_id}' not found.",
        )

    events, total = event_repo.get_events(table_id=table_id, limit=limit, offset=offset)
    return PaginatedResponse(
        total=total,
        page_size=len(events),
        offset=offset,
        items=events,
    )
