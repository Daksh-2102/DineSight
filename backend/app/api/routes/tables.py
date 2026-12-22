"""
DineSight AI - Tables API Routes (Module 4: API)
================================================
Endpoints for dining tables, current table occupancy states, and state transition history.
"""

from datetime import datetime, timezone
import json
import os
from typing import List, Optional
from fastapi import APIRouter, Depends, HTTPException, Query, status

from backend.app.api.dependencies import get_event_repo, get_live_service, get_table_repo
from backend.app.api.session_context import resolve_session_context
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
    session_id: Optional[str] = None,
    table_repo: TableRepository = Depends(get_table_repo),
    live_service: LiveStateService = Depends(get_live_service),
):
    """Retrieve physical dining tables configured for the requested or active camera layout."""
    live_svc = live_service if hasattr(live_service, "is_pipeline_active") else None
    ctx = resolve_session_context(
        session_id=session_id,
        live_service=live_svc,
        db=getattr(table_repo, "db", None),
    )
    if ctx["table_ids"]:
        return table_repo.get_all(active_only=active_only, table_ids=ctx["table_ids"])
    return table_repo.get_all(active_only=active_only)


@router.get("/states", response_model=TableStatesResponse, summary="Get Current State of All Tables")
def get_table_states(
    session_id: Optional[str] = None,
    table_repo: TableRepository = Depends(get_table_repo),
    event_repo: EventRepository = Depends(get_event_repo),
    live_service: LiveStateService = Depends(get_live_service),
):
    """
    Return the current occupancy and dining state for every table.
    Merges in-memory live telemetry if the video pipeline is running for this session,
    otherwise falls back cleanly to the latest recorded SQLite state event in that session.
    """
    live_svc = live_service if hasattr(live_service, "is_pipeline_active") else None
    ctx = resolve_session_context(
        session_id=session_id,
        live_service=live_svc,
        db=getattr(table_repo, "db", None),
    )
    target_sid = ctx["session_id"]
    use_live = ctx["use_live"]

    roi_meta_map = {}
    if ctx.get("roi_config_path") and os.path.exists(ctx["roi_config_path"]):
        try:
            with open(ctx["roi_config_path"], "r", encoding="utf-8") as rf:
                for rt in json.load(rf).get("tables", []):
                    roi_meta_map[rt["id"]] = rt
        except Exception:
            pass

    db_tables = (
        table_repo.get_all(active_only=True, table_ids=ctx["table_ids"])
        if ctx["table_ids"]
        else table_repo.get_all(active_only=True)
    )
    db_by_id = {t.id: t for t in db_tables}
    ordered_ids = ctx["table_ids"] if ctx["table_ids"] else [t.id for t in db_tables]

    live_data = live_svc.get_live_table_states()["tables"] if (use_live and live_svc) else {}

    table_states_list: List[TableLiveState] = []
    occupied_count = 0

    for tid in ordered_ids:
        tbl = db_by_id.get(tid)
        rt_meta = roi_meta_map.get(tid, {})
        tbl_name = rt_meta.get("name") or (tbl.table_name if tbl else tid)
        tbl_cap = int(rt_meta.get("max_capacity") or (tbl.max_capacity if tbl else 4))
        tbl_created = tbl.created_at if tbl else datetime.now(timezone.utc)

        if use_live and tid in live_data:
            t_status = live_data[tid]
            curr_state = t_status.get("state", "VACANT")
            occupants = t_status.get("occupant_count", 0)
            has_tw = t_status.get("tableware_detected", False)
            is_est = bool(t_status.get("is_estimated", False))
            unc_reason = t_status.get("uncertainty_reason")
            occ_dur = float(t_status.get("occupancy_duration_sec", 0.0))
            last_ts = datetime.now(timezone.utc)
        else:
            latest_ev = (
                event_repo.get_latest_event_for_table(tid, session_id=target_sid)
                if target_sid
                else event_repo.get_latest_event_for_table(tid)
            )
            if latest_ev:
                curr_state = latest_ev.current_state
                occupants = latest_ev.occupant_count
                has_tw = latest_ev.tableware_detected
                is_est = curr_state in ("WAITING_FOR_FOOD", "DINING", "UNKNOWN")
                unc_reason = (
                    "Heuristic estimate from tracked posture/tableware cues"
                    if curr_state in ("WAITING_FOR_FOOD", "DINING")
                    else ("Insufficient visibility or ambiguous posture" if curr_state == "UNKNOWN" else None)
                )
                occ_dur = float(getattr(latest_ev, "duration_seconds", 0.0) or 0.0)
                last_ts = latest_ev.event_timestamp
            else:
                curr_state = "VACANT"
                occupants = 0
                has_tw = False
                is_est = False
                unc_reason = None
                occ_dur = 0.0
                last_ts = tbl_created

        if curr_state not in ("VACANT", "NONE", "UNKNOWN"):
            occupied_count += 1

        table_states_list.append(
            TableLiveState(
                table_id=tid,
                table_name=tbl_name,
                max_capacity=tbl_cap,
                current_state=curr_state,
                occupant_count=occupants,
                tableware_detected=has_tw,
                is_estimated=is_est,
                uncertainty_reason=unc_reason,
                occupancy_duration_sec=round(occ_dur, 1),
                last_updated=last_ts,
            )
        )

    total_tbls = len(table_states_list)
    vacant_count = sum(1 for t in table_states_list if t.current_state in ("VACANT", "NONE"))
    return TableStatesResponse(
        is_live=use_live,
        session_id=target_sid,
        total_tables=total_tbls,
        occupied_tables=occupied_count,
        vacant_tables=vacant_count,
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
    session_id: Optional[str] = None,
    limit: int = Query(50, ge=1, le=200, description="Items per page"),
    offset: int = Query(0, ge=0, description="Page offset"),
    table_repo: TableRepository = Depends(get_table_repo),
    event_repo: EventRepository = Depends(get_event_repo),
    live_service: LiveStateService = Depends(get_live_service),
):
    """Retrieve historical state transitions for a specific table."""
    table = table_repo.get_by_id(table_id)
    if not table:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"Table '{table_id}' not found.",
        )

    live_svc = live_service if hasattr(live_service, "is_pipeline_active") else None
    ctx = resolve_session_context(
        session_id=session_id,
        live_service=live_svc,
        db=getattr(event_repo, "db", None),
    )
    target_sid = ctx["session_id"]

    if target_sid:
        events, total = event_repo.get_events(
            table_id=table_id, limit=limit, offset=offset, session_id=target_sid
        )
    else:
        events, total = event_repo.get_events(table_id=table_id, limit=limit, offset=offset)
    return PaginatedResponse(
        total=total,
        page_size=len(events),
        offset=offset,
        items=events,
    )
