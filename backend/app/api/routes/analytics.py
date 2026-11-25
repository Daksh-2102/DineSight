"""
DineSight AI - Analytics API Routes (Module 4: API)
===================================================
Endpoints for operational summaries, longitudinal snapshots, and table utilization.
"""

from datetime import datetime
from typing import Optional
from fastapi import APIRouter, Depends, Query

from backend.app.api.dependencies import (
    get_analytics_repo,
    get_live_service,
    get_queue_repo,
    get_table_repo,
)
from backend.app.repositories.analytics_repository import AnalyticsRepository
from backend.app.repositories.queue_repository import QueueRepository
from backend.app.repositories.table_repository import TableRepository
from backend.app.schemas.analytics import (
    AnalyticsOverviewResponse,
    OccupancySnapshotRead,
    TableUtilizationResponse,
)
from backend.app.schemas.event import PaginatedResponse
from backend.app.services.live_state_service import LiveStateService

router = APIRouter(prefix="/analytics", tags=["Analytics"])


@router.get("/overview", response_model=AnalyticsOverviewResponse, summary="Get Operational Overview")
def get_analytics_overview(
    table_repo: TableRepository = Depends(get_table_repo),
    queue_repo: QueueRepository = Depends(get_queue_repo),
    analytics_repo: AnalyticsRepository = Depends(get_analytics_repo),
    live_service: LiveStateService = Depends(get_live_service),
):
    """
    Return comprehensive operational KPIs:
    - Table occupancy count and percentage
    - Current queue wait count
    - Average completed queue wait duration
    - Net customer footfall
    - Pipeline execution status
    """
    is_live = live_service.is_pipeline_active()
    queue_stats = queue_repo.get_statistics()
    avg_wait = queue_stats.get("avg_waiting_seconds", 0.0)

    if is_live:
        overview = live_service.get_live_overview()
        return AnalyticsOverviewResponse(
            total_tables=overview["total_tables"],
            occupied_tables=overview["occupied_tables"],
            vacant_tables=overview["vacant_tables"],
            occupancy_percentage=overview["occupancy_percentage"],
            current_queue_length=overview["current_queue_length"],
            avg_completed_queue_wait_sec=avg_wait,
            net_in_building=overview["net_in_building"],
            pipeline_status="RUNNING",
        )
    else:
        # Fall back to latest database snapshot
        latest_snap = analytics_repo.get_latest_snapshot()
        active_tbl_count = table_repo.count_active()

        if latest_snap:
            return AnalyticsOverviewResponse(
                total_tables=latest_snap.total_tables,
                occupied_tables=latest_snap.occupied_tables,
                vacant_tables=latest_snap.vacant_tables,
                occupancy_percentage=latest_snap.occupancy_percentage,
                current_queue_length=latest_snap.queue_length,
                avg_completed_queue_wait_sec=avg_wait,
                net_in_building=0,
                pipeline_status="OFFLINE",
            )
        else:
            return AnalyticsOverviewResponse(
                total_tables=active_tbl_count,
                occupied_tables=0,
                vacant_tables=active_tbl_count,
                occupancy_percentage=0.0,
                current_queue_length=0,
                avg_completed_queue_wait_sec=avg_wait,
                net_in_building=0,
                pipeline_status="OFFLINE",
            )


@router.get("/occupancy", response_model=PaginatedResponse[OccupancySnapshotRead], summary="Get Historical Occupancy Snapshots")
def get_occupancy_history(
    start_time: Optional[datetime] = None,
    end_time: Optional[datetime] = None,
    limit: int = Query(100, ge=1, le=500, description="Items per page"),
    offset: int = Query(0, ge=0, description="Page offset"),
    analytics_repo: AnalyticsRepository = Depends(get_analytics_repo),
):
    """Retrieve historical periodic occupancy snapshots for charting and trends."""
    items, total = analytics_repo.get_snapshots(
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


@router.get("/table-utilization", response_model=TableUtilizationResponse, summary="Get Table Utilization Summary")
def get_table_utilization(
    analytics_repo: AnalyticsRepository = Depends(get_analytics_repo),
):
    """Retrieve dining table turnover, transition counts, and latest states."""
    summary = analytics_repo.get_table_utilization()
    return TableUtilizationResponse(tables=summary)
