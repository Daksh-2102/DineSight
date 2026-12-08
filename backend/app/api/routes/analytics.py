"""
DineSight AI - Analytics API Routes (Module 4: API)
===================================================
Endpoints for operational summaries, longitudinal snapshots, and table utilization.
"""

import csv
import io
from datetime import datetime, timedelta, timezone
from typing import Optional
from fastapi import APIRouter, Depends, Query
from fastapi.responses import JSONResponse, StreamingResponse

from backend.app.api.dependencies import (
    get_analytics_repo,
    get_live_service,
    get_queue_repo,
    get_table_repo,
    require_role,
)
from backend.app.api.session_context import resolve_session_context
from backend.app.repositories.analytics_repository import AnalyticsRepository
from backend.app.repositories.queue_repository import QueueRepository
from backend.app.repositories.table_repository import TableRepository
from backend.app.schemas.analytics import (
    AnalyticsOverviewResponse,
    OccupancySnapshotRead,
    PeakHoursResponse,
    TableUtilizationResponse,
)
from backend.app.schemas.event import PaginatedResponse
from backend.app.services.live_state_service import LiveStateService

router = APIRouter(prefix="/analytics", tags=["Analytics"])


@router.get("/overview", response_model=AnalyticsOverviewResponse, summary="Get Operational Overview")
def get_analytics_overview(
    session_id: Optional[str] = None,
    table_repo: TableRepository = Depends(get_table_repo),
    queue_repo: QueueRepository = Depends(get_queue_repo),
    analytics_repo: AnalyticsRepository = Depends(get_analytics_repo),
    live_service: LiveStateService = Depends(get_live_service),
):
    """
    Return integrated current and aggregate operational KPIs for the active or
    requested CCTV session, clearly reporting `Unavailable` capabilities when
    a queue lane or main entrance is absent from the camera view.
    """
    live_svc = live_service if hasattr(live_service, "is_pipeline_active") else None
    db = getattr(analytics_repo, "db", None)
    ctx = resolve_session_context(session_id=session_id, live_service=live_svc, db=db)
    target_sid = ctx["session_id"]
    use_live = ctx["use_live"]
    q_supported = ctx["queue_supported"]
    e_supported = ctx["entrance_supported"]

    avg_wait: Optional[float] = None
    if q_supported:
        queue_stats = (
            queue_repo.get_statistics(session_id=target_sid)
            if target_sid
            else queue_repo.get_statistics()
        )
        avg_wait = float(queue_stats.get("avg_waiting_seconds", 0.0) or 0.0)

    live_elapsed = (
        float(ctx["runtime"].get("video_timestamp_sec", 0.0) or 0.0)
        if use_live
        else None
    )
    agg: dict = {}
    if isinstance(analytics_repo, AnalyticsRepository):
        agg = analytics_repo.get_session_aggregate_kpis(
            session_id=target_sid,
            table_ids=ctx["table_ids"],
            observed_duration_sec=live_elapsed if (live_elapsed and live_elapsed > 0) else None,
        )

    if use_live and live_svc:
        overview = live_svc.get_live_overview()
        return AnalyticsOverviewResponse(
            session_id=target_sid,
            total_tables=overview["total_tables"],
            occupied_tables=overview["occupied_tables"],
            vacant_tables=overview["vacant_tables"],
            unknown_tables=overview.get("unknown_tables", 0),
            occupancy_percentage=overview["occupancy_percentage"],
            estimated_customers=overview.get("estimated_customers"),
            current_queue_length=overview.get("current_queue_length") if q_supported else None,
            avg_completed_queue_wait_sec=avg_wait if q_supported else None,
            net_in_building=overview.get("net_in_building") if e_supported else None,
            queue_supported=q_supported,
            entrance_supported=e_supported,
            queue_unavailable_reason=ctx["queue_unavailable_reason"],
            entrance_unavailable_reason=ctx["entrance_unavailable_reason"],
            observed_duration_sec=agg.get("observed_duration_sec", live_elapsed or 0.0),
            overall_utilization_pct=agg.get("overall_utilization_pct", 0.0),
            avg_occupancy_duration_sec=agg.get("avg_occupancy_duration_sec"),
            completed_occupancy_sessions=agg.get("completed_occupancy_sessions", 0),
            incomplete_occupancy_sessions=agg.get("incomplete_occupancy_sessions", 0),
            peak_occupied_tables=max(
                agg.get("peak_occupied_tables", 0), int(overview.get("occupied_tables", 0))
            ),
            pipeline_status=overview.get("pipeline_status", "RUNNING"),
        )

    latest_snap = (
        analytics_repo.get_latest_snapshot(session_id=target_sid)
        if target_sid
        else analytics_repo.get_latest_snapshot()
    )
    if ctx["table_ids"] and isinstance(table_repo, TableRepository):
        active_tbl_count = len(table_repo.get_all(active_only=True, table_ids=ctx["table_ids"]))
    else:
        active_tbl_count = table_repo.count_active()

    sess_status = (
        ctx["session_row"].status
        if (ctx["session_row"] is not None and ctx["session_row"].status in ("COMPLETED", "STOPPED"))
        else "OFFLINE"
    )

    if latest_snap:
        return AnalyticsOverviewResponse(
            session_id=target_sid,
            total_tables=latest_snap.total_tables,
            occupied_tables=latest_snap.occupied_tables,
            vacant_tables=latest_snap.vacant_tables,
            unknown_tables=max(0, latest_snap.total_tables - latest_snap.occupied_tables - latest_snap.vacant_tables),
            occupancy_percentage=latest_snap.occupancy_percentage,
            estimated_customers=None,
            current_queue_length=latest_snap.queue_length if q_supported else None,
            avg_completed_queue_wait_sec=avg_wait if q_supported else None,
            net_in_building=0 if e_supported else None,
            queue_supported=q_supported,
            entrance_supported=e_supported,
            queue_unavailable_reason=ctx["queue_unavailable_reason"],
            entrance_unavailable_reason=ctx["entrance_unavailable_reason"],
            observed_duration_sec=agg.get("observed_duration_sec", 0.0),
            overall_utilization_pct=agg.get("overall_utilization_pct", 0.0),
            avg_occupancy_duration_sec=agg.get("avg_occupancy_duration_sec"),
            completed_occupancy_sessions=agg.get("completed_occupancy_sessions", 0),
            incomplete_occupancy_sessions=agg.get("incomplete_occupancy_sessions", 0),
            peak_occupied_tables=agg.get("peak_occupied_tables", latest_snap.occupied_tables),
            pipeline_status=sess_status,
        )

    return AnalyticsOverviewResponse(
        session_id=target_sid,
        total_tables=active_tbl_count,
        occupied_tables=0,
        vacant_tables=active_tbl_count,
        unknown_tables=0,
        occupancy_percentage=0.0,
        estimated_customers=None,
        current_queue_length=0 if q_supported else None,
        avg_completed_queue_wait_sec=avg_wait if q_supported else None,
        net_in_building=0 if e_supported else None,
        queue_supported=q_supported,
        entrance_supported=e_supported,
        queue_unavailable_reason=ctx["queue_unavailable_reason"],
        entrance_unavailable_reason=ctx["entrance_unavailable_reason"],
        observed_duration_sec=agg.get("observed_duration_sec", 0.0),
        overall_utilization_pct=agg.get("overall_utilization_pct", 0.0),
        avg_occupancy_duration_sec=agg.get("avg_occupancy_duration_sec"),
        completed_occupancy_sessions=agg.get("completed_occupancy_sessions", 0),
        incomplete_occupancy_sessions=agg.get("incomplete_occupancy_sessions", 0),
        peak_occupied_tables=agg.get("peak_occupied_tables", 0),
        pipeline_status=sess_status,
    )


@router.get("/occupancy", response_model=PaginatedResponse[OccupancySnapshotRead], summary="Get Historical Occupancy Snapshots")
def get_occupancy_history(
    start_time: Optional[datetime] = None,
    end_time: Optional[datetime] = None,
    session_id: Optional[str] = None,
    limit: int = Query(100, ge=1, le=500, description="Items per page"),
    offset: int = Query(0, ge=0, description="Page offset"),
    analytics_repo: AnalyticsRepository = Depends(get_analytics_repo),
    live_service: LiveStateService = Depends(get_live_service),
):
    """Retrieve historical periodic occupancy snapshots for charting and trends."""
    live_svc = live_service if hasattr(live_service, "is_pipeline_active") else None
    ctx = resolve_session_context(
        session_id=session_id,
        live_service=live_svc,
        db=getattr(analytics_repo, "db", None),
    )
    target_sid = ctx["session_id"]

    if target_sid:
        items, total = analytics_repo.get_snapshots(
            start_time=start_time,
            end_time=end_time,
            limit=limit,
            offset=offset,
            session_id=target_sid,
        )
    else:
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
    session_id: Optional[str] = None,
    analytics_repo: AnalyticsRepository = Depends(get_analytics_repo),
    live_service: LiveStateService = Depends(get_live_service),
):
    """Retrieve dining table turnover, occupancy duration, utilization %, and latest states."""
    live_svc = live_service if hasattr(live_service, "is_pipeline_active") else None
    ctx = resolve_session_context(
        session_id=session_id,
        live_service=live_svc,
        db=getattr(analytics_repo, "db", None),
    )
    target_sid = ctx["session_id"]
    live_elapsed = (
        float(ctx["runtime"].get("video_timestamp_sec", 0.0) or 0.0)
        if ctx["use_live"]
        else None
    )

    if isinstance(analytics_repo, AnalyticsRepository):
        summary = analytics_repo.get_table_utilization(
            session_id=target_sid,
            table_ids=ctx["table_ids"],
            observed_duration_sec=live_elapsed if (live_elapsed and live_elapsed > 0) else None,
        )
        agg = analytics_repo.get_session_aggregate_kpis(
            session_id=target_sid,
            table_ids=ctx["table_ids"],
            observed_duration_sec=live_elapsed if (live_elapsed and live_elapsed > 0) else None,
        )
        return TableUtilizationResponse(
            session_id=target_sid,
            observed_duration_sec=agg.get("observed_duration_sec", 0.0),
            overall_utilization_pct=agg.get("overall_utilization_pct", 0.0),
            tables=summary,
        )

    summary = analytics_repo.get_table_utilization()
    return TableUtilizationResponse(tables=summary)


@router.get("/peak-hours", response_model=PeakHoursResponse, summary="Get Peak Dining Hours")
def get_peak_hours(
    start_time: Optional[datetime] = None,
    end_time: Optional[datetime] = None,
    session_id: Optional[str] = None,
    analytics_repo: AnalyticsRepository = Depends(get_analytics_repo),
    live_service: LiveStateService = Depends(get_live_service),
):
    """Aggregate historical occupancy snapshots by hour of day to identify peak hours."""
    live_svc = live_service if hasattr(live_service, "is_pipeline_active") else None
    ctx = resolve_session_context(
        session_id=session_id,
        live_service=live_svc,
        db=getattr(analytics_repo, "db", None),
    )
    target_sid = ctx["session_id"]
    if target_sid:
        buckets = analytics_repo.get_peak_hours(
            start_time=start_time, end_time=end_time, session_id=target_sid
        )
    else:
        buckets = analytics_repo.get_peak_hours(start_time=start_time, end_time=end_time)
    peak_label = None
    if buckets:
        best = max(buckets, key=lambda b: b["avg_occupancy_pct"])
        peak_label = best["hour_label"]
    return PeakHoursResponse(hours=buckets, peak_hour_label=peak_label)


@router.get("/export", summary="Export Periodic Operational Report (Owner / Manager)")
def export_operational_report(
    period: str = Query("daily", pattern="^(daily|weekly|all)$"),
    format: str = Query("csv", pattern="^(csv|json)$"),
    session_id: Optional[str] = None,
    current_user: dict = Depends(require_role("owner", "manager")),
    analytics_repo: AnalyticsRepository = Depends(get_analytics_repo),
    queue_repo: QueueRepository = Depends(get_queue_repo),
    live_service: LiveStateService = Depends(get_live_service),
):
    """
    Generate and download a session-scoped daily/weekly/all-time operational report in CSV or JSON.
    """
    now = datetime.now(timezone.utc)
    start_time: Optional[datetime] = None
    if period == "daily":
        start_time = now - timedelta(days=1)
    elif period == "weekly":
        start_time = now - timedelta(days=7)

    live_svc = live_service if hasattr(live_service, "is_pipeline_active") else None
    ctx = resolve_session_context(
        session_id=session_id,
        live_service=live_svc,
        db=getattr(analytics_repo, "db", None),
    )
    target_sid = ctx["session_id"]
    q_supported = ctx["queue_supported"]
    e_supported = ctx["entrance_supported"]

    if isinstance(analytics_repo, AnalyticsRepository):
        utilization = analytics_repo.get_table_utilization(
            session_id=target_sid, table_ids=ctx["table_ids"]
        )
        agg = analytics_repo.get_session_aggregate_kpis(
            session_id=target_sid, table_ids=ctx["table_ids"]
        )
    else:
        utilization = analytics_repo.get_table_utilization()
        agg = {}

    if target_sid:
        peak_hours = analytics_repo.get_peak_hours(start_time=start_time, session_id=target_sid)
        snapshots, total_snapshots = analytics_repo.get_snapshots(
            start_time=start_time, limit=500, offset=0, session_id=target_sid
        )
        queue_stats = (
            queue_repo.get_statistics(session_id=target_sid)
            if q_supported
            else {"total_completed_sessions": None, "avg_waiting_seconds": None, "max_waiting_seconds": None}
        )
    else:
        peak_hours = analytics_repo.get_peak_hours(start_time=start_time)
        snapshots, total_snapshots = analytics_repo.get_snapshots(
            start_time=start_time, limit=500, offset=0
        )
        queue_stats = queue_repo.get_statistics()

    avg_occ = (
        round(sum(s.occupancy_percentage for s in snapshots) / len(snapshots), 1)
        if snapshots
        else 0.0
    )

    if format == "json":
        return JSONResponse(
            {
                "generated_at": now.isoformat(),
                "generated_by": current_user["username"],
                "session_id": target_sid,
                "period": period,
                "capabilities": {
                    "queue_supported": q_supported,
                    "entrance_supported": e_supported,
                    "queue_unavailable_reason": ctx["queue_unavailable_reason"],
                    "entrance_unavailable_reason": ctx["entrance_unavailable_reason"],
                },
                "summary": {
                    "snapshot_count": total_snapshots,
                    "observed_duration_sec": agg.get("observed_duration_sec", 0.0),
                    "overall_utilization_pct": agg.get("overall_utilization_pct", 0.0),
                    "avg_occupancy_pct": avg_occ,
                    "peak_occupied_tables": agg.get("peak_occupied_tables", 0),
                    "completed_occupancy_sessions": agg.get("completed_occupancy_sessions", 0),
                    "incomplete_occupancy_sessions": agg.get("incomplete_occupancy_sessions", 0),
                    "avg_occupancy_duration_sec": agg.get("avg_occupancy_duration_sec"),
                    "queue_completed_sessions": queue_stats.get("total_completed_sessions") if q_supported else None,
                    "avg_queue_wait_sec": queue_stats.get("avg_waiting_seconds") if q_supported else None,
                    "max_queue_wait_sec": queue_stats.get("max_waiting_seconds") if q_supported else None,
                },
                "peak_hours": peak_hours,
                "table_utilization": [
                    {
                        **t,
                        "first_occupied_at": t["first_occupied_at"].isoformat() if t.get("first_occupied_at") else None,
                        "last_occupied_at": t["last_occupied_at"].isoformat() if t.get("last_occupied_at") else None,
                        "last_event_time": t["last_event_time"].isoformat() if t.get("last_event_time") else None,
                    }
                    for t in utilization
                ],
            }
        )

    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["DineSight AI Operational Report"])
    writer.writerow(["Generated At (UTC)", now.isoformat()])
    writer.writerow(["Generated By", f"{current_user['username']} ({current_user['role']})"])
    writer.writerow(["Session ID", target_sid or "ALL"])
    writer.writerow(["Period", period])
    writer.writerow(["Observed Duration (s)", agg.get("observed_duration_sec", 0.0)])
    writer.writerow(["Overall Table Utilization (%)", agg.get("overall_utilization_pct", 0.0)])
    writer.writerow(["Snapshots Captured", total_snapshots])
    writer.writerow(["Average Snapshot Occupancy (%)", avg_occ])
    writer.writerow(["Peak Occupied Tables", agg.get("peak_occupied_tables", 0)])
    writer.writerow(["Completed Table Turnover Sessions", agg.get("completed_occupancy_sessions", 0)])
    writer.writerow(["Ongoing/Incomplete Table Sessions", agg.get("incomplete_occupancy_sessions", 0)])
    writer.writerow(["Completed Queue Sessions", queue_stats.get("total_completed_sessions") if q_supported else "Unavailable"])
    writer.writerow(["Average Queue Wait (s)", queue_stats.get("avg_waiting_seconds") if q_supported else "Unavailable"])
    writer.writerow(["Entrance Footfall", "Available" if e_supported else "Unavailable"])
    writer.writerow([])
    writer.writerow([
        "Table ID",
        "Table Name",
        "Capacity",
        "Utilization (%)",
        "State Transitions",
        "Completed Sessions",
        "Incomplete Sessions",
        "Total Occupied (s)",
        "Avg Completed Duration (s)",
        "First Occupied",
        "Last Occupied",
        "Latest State",
    ])
    for t in utilization:
        avg_cell = (
            t["avg_occupancy_duration_sec"]
            if t.get("avg_completed_duration_available")
            else "N/A (No completed exit)"
        )
        writer.writerow([
            t["table_id"],
            t["table_name"],
            t["max_capacity"],
            t.get("utilization_pct", 0.0),
            t["total_state_transitions"],
            t["completed_occupancy_sessions"],
            t.get("incomplete_occupancy_sessions", 0),
            t["total_occupied_duration_sec"],
            avg_cell,
            t["first_occupied_at"].isoformat() if t.get("first_occupied_at") else "None",
            t["last_occupied_at"].isoformat() if t.get("last_occupied_at") else "None",
            t["latest_state"],
        ])
    buf.seek(0)
    sid_slug = (target_sid or period).lower()
    filename = f"dinesight_{sid_slug}_{period}_report.csv"
    return StreamingResponse(
        iter([buf.getvalue()]),
        media_type="text/csv",
        headers={"Content-Disposition": f"attachment; filename={filename}"},
    )
