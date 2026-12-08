"""
DineSight AI - Operational Alerts & SLA Threshold API Routes
============================================================
Evaluates real-time and persisted restaurant metrics against configurable SLA
thresholds stored in SQLite, and restricts threshold modifications to Owners.
"""

from datetime import datetime, timezone
from typing import List, Optional
from fastapi import APIRouter, Depends
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.app.api.dependencies import (
    get_analytics_repo,
    get_live_service,
    get_table_repo,
    require_role,
)
from backend.app.api.session_context import resolve_session_context
from backend.app.db.connection import get_db
from backend.app.db.models import AlertRuleConfig
from backend.app.repositories.analytics_repository import AnalyticsRepository
from backend.app.repositories.table_repository import TableRepository
from backend.app.services.live_state_service import LiveStateService

router = APIRouter(prefix="/alerts", tags=["Alerts"])


class AlertThresholdSchema(BaseModel):
    high_occupancy_pct: float = Field(80.0, ge=10.0, le=100.0)
    queue_congestion_count: int = Field(3, ge=1, le=50)
    long_wait_sec: float = Field(60.0, ge=5.0, le=3600.0)
    updated_at: Optional[datetime] = None


class ActiveAlertItem(BaseModel):
    id: str
    level: str  # critical | warning | info | success
    code: str
    title: str
    message: str
    metric_value: float
    threshold: float
    timestamp: str


class ActiveAlertsResponse(BaseModel):
    pipeline_status: str
    thresholds: AlertThresholdSchema
    alerts: List[ActiveAlertItem]


def _get_or_create_config(db: Session) -> AlertRuleConfig:
    cfg = db.query(AlertRuleConfig).filter(AlertRuleConfig.id == 1).first()
    if not cfg:
        cfg = AlertRuleConfig(
            id=1,
            high_occupancy_pct=80.0,
            queue_congestion_count=3,
            long_wait_sec=60.0,
        )
        db.add(cfg)
        db.commit()
        db.refresh(cfg)
    return cfg


@router.get("/thresholds", response_model=AlertThresholdSchema, summary="Get Operational Alert Thresholds")
def get_alert_thresholds(db: Session = Depends(get_db)):
    """Retrieve current SLA thresholds governing automated operational alerts."""
    cfg = _get_or_create_config(db)
    return AlertThresholdSchema(
        high_occupancy_pct=cfg.high_occupancy_pct,
        queue_congestion_count=cfg.queue_congestion_count,
        long_wait_sec=cfg.long_wait_sec,
        updated_at=cfg.updated_at,
    )


@router.put("/thresholds", response_model=AlertThresholdSchema, summary="Update Alert Thresholds (Owner Only)")
def update_alert_thresholds(
    payload: AlertThresholdSchema,
    current_user: dict = Depends(require_role("owner")),
    db: Session = Depends(get_db),
):
    """Update persisted SLA thresholds. Restricted to the Owner role."""
    cfg = _get_or_create_config(db)
    cfg.high_occupancy_pct = float(payload.high_occupancy_pct)
    cfg.queue_congestion_count = int(payload.queue_congestion_count)
    cfg.long_wait_sec = float(payload.long_wait_sec)
    cfg.updated_at = datetime.now(timezone.utc)
    db.commit()
    db.refresh(cfg)
    return AlertThresholdSchema(
        high_occupancy_pct=cfg.high_occupancy_pct,
        queue_congestion_count=cfg.queue_congestion_count,
        long_wait_sec=cfg.long_wait_sec,
        updated_at=cfg.updated_at,
    )


@router.get("/active", response_model=ActiveAlertsResponse, summary="Evaluate Active Operational Alerts")
def get_active_alerts(
    session_id: Optional[str] = None,
    db: Session = Depends(get_db),
    table_repo: TableRepository = Depends(get_table_repo),
    analytics_repo: AnalyticsRepository = Depends(get_analytics_repo),
    live_service: LiveStateService = Depends(get_live_service),
):
    """Evaluate live (or session-scoped DB fallback) telemetry against configured SLA thresholds."""
    cfg = _get_or_create_config(db)
    live_svc = live_service if hasattr(live_service, "is_pipeline_active") else None
    ctx = resolve_session_context(session_id=session_id, live_service=live_svc, db=db)
    target_sid = ctx["session_id"]
    use_live = ctx["use_live"]
    q_supported = ctx["queue_supported"]
    alerts: List[ActiveAlertItem] = []

    if use_live and live_svc:
        overview = live_svc.get_live_overview()
        queue_live = live_svc.get_live_queue_metrics() if q_supported else {}
        occ_pct = float(overview.get("occupancy_percentage", 0.0))
        vacant_tables = int(overview.get("vacant_tables", 0))
        queue_len = int(queue_live.get("current_queue_length", 0) or 0) if q_supported else 0
        longest_wait = float(queue_live.get("longest_current_wait_sec", 0.0) or 0.0) if q_supported else 0.0
        pipeline_status = overview.get("pipeline_status", "RUNNING")
    else:
        latest_snap = (
            analytics_repo.get_latest_snapshot(session_id=target_sid)
            if target_sid
            else analytics_repo.get_latest_snapshot()
        )
        occ_pct = float(latest_snap.occupancy_percentage) if latest_snap else 0.0
        vacant_tables = int(latest_snap.vacant_tables) if latest_snap else table_repo.count_active()
        queue_len = int(latest_snap.queue_length) if (latest_snap and q_supported) else 0
        longest_wait = 0.0
        pipeline_status = "OFFLINE"

        alerts.append(
            ActiveAlertItem(
                id="pipeline-offline",
                level="info",
                code="PIPELINE_OFFLINE",
                title="Vision Pipeline Offline",
                message=(
                    f"Video inference is stopped. Showing saved SQLite telemetry for session '{target_sid}'."
                    if target_sid
                    else "Computer vision video inference is currently stopped. Showing latest saved SQLite telemetry."
                ),
                metric_value=0.0,
                threshold=1.0,
                timestamp="Active Now",
            )
        )

    if occ_pct >= cfg.high_occupancy_pct:
        alerts.append(
            ActiveAlertItem(
                id="high-occupancy",
                level="warning",
                code="HIGH_OCCUPANCY",
                title=f"High Dining Occupancy (>= {cfg.high_occupancy_pct:.0f}%)",
                message=f"Dining room is at {occ_pct:.1f}% occupancy with {vacant_tables} vacant table(s) remaining.",
                metric_value=occ_pct,
                threshold=cfg.high_occupancy_pct,
                timestamp="Immediate Attention",
            )
        )

    if q_supported and queue_len >= cfg.queue_congestion_count:
        alerts.append(
            ActiveAlertItem(
                id="queue-congestion",
                level="warning",
                code="QUEUE_CONGESTION",
                title=f"Queue Congestion (>= {cfg.queue_congestion_count} waiting)",
                message=f"{queue_len} patron(s) waiting in queue zone. Consider opening an auxiliary counter.",
                metric_value=float(queue_len),
                threshold=float(cfg.queue_congestion_count),
                timestamp="Immediate Attention",
            )
        )

    if q_supported and longest_wait >= cfg.long_wait_sec:
        alerts.append(
            ActiveAlertItem(
                id="long-wait",
                level="critical",
                code="LONG_QUEUE_WAIT",
                title=f"Prolonged Customer Wait (>= {cfg.long_wait_sec:.0f}s)",
                message=f"Longest waiting customer has waited {longest_wait:.1f}s in the service queue.",
                metric_value=longest_wait,
                threshold=cfg.long_wait_sec,
                timestamp="Critical SLA",
            )
        )

    if not alerts:
        alerts.append(
            ActiveAlertItem(
                id="all-clear",
                level="success",
                code="NOMINAL",
                title="All Operational Parameters Normal",
                message="Dining room occupancy and service queue wait times are within SLA thresholds.",
                metric_value=occ_pct,
                threshold=cfg.high_occupancy_pct,
                timestamp="Nominal State",
            )
        )

    return ActiveAlertsResponse(
        pipeline_status=pipeline_status,
        thresholds=AlertThresholdSchema(
            high_occupancy_pct=cfg.high_occupancy_pct,
            queue_congestion_count=cfg.queue_congestion_count,
            long_wait_sec=cfg.long_wait_sec,
            updated_at=cfg.updated_at,
        ),
        alerts=alerts,
    )
