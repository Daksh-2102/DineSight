"""
DineSight AI - Analytics Schemas (Module 4: Schemas)
====================================================
Pydantic schemas for macro occupancy snapshots, session-isolated analytics,
utilization %, peak hours, and explicit queue/footfall availability.
"""

from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel, ConfigDict, Field


class OccupancySnapshotRead(BaseModel):
    """Schema for reading periodic macro occupancy snapshots."""
    id: int
    session_id: str = "LEGACY_SESSION"
    total_tables: int
    occupied_tables: int
    vacant_tables: int
    occupancy_percentage: float
    queue_length: int
    recorded_at: datetime

    model_config = ConfigDict(from_attributes=True)


class AnalyticsOverviewResponse(BaseModel):
    """High-level real-time and aggregate operational overview."""
    session_id: Optional[str] = None
    total_tables: int
    occupied_tables: int
    vacant_tables: int
    unknown_tables: int = 0
    occupancy_percentage: float
    estimated_customers: Optional[int] = None
    current_queue_length: Optional[int] = 0
    avg_completed_queue_wait_sec: Optional[float] = 0.0
    net_in_building: Optional[int] = 0
    queue_supported: bool = True
    entrance_supported: bool = True
    queue_unavailable_reason: Optional[str] = None
    entrance_unavailable_reason: Optional[str] = None
    observed_duration_sec: float = 0.0
    overall_utilization_pct: float = 0.0
    avg_occupancy_duration_sec: Optional[float] = None
    completed_occupancy_sessions: int = 0
    incomplete_occupancy_sessions: int = 0
    peak_occupied_tables: int = 0
    pipeline_status: str = Field("OFFLINE", description="'RUNNING', 'PAUSED', 'COMPLETED', or 'OFFLINE'")


class TableUtilizationItem(BaseModel):
    """Utilization, occupancy duration, and turnover metrics for a single table."""
    table_id: str
    table_name: str
    max_capacity: int
    total_state_transitions: int
    completed_occupancy_sessions: int = 0
    incomplete_occupancy_sessions: int = 0
    total_occupied_duration_sec: float = 0.0
    completed_occupied_duration_sec: float = 0.0
    incomplete_occupied_duration_sec: float = 0.0
    avg_occupancy_duration_sec: float = 0.0
    avg_completed_duration_available: bool = False
    utilization_pct: float = 0.0
    first_occupied_at: Optional[datetime] = None
    last_occupied_at: Optional[datetime] = None
    latest_state: str
    last_event_time: Optional[datetime] = None


class TableUtilizationResponse(BaseModel):
    """Response containing utilization across all configured tables for a session."""
    session_id: Optional[str] = None
    observed_duration_sec: float = 0.0
    overall_utilization_pct: float = 0.0
    tables: List[TableUtilizationItem]


class PeakHourBucket(BaseModel):
    """Hourly occupancy and queue rollup bucket."""
    hour: int
    hour_label: str
    avg_occupancy_pct: float
    peak_occupancy_pct: float
    avg_queue_length: float
    sample_count: int


class PeakHoursResponse(BaseModel):
    """Peak dining hours summary response."""
    hours: List[PeakHourBucket]
    peak_hour_label: Optional[str] = None
