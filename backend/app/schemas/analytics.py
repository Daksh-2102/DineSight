"""
DineSight AI - Analytics Schemas (Module 4: Schemas)
====================================================
Pydantic schemas for macro occupancy snapshots and analytical overviews.
"""

from datetime import datetime
from typing import List, Optional
from pydantic import BaseModel, ConfigDict, Field


class OccupancySnapshotRead(BaseModel):
    """Schema for reading periodic macro occupancy snapshots."""
    id: int
    total_tables: int
    occupied_tables: int
    vacant_tables: int
    occupancy_percentage: float
    queue_length: int
    recorded_at: datetime

    model_config = ConfigDict(from_attributes=True)


class AnalyticsOverviewResponse(BaseModel):
    """High-level real-time operational overview."""
    total_tables: int
    occupied_tables: int
    vacant_tables: int
    occupancy_percentage: float
    current_queue_length: int
    avg_completed_queue_wait_sec: float
    net_in_building: int
    pipeline_status: str = Field("OFFLINE", description="'RUNNING' or 'OFFLINE'")


class TableUtilizationItem(BaseModel):
    """Utilization and turnover metrics for a single table."""
    table_id: str
    table_name: str
    max_capacity: int
    total_state_transitions: int
    latest_state: str
    last_event_time: Optional[datetime] = None


class TableUtilizationResponse(BaseModel):
    """Response containing utilization across all configured tables."""
    tables: List[TableUtilizationItem]
