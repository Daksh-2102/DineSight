"""
DineSight AI - Table Schemas (Module 4: Schemas)
================================================
Pydantic schemas for physical dining table models and states.
"""

from datetime import datetime
from typing import Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class RestaurantTableBase(BaseModel):
    """Base schema for restaurant dining table."""
    table_name: str = Field(..., description="Human-friendly table name")
    max_capacity: int = Field(2, ge=1, le=20, description="Seat capacity")
    is_active: bool = Field(True, description="Table operational status")


class RestaurantTableCreate(RestaurantTableBase):
    """Schema for registering a new table."""
    id: str = Field(..., min_length=1, max_length=32, description="Unique table ID (e.g. table_1)")


class RestaurantTableRead(RestaurantTableBase):
    """Schema for returning table metadata."""
    id: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class TableLiveState(BaseModel):
    """Live state summary for a dining table."""
    table_id: str
    table_name: str
    max_capacity: int
    current_state: str = Field("VACANT", description="VACANT, OCCUPIED, WAITING_FOR_FOOD, DINING, UNKNOWN")
    occupant_count: int = 0
    tableware_detected: bool = False
    is_estimated: bool = False
    uncertainty_reason: Optional[str] = None
    occupancy_duration_sec: float = 0.0
    last_updated: Optional[datetime] = None


class TableStatesResponse(BaseModel):
    """Response schema for latest table states."""
    is_live: bool = Field(..., description="True if video inference pipeline is currently running")
    session_id: Optional[str] = None
    total_tables: int
    occupied_tables: int
    vacant_tables: int
    tables: List[TableLiveState]
