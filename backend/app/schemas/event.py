"""
DineSight AI - Event Schemas (Module 4: Schemas)
================================================
Pydantic schemas for table state transitions and footfall events.
"""

from datetime import datetime
from typing import Generic, List, Optional, TypeVar
from pydantic import BaseModel, ConfigDict, Field

T = TypeVar("T")


class TableStateEventRead(BaseModel):
    """Schema for reading a table state transition event."""
    id: int
    table_id: str
    previous_state: str
    current_state: str
    occupant_count: int
    tableware_detected: bool
    event_timestamp: datetime

    model_config = ConfigDict(from_attributes=True)


class FootfallEventRead(BaseModel):
    """Schema for reading an entrance footfall event."""
    id: int
    direction: str = Field(..., description="'ENTRY' or 'EXIT'")
    net_occupants: int
    event_timestamp: datetime

    model_config = ConfigDict(from_attributes=True)


class PaginatedResponse(BaseModel, Generic[T]):
    """Generic pagination wrapper for list responses."""
    total: int = Field(..., description="Total items matching filter criteria")
    page_size: int = Field(..., description="Number of items returned in this page")
    offset: int = Field(..., description="Starting offset index")
    items: List[T] = Field(..., description="List of items")
