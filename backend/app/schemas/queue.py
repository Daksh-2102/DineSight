"""
DineSight AI - Queue Schemas (Module 4: Schemas)
================================================
Pydantic schemas for queue waiting sessions and live queue status.
"""

from datetime import datetime
from typing import Any, Dict, List, Optional
from pydantic import BaseModel, ConfigDict, Field


class QueueSessionRead(BaseModel):
    """Schema for reading completed anonymous queue waiting sessions."""
    id: int
    entered_at: datetime
    exited_at: datetime
    waiting_duration_seconds: float
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class ActiveWaiter(BaseModel):
    """Information on an actively waiting patron in memory."""
    track_id: int
    elapsed_sec: float
    confirmed: bool
    zone: str = "queue"


class QueueCurrentResponse(BaseModel):
    """Schema for live in-memory queue status."""
    is_live: bool = Field(..., description="True if video inference pipeline is active")
    current_queue_length: int = Field(0, description="Number of patrons waiting in line")
    counter_count: int = Field(0, description="Number of patrons at service counter")
    total_waiting_count: int = 0
    longest_current_wait_sec: float = 0.0
    current_service_time_sec: float = 0.0
    active_waiters: List[ActiveWaiter] = []
    message: Optional[str] = None


class QueueStatisticsResponse(BaseModel):
    """Schema for aggregate queue waiting duration statistics."""
    total_completed_sessions: int
    avg_waiting_seconds: float
    min_waiting_seconds: float
    max_waiting_seconds: float
