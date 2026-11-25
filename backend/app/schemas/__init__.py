"""
DineSight AI - Schemas Package Exports (Module 4: Schemas)
==========================================================
Exports Pydantic request and response models.
"""

from backend.app.schemas.analytics import (
    AnalyticsOverviewResponse,
    OccupancySnapshotRead,
    TableUtilizationItem,
    TableUtilizationResponse,
)
from backend.app.schemas.event import (
    FootfallEventRead,
    PaginatedResponse,
    TableStateEventRead,
)
from backend.app.schemas.queue import (
    ActiveWaiter,
    QueueCurrentResponse,
    QueueSessionRead,
    QueueStatisticsResponse,
)
from backend.app.schemas.table import (
    RestaurantTableBase,
    RestaurantTableCreate,
    RestaurantTableRead,
    TableLiveState,
    TableStatesResponse,
)

__all__ = [
    "RestaurantTableBase",
    "RestaurantTableCreate",
    "RestaurantTableRead",
    "TableLiveState",
    "TableStatesResponse",
    "TableStateEventRead",
    "FootfallEventRead",
    "PaginatedResponse",
    "QueueSessionRead",
    "ActiveWaiter",
    "QueueCurrentResponse",
    "QueueStatisticsResponse",
    "OccupancySnapshotRead",
    "AnalyticsOverviewResponse",
    "TableUtilizationItem",
    "TableUtilizationResponse",
]
