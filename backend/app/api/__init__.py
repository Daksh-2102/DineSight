"""
DineSight AI - API Package Exports (Module 4: API)
==================================================
Exports API dependency factories and route controllers.
"""

from backend.app.api.dependencies import (
    get_analytics_repo,
    get_event_repo,
    get_live_service,
    get_queue_repo,
    get_table_repo,
)
from backend.app.api.routes import (
    analytics_router,
    events_router,
    health_router,
    queue_router,
    tables_router,
)

__all__ = [
    "get_live_service",
    "get_table_repo",
    "get_event_repo",
    "get_queue_repo",
    "get_analytics_repo",
    "health_router",
    "tables_router",
    "events_router",
    "queue_router",
    "analytics_router",
]
