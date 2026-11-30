"""
DineSight AI - API Routes Package Exports (Module 4: API)
=========================================================
Exports FastAPI sub-routers for health, tables, events, queue, and analytics.
"""

from backend.app.api.routes.analytics import router as analytics_router
from backend.app.api.routes.events import router as events_router
from backend.app.api.routes.health import router as health_router
from backend.app.api.routes.queue import router as queue_router
from backend.app.api.routes.tables import router as tables_router
from backend.app.api.routes.video import router as video_router

__all__ = [
    "health_router",
    "tables_router",
    "events_router",
    "queue_router",
    "analytics_router",
    "video_router",
]
