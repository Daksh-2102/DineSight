"""
DineSight AI - API Routes Package Exports (Module 4: API)
=========================================================
Exports FastAPI sub-routers for health, tables, events, queue, and analytics.
"""

from backend.app.api.routes.alerts import router as alerts_router
from backend.app.api.routes.analytics import router as analytics_router
from backend.app.api.routes.auth import router as auth_router
from backend.app.api.routes.events import router as events_router
from backend.app.api.routes.health import router as health_router
from backend.app.api.routes.intelligence import router as intelligence_router
from backend.app.api.routes.queue import router as queue_router
from backend.app.api.routes.sessions import router as sessions_router
from backend.app.api.routes.tables import router as tables_router
from backend.app.api.routes.video import router as video_router

__all__ = [
    "alerts_router",
    "analytics_router",
    "auth_router",
    "events_router",
    "health_router",
    "intelligence_router",
    "queue_router",
    "sessions_router",
    "tables_router",
    "video_router",
]
