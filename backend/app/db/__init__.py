"""
DineSight AI - Database Package Exports (Module 4: Database)
============================================================
Exports core database objects, ORM models, session factories, and initialization utilities.
"""

from backend.app.db.base import Base
from backend.app.db.connection import (
    DATABASE_URL,
    SessionLocal,
    engine,
    get_db,
    init_db,
    reset_db,
)
from backend.app.db.models import (
    FootfallEvent,
    OccupancySnapshot,
    QueueSession,
    RestaurantTable,
    TableStateEvent,
)

__all__ = [
    "Base",
    "engine",
    "SessionLocal",
    "DATABASE_URL",
    "get_db",
    "init_db",
    "reset_db",
    "RestaurantTable",
    "TableStateEvent",
    "QueueSession",
    "OccupancySnapshot",
    "FootfallEvent",
]
