"""
DineSight AI - API Dependency Injection (Module 4: API)
========================================================
Provides dependency factories for database sessions, repositories, and live state service.
"""

from typing import Generator
from fastapi import Depends
from sqlalchemy.orm import Session

from backend.app.db.connection import get_db
from backend.app.repositories.analytics_repository import AnalyticsRepository
from backend.app.repositories.event_repository import EventRepository
from backend.app.repositories.queue_repository import QueueRepository
from backend.app.repositories.table_repository import TableRepository
from backend.app.services.live_state_service import LiveStateService


def get_live_service() -> LiveStateService:
    """Return shared singleton LiveStateService instance."""
    return LiveStateService()


def get_table_repo(db: Session = Depends(get_db)) -> TableRepository:
    """Provide TableRepository dependency."""
    return TableRepository(db)


def get_event_repo(db: Session = Depends(get_db)) -> EventRepository:
    """Provide EventRepository dependency."""
    return EventRepository(db)


def get_queue_repo(db: Session = Depends(get_db)) -> QueueRepository:
    """Provide QueueRepository dependency."""
    return QueueRepository(db)


def get_analytics_repo(db: Session = Depends(get_db)) -> AnalyticsRepository:
    """Provide AnalyticsRepository dependency."""
    return AnalyticsRepository(db)
