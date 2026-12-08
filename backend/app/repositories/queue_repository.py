"""
DineSight AI - Queue Repository (Module 4: Repositories)
=======================================================
Handles logging and analytical aggregations for completed anonymous QueueSessions.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from sqlalchemy import desc, func
from sqlalchemy.orm import Session

from backend.app.db.models import QueueSession


class QueueRepository:
    """Data access repository for QueueSession entities."""

    def __init__(self, db: Session):
        self.db = db

    def create_session(
        self,
        entered_at: datetime,
        exited_at: datetime,
        waiting_duration_seconds: float,
        session_id: str = "LEGACY_SESSION",
    ) -> QueueSession:
        """
        Persist a completed queue waiting session scoped to an isolated video session.
        """
        if entered_at.tzinfo is None:
            entered_at = entered_at.replace(tzinfo=timezone.utc)
        if exited_at.tzinfo is None:
            exited_at = exited_at.replace(tzinfo=timezone.utc)

        duration = max(0.0, float(waiting_duration_seconds))
        session = QueueSession(
            session_id=session_id or "LEGACY_SESSION",
            entered_at=entered_at,
            exited_at=exited_at,
            waiting_duration_seconds=round(duration, 2),
            created_at=datetime.now(timezone.utc),
        )
        self.db.add(session)
        self.db.commit()
        self.db.refresh(session)
        return session

    def get_sessions(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        limit: int = 50,
        offset: int = 0,
        session_id: Optional[str] = None,
    ) -> Tuple[List[QueueSession], int]:
        """Query historical completed queue sessions with pagination and optional session filter."""
        query = self.db.query(QueueSession)

        if session_id:
            query = query.filter(QueueSession.session_id == session_id)
        if start_time and hasattr(start_time, "year"):
            query = query.filter(QueueSession.exited_at >= start_time)
        if end_time and hasattr(end_time, "year"):
            query = query.filter(QueueSession.exited_at <= end_time)

        total_count = query.count()
        items = (
            query.order_by(desc(QueueSession.exited_at), desc(QueueSession.id))
            .offset(offset)
            .limit(limit)
            .all()
        )
        return items, total_count

    def get_statistics(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        session_id: Optional[str] = None,
    ) -> Dict[str, Any]:
        """
        Calculate aggregate wait time statistics for completed queue sessions.
        """
        query = self.db.query(
            func.count(QueueSession.id).label("count"),
            func.avg(QueueSession.waiting_duration_seconds).label("avg_duration"),
            func.min(QueueSession.waiting_duration_seconds).label("min_duration"),
            func.max(QueueSession.waiting_duration_seconds).label("max_duration"),
        )

        if session_id:
            query = query.filter(QueueSession.session_id == session_id)
        if start_time and hasattr(start_time, "year"):
            query = query.filter(QueueSession.exited_at >= start_time)
        if end_time and hasattr(end_time, "year"):
            query = query.filter(QueueSession.exited_at <= end_time)

        row = query.first()

        count = row.count if row and row.count is not None else 0
        avg_wait = float(row.avg_duration) if row and row.avg_duration is not None else 0.0
        min_wait = float(row.min_duration) if row and row.min_duration is not None else 0.0
        max_wait = float(row.max_duration) if row and row.max_duration is not None else 0.0

        return {
            "total_completed_sessions": count,
            "avg_waiting_seconds": round(avg_wait, 1),
            "min_waiting_seconds": round(min_wait, 1),
            "max_waiting_seconds": round(max_wait, 1),
        }
