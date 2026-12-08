"""
DineSight AI - Event Repository (Module 4: Repositories)
=======================================================
Handles creation and filtered retrieval of TableStateEvents and FootfallEvents.
"""

from datetime import datetime, timezone
from typing import List, Optional, Tuple
from sqlalchemy import desc
from sqlalchemy.orm import Session

from backend.app.db.models import FootfallEvent, TableStateEvent


class EventRepository:
    """Data access repository for TableStateEvents and FootfallEvents."""

    def __init__(self, db: Session):
        self.db = db

    def create_table_event(
        self,
        table_id: str,
        previous_state: str,
        current_state: str,
        occupant_count: int = 0,
        tableware_detected: bool = False,
        timestamp: Optional[datetime] = None,
        session_id: str = "LEGACY_SESSION",
    ) -> TableStateEvent:
        """
        Record a state transition event for a dining table within an isolated session.
        """
        event_time = timestamp or datetime.now(timezone.utc)
        if event_time.tzinfo is None:
            event_time = event_time.replace(tzinfo=timezone.utc)

        event = TableStateEvent(
            table_id=table_id,
            session_id=session_id or "LEGACY_SESSION",
            previous_state=previous_state,
            current_state=current_state,
            occupant_count=occupant_count,
            tableware_detected=tableware_detected,
            event_timestamp=event_time,
        )
        self.db.add(event)
        self.db.commit()
        self.db.refresh(event)
        return event

    def get_latest_event_for_table(
        self,
        table_id: str,
        session_id: Optional[str] = None,
    ) -> Optional[TableStateEvent]:
        """Retrieve the most recent state transition event for a table (optionally scoped to session)."""
        query = self.db.query(TableStateEvent).filter(TableStateEvent.table_id == table_id)
        if session_id:
            query = query.filter(TableStateEvent.session_id == session_id)
        return query.order_by(desc(TableStateEvent.event_timestamp), desc(TableStateEvent.id)).first()

    def get_events(
        self,
        table_id: Optional[str] = None,
        event_type: Optional[str] = None,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        limit: int = 50,
        offset: int = 0,
        session_id: Optional[str] = None,
    ) -> Tuple[List[TableStateEvent], int]:
        """
        Query table state events with pagination and optional session/table filtering.
        """
        query = self.db.query(TableStateEvent)

        if session_id:
            query = query.filter(TableStateEvent.session_id == session_id)
        if table_id:
            query = query.filter(TableStateEvent.table_id == table_id)
        if event_type:
            query = query.filter(TableStateEvent.current_state == event_type)
        if start_time and hasattr(start_time, "year"):
            query = query.filter(TableStateEvent.event_timestamp >= start_time)
        if end_time and hasattr(end_time, "year"):
            query = query.filter(TableStateEvent.event_timestamp <= end_time)

        total_count = query.count()
        items = (
            query.order_by(desc(TableStateEvent.event_timestamp), desc(TableStateEvent.id))
            .offset(offset)
            .limit(limit)
            .all()
        )
        return items, total_count

    def create_footfall_event(
        self,
        direction: str,
        net_occupants: int = 0,
        timestamp: Optional[datetime] = None,
        session_id: str = "LEGACY_SESSION",
    ) -> FootfallEvent:
        """Record an entrance crossing event ('ENTRY' or 'EXIT') for a session."""
        event_time = timestamp or datetime.now(timezone.utc)
        if event_time.tzinfo is None:
            event_time = event_time.replace(tzinfo=timezone.utc)

        event = FootfallEvent(
            session_id=session_id or "LEGACY_SESSION",
            direction=direction.upper(),
            net_occupants=net_occupants,
            event_timestamp=event_time,
        )
        self.db.add(event)
        self.db.commit()
        self.db.refresh(event)
        return event

    def get_footfall_events(
        self,
        limit: int = 50,
        offset: int = 0,
        session_id: Optional[str] = None,
    ) -> Tuple[List[FootfallEvent], int]:
        """Retrieve paginated footfall crossing events (optionally filtered by session)."""
        query = self.db.query(FootfallEvent)
        if session_id:
            query = query.filter(FootfallEvent.session_id == session_id)
        total_count = query.count()
        items = (
            query.order_by(desc(FootfallEvent.event_timestamp), desc(FootfallEvent.id))
            .offset(offset)
            .limit(limit)
            .all()
        )
        return items, total_count
