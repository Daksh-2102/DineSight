"""
DineSight AI - Analytics Repository (Module 4: Repositories)
===========================================================
Handles logging and analytical queries for periodic OccupancySnapshots and table utilization.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from sqlalchemy import desc, func
from sqlalchemy.orm import Session

from backend.app.db.models import OccupancySnapshot, RestaurantTable, TableStateEvent


class AnalyticsRepository:
    """Data access repository for OccupancySnapshot and operational analytics."""

    def __init__(self, db: Session):
        self.db = db

    def create_snapshot(
        self,
        total_tables: int,
        occupied_tables: int,
        vacant_tables: int,
        occupancy_percentage: float,
        queue_length: int = 0,
        recorded_at: Optional[datetime] = None,
    ) -> OccupancySnapshot:
        """Create and store a periodic macro-occupancy snapshot."""
        timestamp = recorded_at or datetime.now(timezone.utc)
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)

        snapshot = OccupancySnapshot(
            total_tables=total_tables,
            occupied_tables=occupied_tables,
            vacant_tables=vacant_tables,
            occupancy_percentage=round(float(occupancy_percentage), 1),
            queue_length=max(0, queue_length),
            recorded_at=timestamp,
        )
        self.db.add(snapshot)
        self.db.commit()
        self.db.refresh(snapshot)
        return snapshot

    def get_latest_snapshot(self) -> Optional[OccupancySnapshot]:
        """Retrieve the most recently recorded macro-occupancy snapshot."""
        return (
            self.db.query(OccupancySnapshot)
            .order_by(desc(OccupancySnapshot.recorded_at), desc(OccupancySnapshot.id))
            .first()
        )

    def get_snapshots(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        limit: int = 100,
        offset: int = 0,
    ) -> Tuple[List[OccupancySnapshot], int]:
        """Query historical occupancy snapshots with pagination and time filtering."""
        query = self.db.query(OccupancySnapshot)

        if start_time and hasattr(start_time, "year"):
            query = query.filter(OccupancySnapshot.recorded_at >= start_time)
        if end_time and hasattr(end_time, "year"):
            query = query.filter(OccupancySnapshot.recorded_at <= end_time)

        total_count = query.count()
        items = (
            query.order_by(desc(OccupancySnapshot.recorded_at), desc(OccupancySnapshot.id))
            .offset(offset)
            .limit(limit)
            .all()
        )
        return items, total_count

    def get_table_utilization(self) -> List[Dict[str, Any]]:
        """
        Compute table turnover and utilization summary:
        - Total transitions logged per table
        - Latest recorded state
        - Occupancy rate breakdown
        """
        tables = self.db.query(RestaurantTable).filter(RestaurantTable.is_active == True).all()  # noqa: E712
        utilization_summary = []

        for tbl in tables:
            # Query transition count
            event_count = (
                self.db.query(func.count(TableStateEvent.id))
                .filter(TableStateEvent.table_id == tbl.id)
                .scalar()
                or 0
            )

            # Query latest event
            latest_ev = (
                self.db.query(TableStateEvent)
                .filter(TableStateEvent.table_id == tbl.id)
                .order_by(desc(TableStateEvent.event_timestamp), desc(TableStateEvent.id))
                .first()
            )

            utilization_summary.append({
                "table_id": tbl.id,
                "table_name": tbl.table_name,
                "max_capacity": tbl.max_capacity,
                "total_state_transitions": event_count,
                "latest_state": latest_ev.current_state if latest_ev else "VACANT",
                "last_event_time": latest_ev.event_timestamp if latest_ev else tbl.created_at,
            })

        return utilization_summary
