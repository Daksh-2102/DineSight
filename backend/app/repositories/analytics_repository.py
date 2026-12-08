"""
DineSight AI - Analytics Repository (Module 4: Repositories)
===========================================================
Handles logging and mathematical analytical queries for isolated OccupancySnapshots,
table utilization %, completed vs. incomplete occupancy durations, turnover, and peak hours.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional, Tuple
from sqlalchemy import desc
from sqlalchemy.orm import Session

from backend.app.db.models import (
    OccupancySnapshot,
    RestaurantTable,
    TableStateEvent,
    VideoProcessingSession,
)

OCCUPIED_STATES = ("OCCUPIED", "WAITING_FOR_FOOD", "DINING")


class AnalyticsRepository:
    """Data access repository for OccupancySnapshot and mathematical operational analytics."""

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
        session_id: str = "LEGACY_SESSION",
    ) -> OccupancySnapshot:
        """Create and store a periodic macro-occupancy snapshot for a test session."""
        timestamp = recorded_at or datetime.now(timezone.utc)
        if timestamp.tzinfo is None:
            timestamp = timestamp.replace(tzinfo=timezone.utc)

        snapshot = OccupancySnapshot(
            session_id=session_id or "LEGACY_SESSION",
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

    def get_latest_snapshot(self, session_id: Optional[str] = None) -> Optional[OccupancySnapshot]:
        """Retrieve the most recently recorded macro-occupancy snapshot."""
        query = self.db.query(OccupancySnapshot)
        if session_id:
            query = query.filter(OccupancySnapshot.session_id == session_id)
        return query.order_by(desc(OccupancySnapshot.recorded_at), desc(OccupancySnapshot.id)).first()

    def get_snapshots(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        limit: int = 100,
        offset: int = 0,
        session_id: Optional[str] = None,
    ) -> Tuple[List[OccupancySnapshot], int]:
        """Query historical occupancy snapshots with pagination, time, and session filtering."""
        query = self.db.query(OccupancySnapshot)

        if session_id:
            query = query.filter(OccupancySnapshot.session_id == session_id)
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

    def _resolve_observed_window(
        self,
        session_id: Optional[str],
        explicit_duration_sec: Optional[float] = None,
    ) -> Tuple[Optional[datetime], Optional[datetime], float]:
        """Determine observed session end timestamp and total observable video duration."""
        if session_id:
            sess = (
                self.db.query(VideoProcessingSession)
                .filter(VideoProcessingSession.session_id == session_id)
                .first()
            )
            snap_q = self.db.query(OccupancySnapshot).filter(OccupancySnapshot.session_id == session_id)
            first_snap = snap_q.order_by(OccupancySnapshot.recorded_at.asc()).first()
            last_snap = snap_q.order_by(OccupancySnapshot.recorded_at.desc()).first()

            first_ts = first_snap.recorded_at if first_snap else (sess.started_at if sess else None)
            last_ts = last_snap.recorded_at if last_snap else None

            if explicit_duration_sec and explicit_duration_sec > 0:
                return first_ts, last_ts, float(explicit_duration_sec)
            if sess and sess.processed_duration_seconds and sess.processed_duration_seconds > 0:
                return first_ts, last_ts, float(sess.processed_duration_seconds)
            if first_ts and last_ts:
                span = max(0.0, (last_ts - first_ts).total_seconds())
                return first_ts, last_ts, span
        return None, None, float(explicit_duration_sec or 0.0)

    def get_table_utilization(
        self,
        session_id: Optional[str] = None,
        table_ids: Optional[List[str]] = None,
        observed_duration_sec: Optional[float] = None,
    ) -> List[Dict[str, Any]]:
        """
        Compute verified table utilization, completed turnover, and occupancy duration:
        - Table Utilization (%) = (Occupied Time excluding UNKNOWN / Total Observed Duration) * 100
        - Average Occupancy Duration = Completed Occupied Duration / Completed Sessions
        - Ongoing (incomplete) sessions are reported separately rather than merged into averages.
        """
        tbl_query = self.db.query(RestaurantTable).filter(RestaurantTable.is_active == True)  # noqa: E712
        if table_ids:
            tbl_query = tbl_query.filter(RestaurantTable.id.in_(table_ids))
        tables = tbl_query.order_by(RestaurantTable.id.asc()).all()

        _, window_end_ts, resolved_dur_sec = self._resolve_observed_window(
            session_id=session_id,
            explicit_duration_sec=observed_duration_sec,
        )

        # Fallback observation end if no snapshots exist
        if window_end_ts is None:
            ev_q = self.db.query(TableStateEvent)
            if session_id:
                ev_q = ev_q.filter(TableStateEvent.session_id == session_id)
            latest_global_ev = ev_q.order_by(desc(TableStateEvent.event_timestamp)).first()
            window_end_ts = latest_global_ev.event_timestamp if latest_global_ev else None

        utilization_summary: List[Dict[str, Any]] = []

        for tbl in tables:
            ev_query = self.db.query(TableStateEvent).filter(TableStateEvent.table_id == tbl.id)
            if session_id:
                ev_query = ev_query.filter(TableStateEvent.session_id == session_id)
            events = ev_query.order_by(TableStateEvent.event_timestamp.asc(), TableStateEvent.id.asc()).all()

            event_count = len(events)
            latest_ev = events[-1] if events else None

            completed_durations: List[float] = []
            incomplete_duration_sec = 0.0
            session_start: Optional[datetime] = None
            first_occupied_at: Optional[datetime] = None
            last_occupied_at: Optional[datetime] = None

            for ev in events:
                st = (ev.current_state or "").upper()
                if st in OCCUPIED_STATES:
                    if first_occupied_at is None:
                        first_occupied_at = ev.event_timestamp
                    last_occupied_at = ev.event_timestamp
                    if session_start is None:
                        session_start = ev.event_timestamp
                elif st in ("VACANT", "UNKNOWN") and session_start is not None:
                    # UNKNOWN intervals are NOT counted as occupied!
                    delta = max(0.0, (ev.event_timestamp - session_start).total_seconds())
                    if st == "VACANT":
                        completed_durations.append(delta)
                    else:
                        # Ended in UNKNOWN before clean vacant exit -> record occupied span as incomplete
                        incomplete_duration_sec += delta
                    session_start = None

            incomplete_sessions = 0
            if session_start is not None:
                incomplete_sessions = 1
                if window_end_ts and window_end_ts >= session_start:
                    incomplete_duration_sec += (window_end_ts - session_start).total_seconds()
                if last_occupied_at is None or (window_end_ts and window_end_ts > last_occupied_at):
                    last_occupied_at = window_end_ts or session_start

            completed_total_sec = round(sum(completed_durations), 1)
            incomplete_duration_sec = round(incomplete_duration_sec, 1)
            total_occupied_sec = round(completed_total_sec + incomplete_duration_sec, 1)

            avg_completed_sec = (
                round(sum(completed_durations) / len(completed_durations), 1)
                if completed_durations
                else None
            )

            util_pct = (
                round(min(100.0, (total_occupied_sec / resolved_dur_sec) * 100.0), 1)
                if resolved_dur_sec > 0
                else 0.0
            )

            utilization_summary.append({
                "table_id": tbl.id,
                "table_name": tbl.table_name,
                "max_capacity": tbl.max_capacity,
                "total_state_transitions": event_count,
                "completed_occupancy_sessions": len(completed_durations),
                "incomplete_occupancy_sessions": incomplete_sessions,
                "total_occupied_duration_sec": total_occupied_sec,
                "completed_occupied_duration_sec": completed_total_sec,
                "incomplete_occupied_duration_sec": incomplete_duration_sec,
                "avg_occupancy_duration_sec": avg_completed_sec if avg_completed_sec is not None else 0.0,
                "avg_completed_duration_available": avg_completed_sec is not None,
                "utilization_pct": util_pct,
                "first_occupied_at": first_occupied_at,
                "last_occupied_at": last_occupied_at,
                "latest_state": latest_ev.current_state if latest_ev else "VACANT",
                "last_event_time": latest_ev.event_timestamp if latest_ev else tbl.created_at,
            })

        return utilization_summary

    def get_session_aggregate_kpis(
        self,
        session_id: Optional[str] = None,
        table_ids: Optional[List[str]] = None,
        observed_duration_sec: Optional[float] = None,
    ) -> Dict[str, Any]:
        """Compute mathematically consistent restaurant-wide utilization & duration aggregates."""
        _, _, resolved_dur_sec = self._resolve_observed_window(session_id, observed_duration_sec)
        per_table = self.get_table_utilization(
            session_id=session_id,
            table_ids=table_ids,
            observed_duration_sec=resolved_dur_sec,
        )
        total_tbls = len(per_table)
        sum_occupied_sec = sum(t["total_occupied_duration_sec"] for t in per_table)
        sum_observable_sec = resolved_dur_sec * total_tbls

        overall_util_pct = (
            round(min(100.0, (sum_occupied_sec / sum_observable_sec) * 100.0), 1)
            if sum_observable_sec > 0
            else 0.0
        )

        completed_cnt = sum(t["completed_occupancy_sessions"] for t in per_table)
        completed_dur_sum = sum(t["completed_occupied_duration_sec"] for t in per_table)
        incomplete_cnt = sum(t["incomplete_occupancy_sessions"] for t in per_table)
        avg_completed_dur = (
            round(completed_dur_sum / completed_cnt, 1) if completed_cnt > 0 else None
        )

        # Peak simultaneous occupied tables from snapshots
        snap_q = self.db.query(OccupancySnapshot)
        if session_id:
            snap_q = snap_q.filter(OccupancySnapshot.session_id == session_id)
        snaps = snap_q.all()
        peak_occupied = max((s.occupied_tables for s in snaps), default=0)

        return {
            "observed_duration_sec": round(resolved_dur_sec, 1),
            "overall_utilization_pct": overall_util_pct,
            "avg_occupancy_duration_sec": avg_completed_dur,
            "completed_occupancy_sessions": completed_cnt,
            "incomplete_occupancy_sessions": incomplete_cnt,
            "peak_occupied_tables": peak_occupied,
            "total_tables": total_tbls,
        }

    def get_peak_hours(
        self,
        start_time: Optional[datetime] = None,
        end_time: Optional[datetime] = None,
        session_id: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """
        Aggregate OccupancySnapshots by UTC hour of day (0..23) to identify peak dining periods.
        """
        query = self.db.query(OccupancySnapshot)
        if session_id:
            query = query.filter(OccupancySnapshot.session_id == session_id)
        if start_time and hasattr(start_time, "year"):
            query = query.filter(OccupancySnapshot.recorded_at >= start_time)
        if end_time and hasattr(end_time, "year"):
            query = query.filter(OccupancySnapshot.recorded_at <= end_time)

        snapshots = query.all()
        buckets: Dict[int, Dict[str, Any]] = {}
        for snap in snapshots:
            hr = snap.recorded_at.hour
            b = buckets.setdefault(
                hr,
                {"hour": hr, "occ_sum": 0.0, "max_occ": 0.0, "queue_sum": 0, "count": 0},
            )
            b["occ_sum"] += float(snap.occupancy_percentage)
            b["max_occ"] = max(b["max_occ"], float(snap.occupancy_percentage))
            b["queue_sum"] += int(snap.queue_length)
            b["count"] += 1

        results: List[Dict[str, Any]] = []
        for hr in sorted(buckets.keys()):
            b = buckets[hr]
            cnt = max(1, b["count"])
            results.append({
                "hour": hr,
                "hour_label": f"{hr:02d}:00",
                "avg_occupancy_pct": round(b["occ_sum"] / cnt, 1),
                "peak_occupancy_pct": round(b["max_occ"], 1),
                "avg_queue_length": round(b["queue_sum"] / cnt, 2),
                "sample_count": b["count"],
            })
        return results
