"""
DineSight AI - Pipeline Event Adapter (Module 4: Services)
==========================================================
Bridges Phase 3 Computer Vision components (TableStateEngine, QueueMonitor,
EntranceMonitor) directly into the SQLite database layer with test-session isolation.
"""

from datetime import datetime, timedelta, timezone
import time
from typing import Any, Dict, List, Optional
from sqlalchemy.orm import Session

from backend.app.repositories.analytics_repository import AnalyticsRepository
from backend.app.repositories.event_repository import EventRepository
from backend.app.repositories.queue_repository import QueueRepository
from backend.app.repositories.table_repository import TableRepository
from backend.app.services.live_state_service import LiveStateService


class PipelineEventAdapter:
    """
    Event logging adapter connecting Phase 3 in-memory telemetry
    to SQLite persistent storage within an isolated `session_id`.
    """

    def __init__(
        self,
        db: Session,
        snapshot_interval_sec: float = 10.0,
        live_service: Optional[LiveStateService] = None,
        session_id: str = "LEGACY_SESSION",
        queue_supported: bool = True,
        entrance_supported: bool = True,
        base_timestamp_utc: Optional[datetime] = None,
    ):
        self.db = db
        self.snapshot_interval_sec = snapshot_interval_sec
        self.live_service = live_service or LiveStateService()
        self.session_id = session_id or "LEGACY_SESSION"
        self.queue_supported = queue_supported
        self.entrance_supported = entrance_supported
        self._base_timestamp_utc = base_timestamp_utc

        # Repositories
        self.table_repo = TableRepository(db)
        self.event_repo = EventRepository(db)
        self.queue_repo = QueueRepository(db)
        self.analytics_repo = AnalyticsRepository(db)

        # Internal state tracking to prevent duplicate writes
        self._last_states: Dict[str, str] = {}
        self._last_tableware: Dict[str, bool] = {}
        self._processed_queue_sessions_count: int = 0
        self._last_entries: int = 0
        self._last_exits: int = 0
        self._last_snapshot_wall_time: float = 0.0
        self._last_snapshot_video_sec: Optional[float] = None

    def seed_tables_if_needed(self, config_path: str = "config/rois.json") -> None:
        """Sync tables in SQLite from the active ROI config (non-destructive upsert)."""
        try:
            self.table_repo.seed_from_config(config_path)
        except Exception as e:
            print(f"[PipelineEventAdapter] Warning: Auto-seed skipped: {e}")

    def process_telemetry(
        self,
        table_statuses: Dict[str, Dict[str, Any]],
        queue_metrics: Optional[Dict[str, Any]] = None,
        entrance_metrics: Optional[Dict[str, Any]] = None,
        completed_queue_sessions: Optional[List[Any]] = None,
        now_sec: Optional[float] = None,
        current_fps: float = 0.0,
        timestamp_override: Optional[datetime] = None,
        active_customers: Optional[int] = None,
    ) -> Dict[str, int]:
        """
        Process a telemetry frame payload into SQLite under `self.session_id`
        and update `LiveStateService`.
        """
        if timestamp_override is not None:
            now_dt = timestamp_override
        elif self._base_timestamp_utc is not None and now_sec is not None:
            now_dt = self._base_timestamp_utc + timedelta(seconds=float(now_sec))
        else:
            now_dt = datetime.now(timezone.utc)

        now_wall = time.time()
        counts = {
            "table_events_logged": 0,
            "queue_sessions_logged": 0,
            "snapshots_logged": 0,
            "footfall_events_logged": 0,
        }

        # -----------------------------------------------------------------
        # 1. Update In-Memory Live State Service
        # -----------------------------------------------------------------
        self.live_service.update_live_telemetry(
            table_statuses=table_statuses,
            queue_metrics=queue_metrics if self.queue_supported else {},
            entrance_metrics=entrance_metrics if self.entrance_supported else {},
            current_fps=current_fps,
            pipeline_mode="RUNNING",
            active_customers=active_customers,
        )

        # -----------------------------------------------------------------
        # 2. Table State Transition Logging (Event-Driven)
        # -----------------------------------------------------------------
        for table_id, status in table_statuses.items():
            curr_state = status.get("state", "VACANT")
            occupants = status.get("occupant_count", 0)
            has_tw = status.get("tableware_detected", False)

            if table_id not in self._last_states:
                self._last_states[table_id] = curr_state
                self._last_tableware[table_id] = has_tw

                if curr_state != "VACANT":
                    self.event_repo.create_table_event(
                        table_id=table_id,
                        previous_state="VACANT",
                        current_state=curr_state,
                        occupant_count=occupants,
                        tableware_detected=has_tw,
                        timestamp=now_dt,
                        session_id=self.session_id,
                    )
                    counts["table_events_logged"] += 1
            else:
                prev_state = self._last_states[table_id]
                prev_tw = self._last_tableware.get(table_id, False)

                if curr_state != prev_state or (has_tw != prev_tw and curr_state != "VACANT"):
                    self.event_repo.create_table_event(
                        table_id=table_id,
                        previous_state=prev_state,
                        current_state=curr_state,
                        occupant_count=occupants,
                        tableware_detected=has_tw,
                        timestamp=now_dt,
                        session_id=self.session_id,
                    )
                    self._last_states[table_id] = curr_state
                    self._last_tableware[table_id] = has_tw
                    counts["table_events_logged"] += 1

        # -----------------------------------------------------------------
        # 3. Queue Waiting Session Persistence (Only if queue_supported)
        # -----------------------------------------------------------------
        if self.queue_supported and completed_queue_sessions is not None:
            total_completed = len(completed_queue_sessions)
            if total_completed > self._processed_queue_sessions_count:
                new_sessions = completed_queue_sessions[self._processed_queue_sessions_count:total_completed]
                for sess in new_sessions:
                    if hasattr(sess, "entry_time") and hasattr(sess, "exit_time"):
                        dur = sess.elapsed_wait(sess.exit_time)
                        t_exit = now_dt
                        t_entry = t_exit - timedelta(seconds=dur)
                    elif isinstance(sess, dict):
                        dur = sess.get("duration", sess.get("waiting_duration_seconds", 0.0))
                        t_exit = sess.get("exited_at", now_dt)
                        t_entry = sess.get("entered_at", t_exit - timedelta(seconds=dur))
                    else:
                        dur = 0.0
                        t_exit = now_dt
                        t_entry = now_dt

                    self.queue_repo.create_session(
                        entered_at=t_entry,
                        exited_at=t_exit,
                        waiting_duration_seconds=dur,
                        session_id=self.session_id,
                    )
                    counts["queue_sessions_logged"] += 1

                self._processed_queue_sessions_count = total_completed

        # -----------------------------------------------------------------
        # 4. Periodic Macro-Occupancy Snapshots (Video-time or Wall-time)
        # -----------------------------------------------------------------
        should_snap = False
        if self._base_timestamp_utc is not None and now_sec is not None:
            if (
                self._last_snapshot_video_sec is None
                or (float(now_sec) - self._last_snapshot_video_sec) >= self.snapshot_interval_sec
            ):
                should_snap = True
                self._last_snapshot_video_sec = float(now_sec)
        else:
            if (
                self._last_snapshot_wall_time == 0.0
                or (now_wall - self._last_snapshot_wall_time) >= self.snapshot_interval_sec
            ):
                should_snap = True
                self._last_snapshot_wall_time = now_wall

        if should_snap:
            total_tbls = len(table_statuses)
            occ_tbls = sum(
                1 for s in table_statuses.values()
                if s.get("state") not in ("VACANT", "NONE", "UNKNOWN")
            )
            unknown_tbls = sum(
                1 for s in table_statuses.values()
                if s.get("state") == "UNKNOWN"
            )
            vac_tbls = max(0, total_tbls - occ_tbls - unknown_tbls)
            occ_pct = (occ_tbls / max(1, total_tbls)) * 100.0 if total_tbls > 0 else 0.0
            q_len = (queue_metrics or {}).get("current_queue_length", 0) if self.queue_supported else 0

            self.analytics_repo.create_snapshot(
                total_tables=total_tbls,
                occupied_tables=occ_tbls,
                vacant_tables=vac_tbls,
                occupancy_percentage=occ_pct,
                queue_length=q_len,
                recorded_at=now_dt,
                session_id=self.session_id,
            )
            counts["snapshots_logged"] += 1

        # -----------------------------------------------------------------
        # 5. Entrance Footfall Crossing Logging (Only if entrance_supported)
        # -----------------------------------------------------------------
        if self.entrance_supported and entrance_metrics is not None:
            entries = entrance_metrics.get("total_entries", 0)
            exits = entrance_metrics.get("total_exits", 0)
            net = entrance_metrics.get("net_occupants", 0)

            if entries > self._last_entries:
                for _ in range(entries - self._last_entries):
                    self.event_repo.create_footfall_event(
                        "ENTRY", net_occupants=net, timestamp=now_dt, session_id=self.session_id
                    )
                    counts["footfall_events_logged"] += 1
                self._last_entries = entries

            if exits > self._last_exits:
                for _ in range(exits - self._last_exits):
                    self.event_repo.create_footfall_event(
                        "EXIT", net_occupants=net, timestamp=now_dt, session_id=self.session_id
                    )
                    counts["footfall_events_logged"] += 1
                self._last_exits = exits

        return counts

    def reset(self) -> None:
        """Reset internal tracking caches (e.g. upon video restart)."""
        self._last_states.clear()
        self._last_tableware.clear()
        self._processed_queue_sessions_count = 0
        self._last_entries = 0
        self._last_exits = 0
        self._last_snapshot_wall_time = 0.0
        self._last_snapshot_video_sec = None
        self.live_service.reset()
