"""
DineSight AI - Pipeline Event Adapter (Module 4: Services)
==========================================================
Bridges Phase 3 Computer Vision components (TableStateEngine, QueueMonitor,
EntranceMonitor) directly into the SQLite database layer.

Key Responsibilities:
1. Detects meaningful table state transitions (e.g. VACANT -> OCCUPIED).
2. Persists newly completed anonymous queue waiting sessions.
3. Periodically records macro-level occupancy snapshots on a configurable timer.
4. Logs directional customer entrance & exit footfall crossings.
5. Keeps database writes strictly decoupled from OpenCV video inference frame loops.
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
    to SQLite persistent storage.
    """

    def __init__(
        self,
        db: Session,
        snapshot_interval_sec: float = 10.0,
        live_service: Optional[LiveStateService] = None,
    ):
        self.db = db
        self.snapshot_interval_sec = snapshot_interval_sec
        self.live_service = live_service or LiveStateService()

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

    def seed_tables_if_needed(self, config_path: str = "config/rois.json") -> None:
        """Seed tables in SQLite from config/rois.json if database is currently empty."""
        try:
            if self.table_repo.count_active() == 0:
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
    ) -> Dict[str, int]:
        """
        Process a telemetry frame payload:
        - Logs table state transitions when states change.
        - Logs newly completed queue sessions.
        - Generates periodic occupancy snapshots.
        - Logs entrance footfall events.
        - Updates the in-memory LiveStateService.
        """
        now_dt = timestamp_override or datetime.now(timezone.utc)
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
            queue_metrics=queue_metrics,
            entrance_metrics=entrance_metrics,
            current_fps=current_fps,
            pipeline_mode="RUNNING",
        )

        # -----------------------------------------------------------------
        # 2. Table State Transition Logging (Event-Driven)
        # -----------------------------------------------------------------
        for table_id, status in table_statuses.items():
            curr_state = status.get("state", "VACANT")
            occupants = status.get("occupant_count", 0)
            has_tw = status.get("tableware_detected", False)

            if table_id not in self._last_states:
                # Initial registration for this table
                self._last_states[table_id] = curr_state
                self._last_tableware[table_id] = has_tw

                # If table is initially occupied upon startup, record initial state
                if curr_state != "VACANT":
                    self.event_repo.create_table_event(
                        table_id=table_id,
                        previous_state="VACANT",
                        current_state=curr_state,
                        occupant_count=occupants,
                        tableware_detected=has_tw,
                        timestamp=now_dt,
                    )
                    counts["table_events_logged"] += 1
            else:
                prev_state = self._last_states[table_id]
                prev_tw = self._last_tableware.get(table_id, False)

                # Transition detected: record only when state changes or tableware appears
                if curr_state != prev_state or (has_tw != prev_tw and curr_state != "VACANT"):
                    self.event_repo.create_table_event(
                        table_id=table_id,
                        previous_state=prev_state,
                        current_state=curr_state,
                        occupant_count=occupants,
                        tableware_detected=has_tw,
                        timestamp=now_dt,
                    )
                    self._last_states[table_id] = curr_state
                    self._last_tableware[table_id] = has_tw
                    counts["table_events_logged"] += 1

        # -----------------------------------------------------------------
        # 3. Queue Waiting Session Persistence
        # -----------------------------------------------------------------
        if completed_queue_sessions is not None:
            total_completed = len(completed_queue_sessions)
            if total_completed > self._processed_queue_sessions_count:
                new_sessions = completed_queue_sessions[self._processed_queue_sessions_count:total_completed]
                for sess in new_sessions:
                    # Resolve duration and timestamps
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
                    )
                    counts["queue_sessions_logged"] += 1

                self._processed_queue_sessions_count = total_completed

        # -----------------------------------------------------------------
        # 4. Periodic Macro-Occupancy Snapshots
        # -----------------------------------------------------------------
        time_elapsed = now_wall - self._last_snapshot_wall_time
        if self._last_snapshot_wall_time == 0.0 or time_elapsed >= self.snapshot_interval_sec:
            total_tbls = len(table_statuses)
            occ_tbls = sum(
                1 for s in table_statuses.values()
                if s.get("state") not in ("VACANT", "NONE")
            )
            vac_tbls = total_tbls - occ_tbls
            occ_pct = (occ_tbls / max(1, total_tbls)) * 100.0 if total_tbls > 0 else 0.0
            q_len = (queue_metrics or {}).get("current_queue_length", 0)

            self.analytics_repo.create_snapshot(
                total_tables=total_tbls,
                occupied_tables=occ_tbls,
                vacant_tables=vac_tbls,
                occupancy_percentage=occ_pct,
                queue_length=q_len,
                recorded_at=now_dt,
            )
            self._last_snapshot_wall_time = now_wall
            counts["snapshots_logged"] += 1

        # -----------------------------------------------------------------
        # 5. Entrance Footfall Crossing Logging
        # -----------------------------------------------------------------
        if entrance_metrics is not None:
            entries = entrance_metrics.get("total_entries", 0)
            exits = entrance_metrics.get("total_exits", 0)
            net = entrance_metrics.get("net_occupants", 0)

            if entries > self._last_entries:
                for _ in range(entries - self._last_entries):
                    self.event_repo.create_footfall_event("ENTRY", net_occupants=net, timestamp=now_dt)
                    counts["footfall_events_logged"] += 1
                self._last_entries = entries

            if exits > self._last_exits:
                for _ in range(exits - self._last_exits):
                    self.event_repo.create_footfall_event("EXIT", net_occupants=net, timestamp=now_dt)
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
        self.live_service.reset()
