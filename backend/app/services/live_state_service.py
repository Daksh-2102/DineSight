"""
DineSight AI - Live State Service (Module 4: Services)
======================================================
Provides a thread-safe, in-memory bridge for real-time video telemetry.
Enables FastAPI endpoints (e.g. GET /api/queue/current) to query live pipeline
state, playback progress, and camera capability availability cleanly.
"""

from datetime import datetime, timezone
import threading
import time
from typing import Any, Dict, Optional


class LiveStateService:
    """Thread-safe provider for live in-memory computer vision telemetry."""

    _instance: Optional["LiveStateService"] = None
    _lock = threading.Lock()

    def __new__(cls, *args, **kwargs):
        """Singleton pattern ensures shared state across CV worker and FastAPI."""
        with cls._lock:
            if cls._instance is None:
                cls._instance = super(LiveStateService, cls).__new__(cls)
                cls._instance._initialized = False
            return cls._instance

    def __init__(self, stale_timeout_sec: float = 5.0):
        if getattr(self, "_initialized", False):
            return
        self._initialized = True
        self.stale_timeout_sec = stale_timeout_sec
        self._rw_lock = threading.RLock()

        # Ephemeral live states
        self._last_update_monotonic: float = 0.0
        self._table_statuses: Dict[str, Dict[str, Any]] = {}
        self._queue_metrics: Dict[str, Any] = {}
        self._entrance_metrics: Dict[str, Any] = {}
        self._current_fps: float = 0.0
        self._pipeline_mode: str = "OFFLINE"
        self._latest_frame_jpeg: Optional[bytes] = None
        self._active_customers: Optional[int] = None

        self._runtime_telemetry: Dict[str, Any] = {
            "device_name": "CPU",
            "use_half": False,
            "dropped_frames": 0,
            "reconnect_count": 0,
            "is_live_source": False,
            "is_paused": False,
            "active_session_id": None,
            "video_source": None,
            "roi_config_path": None,
            "current_frame": 0,
            "total_frames": 0,
            "processed_frames": 0,
            "skipped_frames": 0,
            "video_timestamp_sec": 0.0,
            "video_duration_sec": 0.0,
            "progress_pct": 0.0,
            "mean_inference_ms": 0.0,
            "queue_supported": True,
            "entrance_supported": True,
            "queue_unavailable_reason": None,
            "entrance_unavailable_reason": None,
            "customer_count": 0,
            "waiter_count": 0,
            "unknown_role_count": 0,
        }

    def update_frame(self, jpeg_bytes: bytes) -> None:
        """Atomically store the latest annotated JPEG frame bytes for browser streaming."""
        with self._rw_lock:
            self._latest_frame_jpeg = jpeg_bytes

    def get_latest_frame(self) -> Optional[bytes]:
        """Atomically retrieve the latest annotated JPEG frame bytes."""
        with self._rw_lock:
            return self._latest_frame_jpeg

    def update_runtime_telemetry(self, **kwargs: Any) -> None:
        """Update hardware device, playback progress, capabilities, and stability counters."""
        with self._rw_lock:
            self._runtime_telemetry.update(kwargs)

    def get_runtime_telemetry(self) -> Dict[str, Any]:
        """Return hardware, playback progress, capabilities, and stability counters."""
        with self._rw_lock:
            return dict(self._runtime_telemetry)

    def update_live_telemetry(
        self,
        table_statuses: Dict[str, Dict[str, Any]],
        queue_metrics: Optional[Dict[str, Any]] = None,
        entrance_metrics: Optional[Dict[str, Any]] = None,
        current_fps: float = 0.0,
        pipeline_mode: str = "RUNNING",
        active_customers: Optional[int] = None,
    ) -> None:
        """Atomically update live telemetry from video inference loop."""
        with self._rw_lock:
            self._table_statuses = table_statuses or {}
            self._queue_metrics = queue_metrics or {}
            self._entrance_metrics = entrance_metrics or {}
            self._current_fps = current_fps
            self._pipeline_mode = pipeline_mode
            if active_customers is not None:
                self._active_customers = active_customers
                self._runtime_telemetry["customer_count"] = active_customers
            self._last_update_monotonic = time.monotonic()

    def is_pipeline_active(self) -> bool:
        """Return True if telemetry was updated recently (within stale_timeout_sec)."""
        with self._rw_lock:
            if self._runtime_telemetry.get("is_paused"):
                return True
            if self._last_update_monotonic == 0.0:
                return False
            return (time.monotonic() - self._last_update_monotonic) <= self.stale_timeout_sec

    def get_live_table_states(self) -> Dict[str, Any]:
        """Return latest live table statuses and occupancy counts."""
        with self._rw_lock:
            is_active = self.is_pipeline_active()
            return {
                "is_live": is_active,
                "tables": self._table_statuses,
                "last_updated": datetime.now(timezone.utc).isoformat() if is_active else None,
            }

    def get_live_queue_metrics(self) -> Dict[str, Any]:
        """Return current real-time queue length, active wait timers, and service counter."""
        with self._rw_lock:
            is_active = self.is_pipeline_active()
            q_supported = bool(self._runtime_telemetry.get("queue_supported", True))
            q_reason = self._runtime_telemetry.get("queue_unavailable_reason")

            if not q_supported:
                return {
                    "is_live": is_active,
                    "available": False,
                    "message": q_reason or "Queue analytics unavailable for this camera view.",
                    "current_queue_length": 0,
                    "counter_count": 0,
                    "active_waiters": [],
                    "longest_current_wait_sec": 0.0,
                    "current_service_time_sec": 0.0,
                }

            if not is_active:
                return {
                    "is_live": False,
                    "available": True,
                    "message": "Video processing pipeline is not currently running.",
                    "current_queue_length": 0,
                    "active_waiters": [],
                    "longest_current_wait_sec": 0.0,
                    "current_service_time_sec": 0.0,
                }
            res = dict(self._queue_metrics)
            res["is_live"] = True
            res["available"] = True
            return res

    def get_live_overview(self) -> Dict[str, Any]:
        """Return integrated operational overview combining tables, queue, and footfall."""
        with self._rw_lock:
            is_active = self.is_pipeline_active()
            total_tables = len(self._table_statuses)
            occupied = sum(
                1 for s in self._table_statuses.values()
                if s.get("state") not in ("VACANT", "NONE", "UNKNOWN")
            )
            unknown = sum(
                1 for s in self._table_statuses.values()
                if s.get("state") == "UNKNOWN"
            )
            vacant = max(0, total_tables - occupied - unknown)
            occ_pct = round((occupied / max(1, total_tables)) * 100.0, 1) if total_tables > 0 else 0.0

            q_supported = bool(self._runtime_telemetry.get("queue_supported", True))
            e_supported = bool(self._runtime_telemetry.get("entrance_supported", True))

            return {
                "is_live": is_active,
                "pipeline_status": "PAUSED" if self._runtime_telemetry.get("is_paused") else (self._pipeline_mode if is_active else "OFFLINE"),
                "pipeline_fps": round(self._current_fps, 1) if is_active else 0.0,
                "total_tables": total_tables,
                "occupied_tables": occupied,
                "vacant_tables": vacant,
                "unknown_tables": unknown,
                "occupancy_percentage": occ_pct,
                "estimated_customers": self._active_customers if is_active else None,
                "queue_supported": q_supported,
                "entrance_supported": e_supported,
                "queue_unavailable_reason": self._runtime_telemetry.get("queue_unavailable_reason"),
                "entrance_unavailable_reason": self._runtime_telemetry.get("entrance_unavailable_reason"),
                "current_queue_length": (
                    self._queue_metrics.get("current_queue_length", 0)
                    if (is_active and q_supported)
                    else None
                ),
                "net_in_building": (
                    self._entrance_metrics.get("net_occupants", 0)
                    if (is_active and e_supported)
                    else None
                ),
            }

    def reset(self) -> None:
        """Clear all in-memory live states and reset runtime session capabilities."""
        with self._rw_lock:
            self._last_update_monotonic = 0.0
            self._table_statuses.clear()
            self._queue_metrics.clear()
            self._entrance_metrics.clear()
            self._current_fps = 0.0
            self._pipeline_mode = "OFFLINE"
            self._latest_frame_jpeg = None
            self._active_customers = None
            self._runtime_telemetry.update({
                "is_paused": False,
                "active_session_id": None,
                "video_source": None,
                "roi_config_path": None,
                "current_frame": 0,
                "total_frames": 0,
                "processed_frames": 0,
                "skipped_frames": 0,
                "video_timestamp_sec": 0.0,
                "video_duration_sec": 0.0,
                "progress_pct": 0.0,
                "mean_inference_ms": 0.0,
                "queue_supported": True,
                "entrance_supported": True,
                "queue_unavailable_reason": None,
                "entrance_unavailable_reason": None,
                "customer_count": 0,
            })
