"""
DineSight AI - SQLAlchemy ORM Models (Module 4: Database)
=========================================================
Defines persistent database entities for restaurant operational analytics:
1. RestaurantTable: Physical dining table metadata (capacity, active status).
2. TableStateEvent: Meaningful state transitions (VACANT -> OCCUPIED, etc.).
3. QueueSession: Anonymous completed customer queue waiting durations.
4. OccupancySnapshot: Periodic restaurant-wide occupancy & queue rollups.
5. FootfallEvent: Directional customer entrance & exit events.

Privacy & Design Principles:
- Ephemeral tracking IDs from ByteTrack are strictly excluded from persistence.
- No facial recognition, biometric tags, or individual customer profiles are stored.
- Timestamps are stored consistently in UTC.
"""

from datetime import datetime, timezone
from typing import List, Optional
from sqlalchemy import (
    Boolean,
    Column,
    DateTime,
    Float,
    ForeignKey,
    Integer,
    String,
    Text,
)
from sqlalchemy.orm import Mapped, mapped_column, relationship

from backend.app.db.base import Base


def utc_now() -> datetime:
    """Return current timezone-aware UTC datetime."""
    return datetime.now(timezone.utc)


class RestaurantTable(Base):
    """
    Physical restaurant dining table entity.
    Corresponds to spatial polygon regions defined in config/rois.json.
    """
    __tablename__ = "restaurant_tables"

    id: Mapped[str] = mapped_column(String(32), primary_key=True, index=True)
    table_name: Mapped[str] = mapped_column(String(64), nullable=False)
    max_capacity: Mapped[int] = mapped_column(Integer, nullable=False, default=2)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )

    # Relationships
    events: Mapped[List["TableStateEvent"]] = relationship(
        "TableStateEvent",
        back_populates="table",
        cascade="all, delete-orphan",
        order_by="TableStateEvent.event_timestamp.desc()",
    )

    def __repr__(self) -> str:
        return f"<RestaurantTable(id='{self.id}', name='{self.table_name}', capacity={self.max_capacity})>"


class TableStateEvent(Base):
    """
    State transition event for a dining table.
    Recorded ONLY when a meaningful state change occurs (e.g. VACANT -> OCCUPIED,
    OCCUPIED -> WAITING_FOR_FOOD, WAITING_FOR_FOOD -> DINING, DINING -> VACANT).
    Never recorded on static un-transitioned video frames.
    """
    __tablename__ = "table_state_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    table_id: Mapped[str] = mapped_column(
        String(32),
        ForeignKey("restaurant_tables.id", ondelete="CASCADE"),
        nullable=False,
        index=True,
    )
    session_id: Mapped[str] = mapped_column(String(64), nullable=False, default="LEGACY_SESSION", index=True)
    previous_state: Mapped[str] = mapped_column(String(32), nullable=False)
    current_state: Mapped[str] = mapped_column(String(32), nullable=False)
    occupant_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    tableware_detected: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    event_timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        index=True,
    )

    # Relationship back to table
    table: Mapped["RestaurantTable"] = relationship(
        "RestaurantTable",
        back_populates="events",
    )

    def __repr__(self) -> str:
        return (
            f"<TableStateEvent(id={self.id}, table='{self.table_id}', "
            f"{self.previous_state} -> {self.current_state}, occupants={self.occupant_count})>"
        )


class QueueSession(Base):
    """
    Completed anonymous customer queue waiting session.
    Persisted when an individual finishes waiting in the service queue.
    Privacy Guard: Tracking IDs are purely ephemeral in memory and NEVER saved here.
    """
    __tablename__ = "queue_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(64), nullable=False, default="LEGACY_SESSION", index=True)
    entered_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    exited_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    waiting_duration_seconds: Mapped[float] = mapped_column(Float, nullable=False)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )

    def __repr__(self) -> str:
        return (
            f"<QueueSession(id={self.id}, duration={self.waiting_duration_seconds:.1f}s, "
            f"entered={self.entered_at.isoformat()})>"
        )


class OccupancySnapshot(Base):
    """
    Periodic macro-level restaurant occupancy and throughput snapshot.
    Logged periodically (e.g. every 10-30 seconds) to enable longitudinal analytics
    without overloading database write bandwidth.
    """
    __tablename__ = "occupancy_snapshots"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(64), nullable=False, default="LEGACY_SESSION", index=True)
    total_tables: Mapped[int] = mapped_column(Integer, nullable=False)
    occupied_tables: Mapped[int] = mapped_column(Integer, nullable=False)
    vacant_tables: Mapped[int] = mapped_column(Integer, nullable=False)
    occupancy_percentage: Mapped[float] = mapped_column(Float, nullable=False)
    queue_length: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    recorded_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        index=True,
    )

    def __repr__(self) -> str:
        return (
            f"<OccupancySnapshot(id={self.id}, occ={self.occupancy_percentage:.1f}%, "
            f"tables={self.occupied_tables}/{self.total_tables}, queue={self.queue_length})>"
        )


class FootfallEvent(Base):
    """
    Directional footfall crossing event at the restaurant entrance.
    Logged when patrons cross the entrance tripwire boundary.
    """
    __tablename__ = "footfall_events"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(64), nullable=False, default="LEGACY_SESSION", index=True)
    direction: Mapped[str] = mapped_column(String(10), nullable=False)  # "ENTRY" or "EXIT"
    net_occupants: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    event_timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        index=True,
    )

    def __repr__(self) -> str:
        return (
            f"<FootfallEvent(id={self.id}, direction='{self.direction}', "
            f"net_occupants={self.net_occupants}, at={self.event_timestamp.isoformat()})>"
        )


class UserAccount(Base):
    """
    Role-based user account for DineSight AI dashboard & API access.
    Supports 'owner' and 'manager' roles with salted PBKDF2-HMAC-SHA256 hashes.
    """
    __tablename__ = "user_accounts"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    username: Mapped[str] = mapped_column(String(64), unique=True, nullable=False, index=True)
    password_hash: Mapped[str] = mapped_column(String(256), nullable=False)
    role: Mapped[str] = mapped_column(String(24), nullable=False, default="manager")  # "owner" | "manager"
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )

    def __repr__(self) -> str:
        return f"<UserAccount(id={self.id}, username='{self.username}', role='{self.role}')>"


class AlertRuleConfig(Base):
    """
    Persisted operational alert SLA thresholds configured by the Owner.
    """
    __tablename__ = "alert_rule_configs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    high_occupancy_pct: Mapped[float] = mapped_column(Float, nullable=False, default=80.0)
    queue_congestion_count: Mapped[int] = mapped_column(Integer, nullable=False, default=3)
    long_wait_sec: Mapped[float] = mapped_column(Float, nullable=False, default=60.0)
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
    )


class VideoProcessingSession(Base):
    """
    Tracks individual CCTV video test sessions so metrics, events, and analytics
    are cleanly isolated per video run without overwriting historical data.
    """
    __tablename__ = "video_processing_sessions"

    session_id: Mapped[str] = mapped_column(String(64), primary_key=True, index=True)
    video_source: Mapped[str] = mapped_column(String(256), nullable=False)
    roi_config_path: Mapped[str] = mapped_column(String(256), nullable=False, default="config/rois.json")
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="INITIALIZED")
    total_frames: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    processed_frames: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    skipped_frames: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    dropped_frames: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    source_fps: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    duration_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    processed_duration_seconds: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    queue_supported: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    entrance_supported: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    device_name: Mapped[str] = mapped_column(String(64), nullable=False, default="CPU")
    avg_pipeline_fps: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    mean_inference_ms: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    peak_occupancy_tables: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    started_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)
    completed_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)


class IntelligenceEvaluationRecord(Base):
    """
    Isolated Phase 1 Restaurant Intelligence & Batch Evaluation record.
    Stored separately from operational DineSight tables (`table_state_events`, etc.)
    so batch video classification and role evaluation never pollute live restaurant history.
    """
    __tablename__ = "intelligence_evaluations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    video_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    file_path: Mapped[str] = mapped_column(String(256), nullable=False)
    split: Mapped[str] = mapped_column(String(24), nullable=False, default="unassigned")
    run_type: Mapped[str] = mapped_column(String(24), nullable=False, default="single")  # single | batch
    status: Mapped[str] = mapped_column(String(32), nullable=False, default="COMPLETED")
    scene_label: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    scene_confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    scene_consistency: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    occupancy_label: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    occupancy_confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    customer_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    waiter_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    manager_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    unknown_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    tableware_mean_count: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    processing_fps: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    total_processing_time_sec: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    device_name: Mapped[str] = mapped_column(String(64), nullable=False, default="CPU")
    model_info_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    annotated_video_path: Mapped[Optional[str]] = mapped_column(String(256), nullable=True)
    ground_truth_scene: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    ground_truth_occupancy: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    labels_verified: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    error_message: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    payload_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        nullable=False,
        default=utc_now,
        index=True,
    )
