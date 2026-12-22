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
    role: Mapped[str] = mapped_column(String(24), nullable=False, default="manager")  # "owner" | "manager" | "administrator"
    full_name: Mapped[str] = mapped_column(String(120), nullable=False)
    camera_permissions_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)  # NULL => all cameras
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


# ---------------------------------------------------------------------------
# SRS Extended Entities (Phases 2-6: M1-M6, SEC, STO)
# ---------------------------------------------------------------------------


class CameraSource(Base):
    """Registered CCTV/recorded camera source with timezone and ROI mapping (FR-03)."""
    __tablename__ = "camera_sources"

    camera_id: Mapped[str] = mapped_column(String(64), primary_key=True, index=True)
    name: Mapped[str] = mapped_column(String(128), nullable=False)
    source_uri: Mapped[str] = mapped_column(String(256), nullable=False)
    timezone_name: Mapped[str] = mapped_column(String(64), nullable=False, default="UTC")
    roi_config_path: Mapped[str] = mapped_column(String(256), nullable=False, default="config/rois.json")
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class ZoneDefinition(Base):
    """Persisted ROI zone with explicit reliably_visible flag (FR-06)."""
    __tablename__ = "zone_definitions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    camera_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    label: Mapped[str] = mapped_column(String(64), nullable=False)
    kind: Mapped[str] = mapped_column(String(24), nullable=False)  # table | entrance | queue | service | waiting
    polygon_json: Mapped[str] = mapped_column(Text, nullable=False)
    reliably_visible: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class TrackSessionRecord(Base):
    """Session-scoped anonymous track record with audited manual role override (FR-18, FR-23)."""
    __tablename__ = "track_sessions"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    camera_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    raw_track_id: Mapped[int] = mapped_column(Integer, nullable=False)
    anonymous_label: Mapped[str] = mapped_column(String(32), nullable=False, index=True)  # e.g. S-3 or C-5
    role_label: Mapped[str] = mapped_column(String(32), nullable=False, default="UNKNOWN")  # STAFF_CANDIDATE | CUSTOMER_CANDIDATE | UNKNOWN
    label_source: Mapped[str] = mapped_column(String(32), nullable=False, default="heuristic")  # heuristic | manual_override
    manual_override_by: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    observation_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    observation_coverage: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    quality_flag: Mapped[str] = mapped_column(String(32), nullable=False, default="ok")
    assigned_section: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class VideoSegmentRecord(Base):
    """Event-triggered video clip reference with SHA-256 checksum & retention class (FR-14, FR-59, FR-60)."""
    __tablename__ = "video_segments"

    clip_id: Mapped[str] = mapped_column(String(64), primary_key=True, index=True)
    camera_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    session_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    start_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    end_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False)
    duration_sec: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    file_path: Mapped[str] = mapped_column(String(256), nullable=False)
    sha256_checksum: Mapped[str] = mapped_column(String(64), nullable=False)
    file_size_bytes: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    retention_class: Mapped[str] = mapped_column(String(32), nullable=False, default="routine")  # routine | verified_incident
    thumbnails_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_purged: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now, index=True)


class TemporalEventRecord(Base):
    """Structured temporal event emitted by Module 1 TemporalEventEngine (FR-11 to FR-15, FR-30)."""
    __tablename__ = "temporal_events"

    event_id: Mapped[str] = mapped_column(String(64), primary_key=True, index=True)
    event_type: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    camera_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    session_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    zone_label: Mapped[Optional[str]] = mapped_column(String(64), nullable=True, index=True)
    table_id: Mapped[Optional[str]] = mapped_column(String(32), nullable=True, index=True)
    track_ids_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    start_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    end_ts: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    duration_sec: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    method: Mapped[str] = mapped_column(String(32), nullable=False, default="rule")  # rule | candidate_rule | vlm_hypothesis
    model_version: Mapped[str] = mapped_column(String(64), nullable=False, default="temporal_rules_v1")
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    severity: Mapped[str] = mapped_column(String(24), nullable=False, default="Informational")
    system_caption: Mapped[str] = mapped_column(Text, nullable=False)
    evidence_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    vlm_description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    vlm_model_name: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    vlm_model_version: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    vlm_confidence: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    vlm_status: Mapped[Optional[str]] = mapped_column(String(32), nullable=True)
    clip_id: Mapped[Optional[str]] = mapped_column(
        String(64),
        ForeignKey("video_segments.clip_id", ondelete="SET NULL"),
        nullable=True,
        index=True,
    )
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now, index=True)


class ServiceMetricRecord(Base):
    """Persisted waiter service indicators and WSQI/RSQI indices with coverage & CI (FR-19 to FR-29)."""
    __tablename__ = "service_metrics"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    session_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    camera_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    period_key: Mapped[str] = mapped_column(String(64), nullable=False)
    scope: Mapped[str] = mapped_column(String(24), nullable=False)  # staff_track | restaurant
    track_label: Mapped[Optional[str]] = mapped_column(String(32), nullable=True, index=True)
    metric_name: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    value: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    coverage: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    observation_count: Mapped[int] = mapped_column(Integer, nullable=False, default=0)
    quality_flag: Mapped[str] = mapped_column(String(32), nullable=False, default="ok")  # ok | insufficient_data | estimated
    ci_low: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    ci_high: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    config_version: Mapped[str] = mapped_column(String(32), nullable=False, default="v1.0.0")
    payload_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class IndexConfigurationVersion(Base):
    """Versioned WSQI/RSQI weights & thresholds managed exclusively by Owner (FR-24, App. B)."""
    __tablename__ = "index_configurations"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    version: Mapped[str] = mapped_column(String(32), unique=True, nullable=False)
    wsqi_weights_json: Mapped[str] = mapped_column(Text, nullable=False)
    rsqi_weights_json: Mapped[str] = mapped_column(Text, nullable=False)
    thresholds_json: Mapped[str] = mapped_column(Text, nullable=False)
    is_active: Mapped[bool] = mapped_column(Boolean, nullable=False, default=True)
    updated_by: Mapped[str] = mapped_column(String(64), nullable=False, default="system")
    change_note: Mapped[str] = mapped_column(Text, nullable=False, default="Initial illustrative SRS placeholders")
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class OperationalIncidentRecord(Base):
    """Rule/model candidate operational incident with neutral wording & human lifecycle (FR-39 to FR-47)."""
    __tablename__ = "incidents"

    incident_id: Mapped[str] = mapped_column(String(64), primary_key=True, index=True)
    category: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    severity: Mapped[str] = mapped_column(String(24), nullable=False, default="Low", index=True)  # Informational | Low | Medium | High | Critical
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="Candidate", index=True)  # Candidate | Uncertain | Verified | False Positive
    workflow_state: Mapped[str] = mapped_column(String(24), nullable=False, default="open")  # open | acknowledged | dismissed | escalated
    neutral_title: Mapped[str] = mapped_column(String(200), nullable=False)
    neutral_summary: Mapped[str] = mapped_column(Text, nullable=False)
    camera_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    session_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    zone_label: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    trigger_rule: Mapped[str] = mapped_column(String(128), nullable=False)
    model_version: Mapped[str] = mapped_column(String(64), nullable=False, default="incident_rules_v1")
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.0)
    recurrence_count: Mapped[int] = mapped_column(Integer, nullable=False, default=1)
    clip_id: Mapped[Optional[str]] = mapped_column(
        String(64),
        ForeignKey("video_segments.clip_id", ondelete="SET NULL"),
        nullable=True,
    )
    evidence_event_ids_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    outcome_note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    escalated_to_owner: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now, index=True)
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class AuditLogEntry(Base):
    """Append-only audit log for logins, playback, exports, incident actions, weights, purges (NFR-09)."""
    __tablename__ = "audit_logs"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    actor_username: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    actor_role: Mapped[str] = mapped_column(String(24), nullable=False)
    action: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    target_type: Mapped[str] = mapped_column(String(64), nullable=False)
    target_id: Mapped[str] = mapped_column(String(128), nullable=False)
    old_state_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    new_state_json: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    note: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now, index=True)


class CrmRecordEntry(Base):
    """Optional vendor-neutral pseudonymized CRM feedback/complaint/reservation entry (FR-49 to FR-52)."""
    __tablename__ = "crm_records"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    record_type: Mapped[str] = mapped_column(String(32), nullable=False, index=True)  # feedback | complaint | reservation
    pseudonym_key: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    table_id: Mapped[Optional[str]] = mapped_column(String(32), nullable=True, index=True)
    rating: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    summary: Mapped[str] = mapped_column(Text, nullable=False, default="")
    event_ts: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, index=True)
    source_name: Mapped[str] = mapped_column(String(64), nullable=False, default="csv_import")
    imported_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class ModelRegistryEntry(Base):
    """Registered models with version, license, status and notes (NFR-12, NFR-14)."""
    __tablename__ = "model_registry"

    model_name: Mapped[str] = mapped_column(String(64), primary_key=True)
    version: Mapped[str] = mapped_column(String(64), nullable=False)
    capability: Mapped[str] = mapped_column(String(64), nullable=False)
    license_name: Mapped[str] = mapped_column(String(64), nullable=False)
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="active")
    device: Mapped[str] = mapped_column(String(32), nullable=False, default="CPU")
    notes: Mapped[str] = mapped_column(Text, nullable=False, default="")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class RetentionPolicyConfig(Base):
    """System-wide retention & optional feature flags persisted by Owner/Admin (NFR-11, FR-46, FR-49)."""
    __tablename__ = "retention_policies"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, default=1)
    routine_clip_days: Mapped[int] = mapped_column(Integer, nullable=False, default=14)
    verified_incident_days: Mapped[int] = mapped_column(Integer, nullable=False, default=90)
    event_audit_months: Mapped[int] = mapped_column(Integer, nullable=False, default=12)
    min_free_disk_mb: Mapped[int] = mapped_column(Integer, nullable=False, default=512)
    crm_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    vlm_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    vlm_hourly_cap: Mapped[int] = mapped_column(Integer, nullable=False, default=20)
    smtp_enabled: Mapped[bool] = mapped_column(Boolean, nullable=False, default=False)
    smtp_recipient: Mapped[Optional[str]] = mapped_column(String(128), nullable=True)
    updated_by: Mapped[str] = mapped_column(String(64), nullable=False, default="system")
    updated_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class SearchFeedbackRecord(Base):
    """User relevance feedback on search queries for evaluation (UC-06)."""
    __tablename__ = "search_feedback"

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    query_text: Mapped[str] = mapped_column(String(256), nullable=False)
    event_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    relevant: Mapped[bool] = mapped_column(Boolean, nullable=False)
    actor_username: Mapped[str] = mapped_column(String(64), nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now)


class VoiceBoxRequestRecord(Base):
    """IoT table voice-box command, order & service request (Point 6)."""
    __tablename__ = "voice_box_requests"

    request_id: Mapped[str] = mapped_column(String(64), primary_key=True, index=True)
    device_id: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    session_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    camera_id: Mapped[str] = mapped_column(String(64), nullable=False, index=True)
    table_id: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    raw_transcript: Mapped[str] = mapped_column(Text, nullable=False)
    intent: Mapped[str] = mapped_column(String(32), nullable=False, index=True)
    parsed_items_json: Mapped[str] = mapped_column(Text, nullable=False, default="[]")
    priority: Mapped[str] = mapped_column(String(16), nullable=False, default="normal")
    status: Mapped[str] = mapped_column(String(24), nullable=False, default="pending", index=True)
    source_mode: Mapped[str] = mapped_column(String(24), nullable=False, default="iot_voice_box")
    confidence: Mapped[float] = mapped_column(Float, nullable=False, default=0.85)
    response_time_sec: Mapped[Optional[float]] = mapped_column(Float, nullable=True)
    handled_by: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    created_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), nullable=False, default=utc_now, index=True)
    acknowledged_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
    fulfilled_at: Mapped[Optional[datetime]] = mapped_column(DateTime(timezone=True), nullable=True)
