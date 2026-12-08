"""
DineSight AI - Video Processing Session Repository (Module 4: Repositories)
===========================================================================
Manages isolated CCTV test sessions (VideoProcessingSession) and safe,
session-scoped cleanup without erasing unrelated historical records.
"""

from datetime import datetime, timezone
from typing import Any, Dict, List, Optional
from sqlalchemy import desc
from sqlalchemy.orm import Session

from backend.app.db.models import (
    FootfallEvent,
    OccupancySnapshot,
    QueueSession,
    TableStateEvent,
    VideoProcessingSession,
)


class SessionRepository:
    """Data access repository for VideoProcessingSession lifecycle and isolation."""

    def __init__(self, db: Session):
        self.db = db

    def upsert_session(
        self,
        session_id: str,
        video_source: str,
        roi_config_path: str,
        queue_supported: bool = True,
        entrance_supported: bool = True,
        source_fps: float = 0.0,
        total_frames: int = 0,
        duration_seconds: float = 0.0,
        device_name: str = "CPU",
        status: str = "RUNNING",
    ) -> VideoProcessingSession:
        """Create or reset metadata for a video test session."""
        sess = (
            self.db.query(VideoProcessingSession)
            .filter(VideoProcessingSession.session_id == session_id)
            .first()
        )
        now = datetime.now(timezone.utc)
        if not sess:
            sess = VideoProcessingSession(
                session_id=session_id,
                video_source=video_source,
                roi_config_path=roi_config_path,
                queue_supported=queue_supported,
                entrance_supported=entrance_supported,
                source_fps=source_fps,
                total_frames=total_frames,
                duration_seconds=duration_seconds,
                device_name=device_name,
                status=status,
                started_at=now,
            )
            self.db.add(sess)
        else:
            sess.video_source = video_source
            sess.roi_config_path = roi_config_path
            sess.queue_supported = queue_supported
            sess.entrance_supported = entrance_supported
            sess.source_fps = source_fps
            sess.total_frames = total_frames
            sess.duration_seconds = duration_seconds
            sess.device_name = device_name
            sess.status = status
            sess.started_at = now
            sess.completed_at = None

        self.db.commit()
        self.db.refresh(sess)
        return sess

    def update_progress(
        self,
        session_id: str,
        processed_frames: int,
        skipped_frames: int,
        dropped_frames: int,
        processed_duration_seconds: float,
        avg_pipeline_fps: float,
        mean_inference_ms: float,
        peak_occupancy_tables: int,
        status: Optional[str] = None,
        completed: bool = False,
    ) -> Optional[VideoProcessingSession]:
        """Update execution statistics for an active or completed test session."""
        sess = self.get_session(session_id)
        if not sess:
            return None

        sess.processed_frames = int(processed_frames)
        sess.skipped_frames = int(skipped_frames)
        sess.dropped_frames = int(dropped_frames)
        sess.processed_duration_seconds = round(float(processed_duration_seconds), 2)
        sess.avg_pipeline_fps = round(float(avg_pipeline_fps), 1)
        sess.mean_inference_ms = round(float(mean_inference_ms), 1)
        sess.peak_occupancy_tables = max(sess.peak_occupancy_tables, int(peak_occupancy_tables))
        if status:
            sess.status = status
        if completed:
            sess.completed_at = datetime.now(timezone.utc)

        self.db.commit()
        self.db.refresh(sess)
        return sess

    def get_session(self, session_id: str) -> Optional[VideoProcessingSession]:
        return (
            self.db.query(VideoProcessingSession)
            .filter(VideoProcessingSession.session_id == session_id)
            .first()
        )

    def get_latest_session(self) -> Optional[VideoProcessingSession]:
        return (
            self.db.query(VideoProcessingSession)
            .order_by(desc(VideoProcessingSession.started_at))
            .first()
        )

    def list_sessions(self) -> List[VideoProcessingSession]:
        return (
            self.db.query(VideoProcessingSession)
            .order_by(desc(VideoProcessingSession.started_at))
            .all()
        )

    def delete_session_data(self, session_id: str, include_session_row: bool = True) -> Dict[str, int]:
        """
        Delete ONLY events/snapshots/sessions belonging to `session_id`.
        Never touches LEGACY_SESSION or any other session's historical data.
        """
        if not session_id or session_id == "LEGACY_SESSION":
            raise ValueError("Cannot bulk-delete LEGACY_SESSION or an empty session_id.")

        t_del = self.db.query(TableStateEvent).filter(TableStateEvent.session_id == session_id).delete()
        q_del = self.db.query(QueueSession).filter(QueueSession.session_id == session_id).delete()
        s_del = self.db.query(OccupancySnapshot).filter(OccupancySnapshot.session_id == session_id).delete()
        f_del = self.db.query(FootfallEvent).filter(FootfallEvent.session_id == session_id).delete()
        v_del = 0
        if include_session_row:
            v_del = (
                self.db.query(VideoProcessingSession)
                .filter(VideoProcessingSession.session_id == session_id)
                .delete()
            )
        self.db.commit()
        return {
            "table_events_deleted": t_del,
            "queue_sessions_deleted": q_del,
            "snapshots_deleted": s_del,
            "footfall_events_deleted": f_del,
            "session_rows_deleted": v_del,
        }
