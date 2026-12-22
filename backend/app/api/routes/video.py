"""
DineSight AI - Video Stream & Testing Control API Routes (Module 4/5: API)
=========================================================================
Endpoints for streaming annotated CCTV frames via MJPEG, retrieving whitelisted
video sources and calibrated ROI floor plans, and controlling pipeline playback.
"""

import json
import os
import time
from typing import Any, Dict, Generator, Optional
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import StreamingResponse
from pydantic import BaseModel, Field
from sqlalchemy.orm import Session

from backend.app.api.dependencies import get_live_service, require_role
from backend.app.api.session_context import resolve_session_context
from backend.app.core.pipeline_worker import VisionPipelineWorker
from backend.app.core.video_catalog import (
    infer_catalog_for_path,
    list_available_sources,
    load_roi_capabilities,
    resolve_video_source,
)
from backend.app.db.connection import get_db
from backend.app.services.live_state_service import LiveStateService

router = APIRouter(prefix="/video", tags=["Video"])

PRESET_SETTINGS: Dict[str, Dict[str, int]] = {
    "accurate": {"imgsz": 640, "frame_skip": 1},
    "balanced": {"imgsz": 480, "frame_skip": 2},
    "fast": {"imgsz": 320, "frame_skip": 3},
}


class StartPipelineRequest(BaseModel):
    """Optional configuration payload for POST /api/video/start."""
    source_id: Optional[str] = Field(
        default=None,
        description="Whitelisted catalog ID (e.g. 'cctv_1796713816471' or 'sample_restaurant')",
    )
    session_id: Optional[str] = Field(
        default=None,
        description="Optional isolated session ID override",
    )
    preset: Optional[str] = Field(
        default=None,
        pattern="^(accurate|balanced|fast)$",
        description="Inference speed/resolution preset",
    )
    loop: Optional[bool] = Field(
        default=False,
        description="Whether to loop video playback after reaching EOF",
    )


def _normalize_polygon(poly: Any, coord_type: str, ref_w: float, ref_h: float):
    if not poly or not isinstance(poly, list):
        return []
    out = []
    for pt in poly:
        if not isinstance(pt, (list, tuple)) or len(pt) < 2:
            continue
        x, y = float(pt[0]), float(pt[1])
        if coord_type != "normalized" and (x > 1.0 or y > 1.0):
            x = x / max(1.0, ref_w)
            y = y / max(1.0, ref_h)
        out.append([round(max(0.0, min(1.0, x)), 4), round(max(0.0, min(1.0, y)), 4)])
    return out


def mjpeg_frame_generator(live_service: LiveStateService) -> Generator[bytes, None, None]:
    """Yield MJPEG boundary frames as they become available from the vision pipeline."""
    boundary = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
    delimiter = b"\r\n"

    while True:
        frame_bytes = live_service.get_latest_frame()
        if frame_bytes:
            yield boundary + frame_bytes + delimiter
            time.sleep(0.033)
        else:
            time.sleep(0.1)


@router.get("/sources", summary="List Validated CCTV Video Sources")
def get_video_sources():
    """Return all whitelisted CCTV video recordings and their calibrated capabilities."""
    sources = list_available_sources()
    return {"sources": sources}


@router.get("/rois", summary="Get Calibrated Normalized ROI Layout for Active/Requested Session")
def get_video_rois(
    session_id: Optional[str] = None,
    live_service: LiveStateService = Depends(get_live_service),
    db: Session = Depends(get_db),
):
    """Return normalized table polygons and zone availability synchronized with the backend ROIs."""
    ctx = resolve_session_context(session_id=session_id, live_service=live_service, db=db)
    roi_path = ctx.get("roi_config_path")
    if not roi_path or not os.path.exists(roi_path):
        # Default to primary CCTV recording if present
        roi_path = (
            "config/rois_1796713816471.json"
            if os.path.exists("config/rois_1796713816471.json")
            else "config/rois.json"
        )

    if not os.path.exists(roi_path):
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="ROI config not found.")

    with open(roi_path, "r", encoding="utf-8") as f:
        raw = json.load(f)

    coord_type = str(raw.get("coordinate_type", "pixel")).lower()
    ref_size = raw.get("reference_resolution") or [raw.get("frame_width", 848), raw.get("frame_height", 480)]
    ref_w = float(ref_size[0]) if isinstance(ref_size, (list, tuple)) and len(ref_size) >= 2 else 848.0
    ref_h = float(ref_size[1]) if isinstance(ref_size, (list, tuple)) and len(ref_size) >= 2 else 480.0

    caps = load_roi_capabilities(roi_path)
    tables = []
    for t in raw.get("tables", []):
        tables.append({
            "id": t["id"],
            "name": t.get("name", t["id"]),
            "max_capacity": int(t.get("max_capacity", t.get("capacity", 2))),
            "polygon": _normalize_polygon(t.get("polygon"), coord_type, ref_w, ref_h),
        })

    def _norm_zone(zone_val):
        if isinstance(zone_val, dict) and zone_val.get("polygon"):
            return _normalize_polygon(zone_val["polygon"], coord_type, ref_w, ref_h)
        if isinstance(zone_val, list):
            return _normalize_polygon(zone_val, coord_type, ref_w, ref_h)
        return None

    return {
        "session_id": ctx.get("session_id"),
        "roi_config_path": roi_path,
        "video_source": raw.get("video_source"),
        "description": raw.get("description"),
        "queue_supported": caps["queue_supported"],
        "entrance_supported": caps["entrance_supported"],
        "queue_unavailable_reason": caps["queue_unavailable_reason"],
        "entrance_unavailable_reason": caps["entrance_unavailable_reason"],
        "tables": tables,
        "queue_polygon": _norm_zone(raw.get("queue")) if caps["queue_supported"] else None,
        "counter_polygon": _norm_zone(raw.get("counter")),
        "entrance_polygon": _norm_zone(raw.get("entrance")) if caps["entrance_supported"] else None,
    }


@router.get("/feed", summary="Live Annotated CCTV Video Stream (MJPEG)")
def get_video_feed(live_service: LiveStateService = Depends(get_live_service)):
    """Stream annotated YOLOv8 + ByteTrack + ROI frames directly to web clients."""
    return StreamingResponse(
        mjpeg_frame_generator(live_service),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@router.get("/status", summary="Video Stream Pipeline Status")
def get_video_status(live_service: LiveStateService = Depends(get_live_service)):
    """Return live status, hardware device, playback progress, and zone capabilities."""
    worker = VisionPipelineWorker.get_instance()
    is_live = live_service.is_pipeline_active()
    runtime = live_service.get_runtime_telemetry()
    is_paused = bool(runtime.get("is_paused", False))
    pipeline_mode = "PAUSED" if is_paused else ("RUNNING" if is_live else "OFFLINE")

    active_src = runtime.get("video_source")
    matched = infer_catalog_for_path(active_src) if active_src else None

    return {
        "is_live": is_live,
        "is_paused": is_paused,
        "pipeline_mode": pipeline_mode,
        "worker_running": worker.is_running(),
        "pipeline_fps": round(live_service._current_fps, 1) if is_live else 0.0,
        "has_frame": live_service.get_latest_frame() is not None,
        "device_name": runtime.get("device_name", "CPU"),
        "use_half": runtime.get("use_half", False),
        "dropped_frames": runtime.get("dropped_frames", 0),
        "reconnect_count": runtime.get("reconnect_count", 0),
        "is_live_source": runtime.get("is_live_source", False),
        "active_session_id": runtime.get("active_session_id"),
        "source_id": matched["source_id"] if matched else None,
        "video_source": active_src,
        "roi_config_path": runtime.get("roi_config_path"),
        "current_frame": runtime.get("current_frame", 0),
        "total_frames": runtime.get("total_frames", 0),
        "processed_frames": runtime.get("processed_frames", 0),
        "skipped_frames": runtime.get("skipped_frames", 0),
        "video_timestamp_sec": runtime.get("video_timestamp_sec", 0.0),
        "video_duration_sec": runtime.get("video_duration_sec", 0.0),
        "progress_pct": runtime.get("progress_pct", 0.0),
        "mean_inference_ms": runtime.get("mean_inference_ms", 0.0),
        "queue_supported": runtime.get("queue_supported", True),
        "entrance_supported": runtime.get("entrance_supported", True),
        "queue_unavailable_reason": runtime.get("queue_unavailable_reason"),
        "entrance_unavailable_reason": runtime.get("entrance_unavailable_reason"),
        "customer_count": runtime.get("customer_count", 0) if is_live else 0,
        "waiter_count": runtime.get("waiter_count", 0) if is_live else 0,
        "unknown_role_count": runtime.get("unknown_role_count", 0) if is_live else 0,
    }


@router.post("/start", summary="Start Background Vision Worker (Owner / Manager)")
def start_vision_pipeline(
    payload: Optional[StartPipelineRequest] = None,
    current_user: dict = Depends(require_role("owner", "manager")),
):
    """Start (or reconfigure and start) the background vision pipeline on a whitelisted video."""
    worker = VisionPipelineWorker.get_instance()

    if payload and (payload.source_id or payload.session_id or payload.preset or payload.loop is not None):
        target_video = worker.video_source
        target_rois = worker.rois_path
        target_session = worker.session_id

        if payload.source_id:
            try:
                resolved = resolve_video_source(payload.source_id)
            except ValueError as e:
                raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(e))
            except FileNotFoundError as e:
                raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=str(e))
            target_video = resolved["video_path"]
            target_rois = resolved["roi_config_path"]
            target_session = payload.session_id or resolved["default_session_id"]
        elif payload.session_id:
            target_session = payload.session_id

        preset_cfg = PRESET_SETTINGS.get(payload.preset or "", {})
        imgsz = preset_cfg.get("imgsz", worker.imgsz)
        frame_skip = preset_cfg.get("frame_skip", worker.frame_skip)
        loop_flag = worker.loop if payload.loop is None else bool(payload.loop)

        if worker.is_running():
            worker.stop()
        worker.configure_source(
            video_source=target_video,
            rois_path=target_rois,
            session_id=target_session,
            imgsz=imgsz,
            frame_skip=frame_skip,
            loop=loop_flag,
        )

    if not worker.is_running():
        worker.start()

    return {
        "status": "started",
        "is_running": worker.is_running(),
        "session_id": worker.session_id,
        "video_source": str(worker.video_source),
        "roi_config_path": worker.rois_path,
        "triggered_by": current_user["username"],
    }


@router.post("/pause", summary="Pause Background Vision Worker (Owner / Manager)")
def pause_vision_pipeline(current_user: dict = Depends(require_role("owner", "manager"))):
    """Pause video frame processing cleanly while keeping state and UI responsive."""
    worker = VisionPipelineWorker.get_instance()
    if not worker.is_running():
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Vision worker is not running.")
    worker.pause()
    return {
        "status": "paused",
        "is_paused": worker.is_paused(),
        "triggered_by": current_user["username"],
    }


@router.post("/resume", summary="Resume Paused Vision Worker (Owner / Manager)")
def resume_vision_pipeline(current_user: dict = Depends(require_role("owner", "manager"))):
    """Resume a paused vision pipeline thread."""
    worker = VisionPipelineWorker.get_instance()
    if not worker.is_running():
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail="Vision worker is not running.")
    worker.resume()
    return {
        "status": "resumed",
        "is_paused": worker.is_paused(),
        "triggered_by": current_user["username"],
    }


@router.post("/restart", summary="Restart Current CCTV Video From Beginning (Owner / Manager)")
def restart_vision_pipeline(current_user: dict = Depends(require_role("owner", "manager"))):
    """Rewind the active CCTV file to frame 0 and reset trackers/state engines cleanly."""
    worker = VisionPipelineWorker.get_instance()
    worker.restart()
    return {
        "status": "restarted",
        "is_running": worker.is_running(),
        "session_id": worker.session_id,
        "triggered_by": current_user["username"],
    }


@router.post("/stop", summary="Stop Background Vision Worker (Owner / Manager)")
def stop_vision_pipeline(current_user: dict = Depends(require_role("owner", "manager"))):
    """Stop the background vision pipeline."""
    worker = VisionPipelineWorker.get_instance()
    if worker.is_running():
        worker.stop()
    return {"status": "stopped", "is_running": worker.is_running(), "triggered_by": current_user["username"]}
