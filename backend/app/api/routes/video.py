"""
DineSight AI - Video Stream API Routes (Module 4/5: API)
========================================================
Endpoints for streaming annotated CCTV frames to the React web dashboard
via standard multipart/x-mixed-replace (MJPEG).
"""

import time
from typing import Generator
from fastapi import APIRouter, Depends, HTTPException, status
from fastapi.responses import JSONResponse, StreamingResponse

from backend.app.api.dependencies import get_live_service
from backend.app.core.pipeline_worker import VisionPipelineWorker
from backend.app.services.live_state_service import LiveStateService

router = APIRouter(prefix="/video", tags=["Video"])


def mjpeg_frame_generator(live_service: LiveStateService) -> Generator[bytes, None, None]:
    """Yield MJPEG boundary frames as they become available from the vision pipeline."""
    boundary = b"--frame\r\nContent-Type: image/jpeg\r\n\r\n"
    delimiter = b"\r\n"

    while True:
        frame_bytes = live_service.get_latest_frame()
        if frame_bytes:
            yield boundary + frame_bytes + delimiter
            time.sleep(0.033)  # Approx 30 FPS cap
        else:
            time.sleep(0.1)


@router.get("/feed", summary="Live Annotated CCTV Video Stream (MJPEG)")
def get_video_feed(live_service: LiveStateService = Depends(get_live_service)):
    """
    Streams the live annotated computer vision feed (YOLOv8 bounding boxes,
    ByteTrack IDs, table occupancy boundaries, and queue timers) directly to web clients.
    """
    return StreamingResponse(
        mjpeg_frame_generator(live_service),
        media_type="multipart/x-mixed-replace; boundary=frame",
    )


@router.get("/status", summary="Video Stream Pipeline Status")
def get_video_status(live_service: LiveStateService = Depends(get_live_service)):
    """Return whether the computer vision worker is actively processing frames."""
    worker = VisionPipelineWorker.get_instance()
    is_live = live_service.is_pipeline_active()
    return {
        "is_live": is_live,
        "worker_running": worker.is_running(),
        "pipeline_fps": live_service._current_fps if is_live else 0.0,
        "has_frame": live_service.get_latest_frame() is not None,
    }


@router.post("/start", summary="Start Background Vision Worker")
def start_vision_pipeline():
    """Start the background vision pipeline processing the CCTV video."""
    worker = VisionPipelineWorker.get_instance()
    if not worker.is_running():
        worker.start()
    return {"status": "started", "is_running": worker.is_running()}


@router.post("/stop", summary="Stop Background Vision Worker")
def stop_vision_pipeline():
    """Stop the background vision pipeline."""
    worker = VisionPipelineWorker.get_instance()
    if worker.is_running():
        worker.stop()
    return {"status": "stopped", "is_running": worker.is_running()}
