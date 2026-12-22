"""
DineSight AI - FastAPI Application Entrypoint (Module 4: Backend)
=================================================================
Initializes FastAPI, registers CORS middleware, configures startup lifespan
(database schema creation and table seeding), and registers REST API routes.
"""

from contextlib import asynccontextmanager
import os
import sys
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse

# Ensure root directory is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..")))

from backend.app.api.routes import (
    alerts_router,
    analytics_router,
    auth_router,
    crm_admin_router,
    events_router,
    health_router,
    incidents_router,
    intelligence_router,
    queue_router,
    sessions_router,
    supervisor_events_router,
    tables_router,
    video_router,
    video_search_router,
    voice_box_router,
    waiter_metrics_router,
)
from backend.app.core.pipeline_worker import VisionPipelineWorker
from backend.app.core.video_catalog import infer_catalog_for_path
from backend.app.db.connection import SessionLocal, init_db
from backend.app.repositories.table_repository import TableRepository
from backend.app.services.audit_service import seed_srs_defaults
from backend.app.services.auth_service import seed_default_users


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.
    Initializes database schema, auto-seeds physical tables from config/rois.json,
    and optionally starts the background vision pipeline if ENABLE_VISION_PIPELINE is set.
    """
    # 1. Initialize SQLite Database Schema
    init_db()

    # 2. Auto-seed tables and default owner/manager accounts (non-destructive)
    db = SessionLocal()
    try:
        table_repo = TableRepository(db)
        if table_repo.count_active() == 0:
            roi_config = os.getenv(
                "ROI_CONFIG_PATH",
                "config/rois_1796713816471.json" if os.path.exists("config/rois_1796713816471.json") else "config/rois.json",
            )
            if os.path.exists(roi_config):
                table_repo.seed_from_config(roi_config)
                print(f"[DineSight Backend] Auto-seeded tables from '{roi_config}'.")
        # Ensure new CCTV T1-T6 tables are also registered without touching sample tables
        if os.path.exists("config/rois_1796713816471.json") and not table_repo.get_by_id("T1"):
            table_repo.seed_from_config("config/rois_1796713816471.json")
            print("[DineSight Backend] Registered calibrated tables T1-T6 from 'config/rois_1796713816471.json'.")
        seed_default_users(db)
        seed_srs_defaults(db)
    except Exception as e:
        print(f"[DineSight Backend] Warning: Startup seeding skipped: {e}")
    finally:
        db.close()

    # 3. Optional: Automatically start vision worker if enabled via environment
    if os.getenv("ENABLE_VISION_PIPELINE", "0").lower() in ("1", "true", "yes"):
        default_src = (
            "1796713816471.mp4"
            if os.path.exists("1796713816471.mp4")
            else "data/sample_videos/restaurant_cctv_sample.mp4"
        )
        video_src = os.getenv("VISION_VIDEO_SOURCE", default_src)
        matched = infer_catalog_for_path(video_src)
        rois_path = os.getenv("VISION_ROIS_PATH") or (matched["roi_config_path"] if matched else None)
        session_id = os.getenv("VISION_SESSION_ID") or (matched["default_session_id"] if matched else None)
        imgsz = int(os.getenv("VISION_IMGSZ", "640"))
        frame_skip = int(os.getenv("VISION_FRAME_SKIP", "1"))
        loop_flag = os.getenv("VISION_LOOP", "0").lower() in ("1", "true", "yes")
        worker = VisionPipelineWorker.get_instance(
            video_source=video_src,
            rois_path=rois_path,
            session_id=session_id,
            imgsz=imgsz,
            frame_skip=frame_skip,
            loop=loop_flag,
        )
        worker.start()
        print(
            f"[DineSight Backend] Auto-started background vision worker on: {video_src} "
            f"(session={worker.session_id}, rois={worker.rois_path}, imgsz={imgsz}, skip={frame_skip})"
        )

    yield  # Application runs and serves requests

    # Shutdown logic
    worker = VisionPipelineWorker.get_instance()
    if worker.is_running():
        worker.stop()
        print("[DineSight Backend] Background vision worker stopped.")
    print("[DineSight Backend] Shutdown complete.")


# Initialize FastAPI Application
app = FastAPI(
    title="DineSight AI — Operational Analytics API",
    description=(
        "Production REST API and operational analytics backend for DineSight AI. "
        "Exposes real-time dining table occupancies, queue waiting times, "
        "customer footfall telemetry, and historical restaurant analytics."
    ),
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc",
    lifespan=lifespan,
)

# Enable CORS for web clients (e.g. Phase 5 React / Vite dashboard)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Register API Routers
app.include_router(health_router, prefix="/api")
app.include_router(auth_router, prefix="/api")
app.include_router(alerts_router, prefix="/api")
app.include_router(tables_router, prefix="/api")
app.include_router(events_router, prefix="/api")
app.include_router(intelligence_router, prefix="/api")
app.include_router(queue_router, prefix="/api")
app.include_router(sessions_router, prefix="/api")
app.include_router(analytics_router, prefix="/api")
app.include_router(video_router, prefix="/api")
app.include_router(supervisor_events_router, prefix="/api")
app.include_router(waiter_metrics_router, prefix="/api")
app.include_router(video_search_router, prefix="/api")
app.include_router(incidents_router, prefix="/api")
app.include_router(crm_admin_router, prefix="/api")
app.include_router(voice_box_router, prefix="/api")


@app.get("/", summary="Root Index")
def root_index():
    """Root endpoint welcoming visitors and directing to interactive documentation."""
    return JSONResponse({
        "project": "DineSight AI",
        "service": "Operational Analytics Backend",
        "version": "1.0.0",
        "docs_url": "/docs",
        "health_url": "/api/health",
        "status": "online",
    })
