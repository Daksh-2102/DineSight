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
    analytics_router,
    events_router,
    health_router,
    queue_router,
    tables_router,
)
from backend.app.db.connection import SessionLocal, init_db
from backend.app.repositories.table_repository import TableRepository


@asynccontextmanager
async def lifespan(app: FastAPI):
    """
    Application lifespan manager.
    Initializes database schema and auto-seeds physical tables from config/rois.json.
    """
    # 1. Initialize SQLite Database Schema
    init_db()

    # 2. Auto-seed tables from config/rois.json if database is currently empty
    db = SessionLocal()
    try:
        table_repo = TableRepository(db)
        if table_repo.count_active() == 0:
            roi_config = os.getenv("ROI_CONFIG_PATH", "config/rois.json")
            if os.path.exists(roi_config):
                table_repo.seed_from_config(roi_config)
                print(f"[DineSight Backend] Auto-seeded tables from '{roi_config}'.")
    except Exception as e:
        print(f"[DineSight Backend] Warning: Startup table seeding skipped: {e}")
    finally:
        db.close()

    yield  # Application runs and serves requests

    # Shutdown logic (if any cleanup is required)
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
app.include_router(tables_router, prefix="/api")
app.include_router(events_router, prefix="/api")
app.include_router(queue_router, prefix="/api")
app.include_router(analytics_router, prefix="/api")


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
