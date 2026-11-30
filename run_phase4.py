"""
DineSight AI - Phase 4 Runner Script
====================================
Interactive launcher for the SQLite Database, Event Persistence Engine,
and FastAPI Operational Analytics REST Backend.

Components:
- SQLite Persistent Storage (data/dinesight.db)
- SQLAlchemy 2.0 ORM & Auto-Seeding (config/rois.json)
- FastAPI ASGI Application with Pydantic v2 validation
- Interactive Swagger UI (/docs) and ReDoc (/redoc)
- Optional Live Video Pipeline integration with SQLite logging (--vision)

Usage:
    python run_phase4.py                         # Launch FastAPI REST backend server
    python run_phase4.py --port 8000             # Custom server port
    python run_phase4.py --vision                # Run CCTV video pipeline with SQLite logging
    python run_phase4.py --check                 # Run quick database and endpoint diagnostic check
"""

import os
import sys
import time
import argparse
import subprocess
from pathlib import Path

# Ensure project root is in sys.path
PROJECT_ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(PROJECT_ROOT))

from backend.app.db.connection import SessionLocal, init_db
from backend.app.repositories.table_repository import TableRepository
from backend.app.repositories.event_repository import EventRepository
from backend.app.repositories.queue_repository import QueueRepository
from backend.app.repositories.analytics_repository import AnalyticsRepository


def run_diagnostics(db_path: str = "data/dinesight.db"):
    """Perform a self-test of the SQLite database and registered tables."""
    print("\n" + "=" * 70)
    print("       DINESIGHT AI - PHASE 4 DATABASE & API DIAGNOSTICS")
    print("=" * 70)
    print(f"Database Path : {db_path}")

    # 1. Initialize schema
    init_db()
    db = SessionLocal()

    try:
        t_repo = TableRepository(db)
        e_repo = EventRepository(db)
        q_repo = QueueRepository(db)
        a_repo = AnalyticsRepository(db)

        # Auto-seed if needed
        active_tables = t_repo.count_active()
        if active_tables == 0:
            roi_path = "config/rois.json"
            if os.path.exists(roi_path):
                t_repo.seed_from_config(roi_path)
                print(f"[Seed] Auto-seeded tables from '{roi_path}'.")
                active_tables = t_repo.count_active()

        tables = t_repo.get_all(active_only=True)
        events, total_events = e_repo.get_events(limit=5)
        footfall, total_footfall = e_repo.get_footfall_events(limit=5)
        queue_stats = q_repo.get_statistics()
        snapshots, total_snapshots = a_repo.get_snapshots(limit=5)

        print("\n[Database Entity Health Check]")
        print(f"  • Configured Tables    : {active_tables} active dining tables")
        for tbl in tables:
            print(f"      - {tbl.id}: '{tbl.table_name}' (Capacity: {tbl.max_capacity})")
        print(f"  • State Events Logged  : {total_events} recorded transitions")
        print(f"  • Footfall Crossings   : {total_footfall} entrance events")
        print(f"  • Queue Completed Waits: {queue_stats.get('total_completed_sessions', 0)} sessions")
        print(f"      - Average Wait     : {queue_stats.get('avg_waiting_seconds', 0.0):.1f}s")
        print(f"  • Occupancy Snapshots  : {total_snapshots} periodic 30s rollups")

        print("\n[Status] Database verification successful. All 5 entities operational.")
        print("=" * 70 + "\n")

    except Exception as e:
        print(f"\n[Error] Database diagnostics failed: {e}", file=sys.stderr)
        sys.exit(1)
    finally:
        db.close()


def main():
    parser = argparse.ArgumentParser(
        description="DineSight AI - Phase 4: SQLite Database & FastAPI REST Backend"
    )
    parser.add_argument(
        "--host",
        type=str,
        default=os.getenv("API_HOST", "127.0.0.1"),
        help="Server host address (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("API_PORT", 8000)),
        help="Server port (default: 8000)",
    )
    parser.add_argument(
        "--reload",
        action="store_true",
        help="Enable Uvicorn auto-reload for development",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Run database diagnostics and entity verification, then exit",
    )
    parser.add_argument(
        "--vision",
        action="store_true",
        help="Concurrently launch the computer vision pipeline with SQLite event logging",
    )
    parser.add_argument(
        "--video",
        type=str,
        default=os.getenv("DEFAULT_VIDEO_SOURCE", "data/sample_videos/restaurant_cctv_sample.mp4"),
        help="Video source path for vision mode",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run vision pipeline headlessly without GUI window",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Max video frames for vision mode (0 = infinite)",
    )

    args = parser.parse_args()

    # Diagnostic check mode
    if args.check:
        run_diagnostics()
        return

    # Vision Pipeline with DB logging mode
    if args.vision:
        print("\n" + "=" * 70)
        print("  DINESIGHT AI - PHASE 4: VISION PIPELINE WITH DATABASE PERSISTENCE")
        print("=" * 70)
        print(f"Video Source : {args.video}")
        print(f"Database     : data/dinesight.db")
        print("=" * 70 + "\n")

        # Invoke run.py in full mode with --db
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "run.py"),
            "--mode", "full",
            "--source", args.video,
            "--db",
        ]
        if args.headless:
            cmd.append("--headless")
        if args.max_frames > 0:
            cmd.extend(["--max-frames", str(args.max_frames)])

        res = subprocess.run(cmd)
        sys.exit(res.returncode)

    # Default: FastAPI Backend REST Server
    print("\n" + "=" * 70)
    print("          DINESIGHT AI - PHASE 4: FASTAPI REST BACKEND")
    print("=" * 70)
    print(f"API Server Base  : http://{args.host}:{args.port}")
    print(f"Interactive Docs : http://{args.host}:{args.port}/docs (Swagger UI)")
    print(f"Alternative Docs : http://{args.host}:{args.port}/redoc (ReDoc)")
    print(f"Health Endpoint  : http://{args.host}:{args.port}/api/health")
    print(f"Table Endpoints  : http://{args.host}:{args.port}/api/tables")
    print(f"Queue Endpoints  : http://{args.host}:{args.port}/api/queue/current")
    print(f"Analytics Center : http://{args.host}:{args.port}/api/analytics/overview")
    print("=" * 70 + "\n")

    try:
        import uvicorn
        uvicorn.run("backend.app.main:app", host=args.host, port=args.port, reload=args.reload)
    except KeyboardInterrupt:
        print("\n[Phase 4] Server stopped.")


if __name__ == "__main__":
    main()
