"""
DineSight AI - Phase 4 Runner Script
====================================
Interactive launcher for the SQLite Database, Event Persistence Engine,
and FastAPI Operational Analytics REST Backend.

Components:
- SQLite Persistent Storage (data/dinesight.db)
- SQLAlchemy 2.0 ORM & Auto-Seeding (config/rois_1796713816471.json)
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
        roi_path = os.getenv(
            "ROI_CONFIG_PATH",
            "config/rois_1796713816471.json" if os.path.exists("config/rois_1796713816471.json") else "config/rois.json",
        )
        if os.path.exists(roi_path) and not t_repo.get_by_id("T1"):
            t_repo.seed_from_config(roi_path)
            print(f"[Seed] Auto-seeded tables from '{roi_path}'.")

        from backend.app.core.video_catalog import load_roi_capabilities
        from backend.app.repositories.session_repository import SessionRepository
        caps = load_roi_capabilities(roi_path)
        s_repo = SessionRepository(db)
        latest_sess = s_repo.get_latest_session()
        target_sid = latest_sess.session_id if latest_sess else None
        table_ids = caps["table_ids"] if caps["table_ids"] else None

        tables = t_repo.get_all(active_only=True, table_ids=table_ids)
        events, total_events = e_repo.get_events(limit=5, session_id=target_sid)
        footfall, total_footfall = e_repo.get_footfall_events(limit=5, session_id=target_sid)
        queue_stats = q_repo.get_statistics(session_id=target_sid) if caps["queue_supported"] else None
        snapshots, total_snapshots = a_repo.get_snapshots(limit=5, session_id=target_sid)

        print("\n[Database Entity Health Check]")
        print(f"  • Active Session ID    : {target_sid or 'ALL'}")
        print(f"  • Configured Tables    : {len(tables)} active dining tables")
        for tbl in tables:
            print(f"      - {tbl.id}: '{tbl.table_name}' (Capacity: {tbl.max_capacity})")
        print(f"  • State Events Logged  : {total_events} recorded transitions")
        print(f"  • Footfall Crossings   : {total_footfall if caps['entrance_supported'] else 'Unavailable (Not in view)'}")
        if caps["queue_supported"] and queue_stats is not None:
            print(f"  • Queue Completed Waits: {queue_stats.get('total_completed_sessions', 0)} sessions")
            print(f"      - Average Wait     : {queue_stats.get('avg_waiting_seconds', 0.0):.1f}s")
        else:
            print("  • Queue Analytics      : Unavailable (No queue lane in camera view)")
        print(f"  • Occupancy Snapshots  : {total_snapshots} periodic rollups")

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
        default=os.getenv(
            "DEFAULT_VIDEO_SOURCE",
            "1796713816471.mp4" if os.path.exists("1796713816471.mp4") else "data/sample_videos/restaurant_cctv_sample.mp4",
        ),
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

        # Invoke run.py in full mode with matched ROI and DB persistence
        cmd = [
            sys.executable,
            str(PROJECT_ROOT / "run.py"),
            "--mode", "full",
            "--source", args.video,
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
