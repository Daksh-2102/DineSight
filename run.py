"""
DineSight AI - Master Integrated Application Runner
===================================================
Unifies all completed project phases into a single interactive demonstration:
- Phase 1: OpenCV Video Ingestion & Frame Sampling.
- Phase 2: YOLOv8 Object Detection & ByteTrack Persistent Tracking.
- Phase 3: Spatial ROI Mapping, Table-State Recognition (Vacant/Occupied/Dining),
           and Entrance Queue Monitoring.
- Phase 4: SQLite Database Persistence, Event Adapter, and FastAPI REST Backend.
- Phase 5: React Web Dashboard, Real-Time Polling, and Live Video Stream.

Modes:
    1. 'fullstack' (Recommended): Start ALL phases: Video + YOLO + ByteTrack + DB + API + React Dashboard.
    2. 'phase5' / 'dashboard'   : Start Phase 5 React Web Dashboard + FastAPI Backend.
    3. 'phase4' / 'api'         : Start Phase 4 FastAPI REST API & SQLite Database Backend.
    4. 'phase3' / 'full'        : Phase 1-3 Computer Vision pipeline with desktop GUI window.
    5. 'phase2' / 'track'       : Video + YOLOv8 + ByteTrack IDs.
    6. 'detect'                 : Video + YOLOv8 Bounding Boxes only.
    7. 'phase1' / 'raw'         : Baseline Video Ingestion without AI.

Usage:
    python run.py --mode fullstack         # Launch full system (Vision + DB + API + Dashboard)
    python run.py --mode phase5            # Launch Phase 5 React Web Dashboard
    python run.py --mode phase4            # Launch Phase 4 FastAPI Backend
    python run.py --mode phase3            # Launch Phase 3 CV Pipeline (Desktop Window)
    python run.py --mode phase2            # Launch Phase 2 Tracking
    python run.py --mode phase1            # Launch Phase 1 Video Ingestion
    python run.py                          # Default: Full CV desktop pipeline
    python run.py --source 0               # Run on live laptop webcam
"""

import os
import sys
import time
import argparse
from typing import Dict, Optional, Union
import cv2
import numpy as np
from dotenv import load_dotenv

# Ensure root directory is in sys.path
sys.path.insert(0, os.path.abspath(os.path.dirname(__file__)))

from backend.app.core.video_reader import VideoReader
from backend.app.core.detector import YOLODetector
from backend.app.core.tracker import ByteTracker
from backend.app.core.roi_manager import ROIManager
from backend.app.core.state_engine import TableStateEngine
from backend.app.core.queue_monitor import QueueMonitor
from backend.app.core.entrance_monitor import EntranceMonitor


def draw_master_hud(
    frame: np.ndarray,
    mode: str,
    frame_idx: int,
    total_frames: int,
    pipeline_fps: float,
    inf_time_ms: float,
    device_name: str,
    count: int,
    total_unique: int,
    table_states: Optional[Dict[str, str]] = None,
    queue_metrics: Optional[Dict] = None,
    entrance_metrics: Optional[Dict] = None,
    frame_skip: int = 1,
    paused: bool = False,
) -> None:
    """
    Render a clean, responsive, multi-card glassmorphism HUD dashboard.
    Scales dynamically to fit any resolution without text overlapping or clipping.
    """
    h, w = frame.shape[:2]
    header_h = 68

    # --- Header Glass Background ---
    overlay_top = frame.copy()
    cv2.rectangle(overlay_top, (0, 0), (w, header_h), (14, 18, 24), -1)
    cv2.addWeighted(overlay_top, 0.90, frame, 0.10, 0, frame)

    # Accent bottom divider line
    cv2.line(frame, (0, header_h - 1), (w, header_h - 1), (35, 48, 64), 1, cv2.LINE_AA)

    mode_label = {
        "raw": "RAW INGESTION",
        "detect": "YOLO DETECTION",
        "track": "BYTETRACK",
        "full": "FULL ANALYTICS",
    }.get(mode.lower(), mode.upper())

    # --- 1. Left Section: Branding & System State ---
    cv2.putText(
        frame,
        "DINESIGHT AI",
        (14, 25),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.54,
        (0, 215, 255),
        2,
        cv2.LINE_AA,
    )

    # Mode pill badge
    (mw, mh), _ = cv2.getTextSize(mode_label, cv2.FONT_HERSHEY_SIMPLEX, 0.36, 1)
    cv2.rectangle(frame, (142, 12), (142 + mw + 10, 12 + mh + 9), (28, 38, 52), -1)
    cv2.rectangle(frame, (142, 12), (142 + mw + 10, 12 + mh + 9), (0, 215, 255), 1)
    cv2.putText(
        frame,
        mode_label,
        (147, 12 + mh + 4),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        (0, 215, 255),
        1,
        cv2.LINE_AA,
    )

    # Subline: Device, FPS, Sampling, Frame
    inf_fps = (1000.0 / inf_time_ms) if inf_time_ms > 0 else 0.0
    sys_info = f"{device_name}  |  {pipeline_fps:.1f} FPS ({inf_time_ms:.1f}ms)  |  1/{frame_skip}  |  F:{frame_idx}/{total_frames}"
    cv2.putText(
        frame,
        sys_info,
        (14, 52),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.35,
        (165, 175, 190),
        1,
        cv2.LINE_AA,
    )

    # --- 2. Center Section: Dining Room Occupancy Card ---
    if mode == "full" and table_states is not None:
        total_tbl = len(table_states)
        dining_cnt = sum(1 for s in table_states.values() if s == "DINING")
        waiting_cnt = sum(1 for s in table_states.values() if s in ("WAITING_FOR_FOOD", "ESTIMATED_WAITING"))
        occupied_cnt = sum(1 for s in table_states.values() if s not in ("VACANT", "NONE"))
        vacant_cnt = total_tbl - occupied_cnt
        occ_pct = int((occupied_cnt / total_tbl) * 100) if total_tbl > 0 else 0

        card_cx = int(w * 0.40) if w >= 800 else int(w * 0.38)
        cv2.putText(
            frame,
            f"TABLES: {occupied_cnt}/{total_tbl} ({occ_pct}%) Seated",
            (card_cx, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.42,
            (240, 240, 240),
            1,
            cv2.LINE_AA,
        )

        status_breakdown = f"{dining_cnt} Dining  |  {waiting_cnt} Waiting  |  {vacant_cnt} Vacant"
        cv2.putText(
            frame,
            status_breakdown,
            (card_cx, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (140, 220, 170),
            1,
            cv2.LINE_AA,
        )
    elif mode == "track":
        card_cx = int(w * 0.40)
        cv2.putText(frame, f"ACTIVE PERSONS: {count}", (card_cx, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(frame, f"TOTAL OBSERVED: {total_unique}", (card_cx, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (140, 220, 170), 1, cv2.LINE_AA)
    elif mode == "detect":
        card_cx = int(w * 0.40)
        cv2.putText(frame, f"DETECTED PERSONS: {count}", (card_cx, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (240, 240, 240), 1, cv2.LINE_AA)
        cv2.putText(frame, "YOLOv8 Real-Time Inference", (card_cx, 52), cv2.FONT_HERSHEY_SIMPLEX, 0.36, (140, 220, 170), 1, cv2.LINE_AA)

    # --- 3. Right Section: Service & Footfall Operations Card ---
    if mode == "full":
        right_x = max(int(w * 0.70), w - 265)
        q_len = (queue_metrics or {}).get("current_queue_length", 0)
        ent_in = (entrance_metrics or {}).get("total_entries", 0)
        ent_out = (entrance_metrics or {}).get("total_exits", 0)
        ent_net = (entrance_metrics or {}).get("net_occupants", 0)

        cv2.putText(
            frame,
            f"QUEUE: {q_len} waiting  |  PEOPLE: {count}",
            (right_x, 25),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            (255, 215, 140),
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            frame,
            f"FOOTFALL: IN {ent_in}  |  OUT {ent_out}  (Net {ent_net})",
            (right_x, 52),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.36,
            (200, 220, 255),
            1,
            cv2.LINE_AA,
        )

    # --- 4. Footer Bar ---
    footer_h = 26
    overlay_bot = frame.copy()
    cv2.rectangle(overlay_bot, (0, h - footer_h), (w, h), (14, 18, 24), -1)
    cv2.addWeighted(overlay_bot, 0.90, frame, 0.10, 0, frame)
    cv2.line(frame, (0, h - footer_h), (w, h - footer_h), (35, 48, 64), 1, cv2.LINE_AA)

    # Status indicator dot + text
    status_str = "PAUSED [SPACE to resume]" if paused else "ACTIVE [SPACE to pause]"
    status_col = (0, 165, 255) if paused else (0, 255, 127)
    cv2.circle(frame, (20, h - footer_h // 2), 4, status_col, -1, cv2.LINE_AA)
    cv2.putText(
        frame,
        status_str,
        (30, h - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.36,
        status_col,
        1,
        cv2.LINE_AA,
    )

    tips = "[SPACE]: Pause  |  [r]: Reset  |  [+/-]: Sampling  |  [m]: Mode  |  [q]: Quit"
    (tip_w, _), _ = cv2.getTextSize(tips, cv2.FONT_HERSHEY_SIMPLEX, 0.35, 1)
    cv2.putText(
        frame,
        tips,
        (max(int(w * 0.40), w - tip_w - 15), h - 8),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.35,
        (160, 170, 180),
        1,
        cv2.LINE_AA,
    )


def main():
    load_dotenv()

    default_vid = os.getenv(
        "DEFAULT_VIDEO_SOURCE",
        "1796713816471.mp4" if os.path.exists("1796713816471.mp4") else "data/sample_videos/restaurant_cctv_sample.mp4",
    )
    if not os.path.exists(default_vid):
        default_vid = "data/sample_videos/restaurant_cctv_sample.mp4"
    if not os.path.exists(default_vid):
        default_vid = "data/sample_videos/pedestrians_surveillance.mp4"

    parser = argparse.ArgumentParser(
        description="DineSight AI - Master Project Runner"
    )
    parser.add_argument(
        "--mode",
        type=str,
        default="full",
        choices=[
            "raw", "detect", "track", "full", "api", "dashboard", "frontend", "fullstack", "all",
            "phase1", "phase2", "phase3", "phase4", "phase5",
        ],
        help="Operation mode: 'fullstack' (Phases 1-5), 'phase5'/'dashboard', 'phase4'/'api', 'phase3'/'full', 'phase2'/'track', 'phase1'/'raw'",
    )
    parser.add_argument(
        "--host",
        type=str,
        default=os.getenv("API_HOST", "127.0.0.1"),
        help="FastAPI / Dashboard host address (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--port",
        type=int,
        default=int(os.getenv("API_PORT", 8000)),
        help="FastAPI server port (default: 8000)",
    )
    parser.add_argument(
        "--frontend-port",
        type=int,
        default=int(os.getenv("FRONTEND_PORT", 5173)),
        help="React Vite development server port (default: 5173)",
    )
    parser.add_argument(
        "--with-backend",
        action="store_true",
        help="Automatically launch the FastAPI backend server when starting the dashboard",
    )
    parser.add_argument(
        "--vision",
        action="store_true",
        help="Automatically start the computer vision video pipeline in background and stream to dashboard",
    )
    parser.add_argument(
        "--source",
        type=str,
        default=default_vid,
        help="Path to video file, webcam index (e.g. 0), or RTSP URL",
    )
    parser.add_argument(
        "--model",
        type=str,
        default="data/models/yolov8n.pt",
        help="Path to YOLO weights (.pt)",
    )
    parser.add_argument(
        "--rois",
        type=str,
        default=None,
        help="Path to ROI configuration file (auto-inferred from --source if omitted)",
    )
    parser.add_argument(
        "--session-id",
        type=str,
        default=None,
        help="Isolated SQLite test-session ID (auto-inferred from --source if omitted)",
    )
    parser.add_argument(
        "--conf",
        type=float,
        default=0.25,
        help="Confidence threshold for person detection (default: 0.25)",
    )
    parser.add_argument(
        "--iou",
        type=float,
        default=0.50,
        help="IoU threshold for NMS bounding box suppression (default: 0.50)",
    )
    parser.add_argument(
        "--imgsz",
        type=int,
        default=640,
        help="Inference image size (e.g. 640 or 800, default: 640)",
    )
    parser.add_argument(
        "--tracker-config",
        type=str,
        default="config/bytetrack_dinesight.yaml" if os.path.exists("config/bytetrack_dinesight.yaml") else "bytetrack.yaml",
        help="Path to ByteTrack YAML configuration file",
    )
    parser.add_argument(
        "--assoc-mode",
        type=str,
        default="hybrid",
        choices=["hybrid", "bbox_overlap", "bottom_center", "center"],
        help="Spatial association mode for mapping persons to tables: 'hybrid' (default), 'bbox_overlap', 'bottom_center'",
    )
    parser.add_argument(
        "--width",
        type=int,
        default=int(os.getenv("FRAME_WIDTH", 1280)),
        help="Target frame width in pixels",
    )
    parser.add_argument(
        "--height",
        type=int,
        default=int(os.getenv("FRAME_HEIGHT", 720)),
        help="Target frame height in pixels",
    )
    parser.add_argument(
        "--skip",
        type=int,
        default=int(os.getenv("FRAME_SKIP_INTERVAL", 1)),
        help="Frame skip interval (1 = all frames, 2 = every 2nd frame)",
    )
    parser.add_argument(
        "--device",
        type=str,
        default=None,
        help="Inference device: 'cpu', 'cuda', or None (auto-detect)",
    )
    parser.add_argument(
        "--tableware",
        action="store_true",
        help="Enable COCO tableware detection (bottles, cups, bowls) for dining activity heuristics",
    )
    parser.add_argument(
        "--no-loop",
        action="store_true",
        help="Disable automatic looping when video ends",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run without displaying a graphical window (useful for benchmarking)",
    )
    parser.add_argument(
        "--preset",
        type=str,
        default=None,
        choices=["fast", "balanced", "accurate"],
        help="Runtime optimization preset: 'fast' (imgsz=480, skip=2), 'balanced' (640, skip=1), 'accurate' (800, skip=1)",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Maximum frames to process before exiting (0 = infinite)",
    )

    args = parser.parse_args()

    if args.preset == "fast":
        args.imgsz = 480
        args.skip = max(2, args.skip)
    elif args.preset == "balanced":
        args.imgsz = 640
    elif args.preset == "accurate":
        args.imgsz = 800

    # Auto-resolve matched ROI config and isolated session ID from --source
    from backend.app.core.video_catalog import infer_catalog_for_path, load_roi_capabilities
    matched_catalog = infer_catalog_for_path(str(args.source))
    if not args.rois:
        args.rois = matched_catalog["roi_config_path"] if matched_catalog else "config/rois.json"
    if not args.session_id:
        args.session_id = matched_catalog["default_session_id"] if matched_catalog else "LEGACY_SESSION"
    caps = load_roi_capabilities(args.rois)

    # Map friendly phase aliases to internal execution modes
    mode_aliases = {
        "phase1": "raw",
        "phase2": "track",
        "phase3": "full",
        "phase4": "api",
        "phase5": "dashboard",
    }
    mode = mode_aliases.get(args.mode.lower(), args.mode.lower())

    # Enable background vision pipeline if requested
    enable_vision = args.vision or mode in ("fullstack", "all")
    if enable_vision:
        os.environ["ENABLE_VISION_PIPELINE"] = "1"
        os.environ["VISION_VIDEO_SOURCE"] = str(args.source)
        os.environ["VISION_ROIS_PATH"] = str(args.rois)
        os.environ["VISION_SESSION_ID"] = str(args.session_id)
        os.environ["VISION_IMGSZ"] = str(args.imgsz)
        os.environ["VISION_FRAME_SKIP"] = str(args.skip)
        os.environ["VISION_LOOP"] = "0" if args.no_loop else "1"

    # Phase 4 API Server Mode
    if mode == "api":
        print("\n" + "=" * 70)
        print("          DINESIGHT AI - FASTAPI BACKEND SERVER")
        print("=" * 70)
        print(f"Server Host   : http://{args.host}:{args.port}")
        print(f"Swagger Docs  : http://{args.host}:{args.port}/docs")
        print(f"ReDoc Docs    : http://{args.host}:{args.port}/redoc")
        print(f"Vision Stream : {'ENABLED (Video -> DB + Stream)' if enable_vision else 'OFFLINE (Run with --vision to enable)'}")
        print("=" * 70 + "\n")
        import uvicorn
        uvicorn.run("backend.app.main:app", host=args.host, port=args.port, reload=False)
        return

    # Phase 5 React Web Dashboard / Full-Stack Mode
    if mode in ("dashboard", "frontend", "fullstack", "all"):
        print("\n" + "=" * 70)
        print("     DINESIGHT AI - FULL-STACK RESTAURANT OPERATIONS SYSTEM")
        print("=" * 70)
        print(f"Dashboard URL : http://{args.host}:{args.frontend_port}")
        print(f"FastAPI Server: http://{args.host}:{args.port}")
        print(f"Vision Engine : {'ACTIVE (YOLOv8 + ByteTrack Stream)' if enable_vision else 'OFFLINE (Use --mode fullstack to enable)'}")
        print("=" * 70 + "\n")
        import subprocess
        import socket
        backend_proc = None

        def is_port_busy(h, p):
            try:
                with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
                    s.settimeout(0.6)
                    return s.connect_ex((h, p)) == 0
            except Exception:
                return False

        if is_port_busy(args.host, args.port):
            print(f"[Phase 5] Active backend detected on http://{args.host}:{args.port}. Reusing running service.")
        else:
            print(f"[Phase 5] No active backend detected on port {args.port}.")
            print(f"[Phase 5] Auto-launching background FastAPI backend on http://{args.host}:{args.port}...")
            backend_cmd = [sys.executable, __file__, "--mode", "api", "--host", args.host, "--port", str(args.port)]
            if enable_vision:
                backend_cmd.extend([
                    "--vision",
                    "--source", str(args.source),
                    "--rois", str(args.rois),
                    "--session-id", str(args.session_id),
                    "--imgsz", str(args.imgsz),
                    "--skip", str(args.skip),
                ])
                if args.no_loop:
                    backend_cmd.append("--no-loop")
            backend_proc = subprocess.Popen(backend_cmd)
            # Wait actively until FastAPI binds port (cold PyTorch import takes ~4s)
            deadline = time.time() + 18.0
            while time.time() < deadline:
                if is_port_busy(args.host, args.port):
                    print(f"[Phase 5] FastAPI backend is ready on http://{args.host}:{args.port}.")
                    break
                if backend_proc.poll() is not None:
                    print(f"[Phase 5] Warning: Backend process exited early with code {backend_proc.returncode}.")
                    break
                time.sleep(0.4)
        try:
            frontend_dir = os.path.join(os.path.dirname(__file__), "frontend")
            subprocess.run(
                ["npm", "run", "dev", "--", "--host", args.host, "--port", str(args.frontend_port)],
                cwd=frontend_dir,
                shell=True,
            )
        except KeyboardInterrupt:
            print("\n[Phase 5] Stopping React Web Dashboard...")
        finally:
            if backend_proc:
                print("[Phase 5] Shutting down background FastAPI backend...")
                backend_proc.terminate()
                backend_proc.wait(timeout=3)
        return

    source_val: Union[str, int] = int(args.source) if args.source.isdigit() else args.source

    print("\n" + "=" * 70)
    print("             DINESIGHT AI - MASTER APPLICATION RUNNER")
    print("=" * 70)
    print(f"Active Mode  : {args.mode.upper()}")
    print(f"Video Source : {source_val}")

    # 1. Initialize Video Ingestion (Phase 1)
    try:
        reader = VideoReader(
            source=source_val,
            target_size=(args.width, args.height),
            frame_skip=args.skip,
            loop=not args.no_loop,
        )
    except FileNotFoundError as e:
        print(f"\n[Error] {e}", file=sys.stderr)
        sys.exit(1)

    # 2. Lazy Initialization for Phase 2 & 3 Components
    detector = None
    tracker = None
    roi_manager = None
    state_engine = None
    queue_monitor = None
    entrance_monitor = None
    device_name = "CPU"

    # Always initialize ROI and state engines for full mode
    if os.path.exists(args.rois):
        try:
            roi_manager = ROIManager(
                config_path=args.rois,
                point_mode="bottom_center",
                association_mode=args.assoc_mode,
            )
            table_ids = list(roi_manager.tables.keys())
            state_engine = TableStateEngine(table_ids=table_ids)
            queue_monitor = QueueMonitor() if caps["queue_supported"] else None
            tripwire_line = None
            if caps["entrance_supported"] and roi_manager.entrance_region and roi_manager.entrance_region.tripwire_normalized:
                tripwire_line = roi_manager.entrance_region.tripwire_normalized
            entrance_monitor = EntranceMonitor(tripwire_line=tripwire_line) if caps["entrance_supported"] else None
        except Exception as e:
            print(f"[Warning] Could not initialize ROIManager: {e}")

    # Phase 4 Database Event Adapter (only active for full analytics mode)
    db_session = None
    event_adapter = None
    base_ts_utc = None
    peak_occupied_seen = 0
    if mode == "full":
        try:
            from datetime import datetime, timezone
            from backend.app.db.connection import SessionLocal, init_db
            from backend.app.repositories.session_repository import SessionRepository
            from backend.app.services.event_adapter import PipelineEventAdapter
            init_db()
            db_session = SessionLocal()
            base_ts_utc = datetime.now(timezone.utc)
            event_adapter = PipelineEventAdapter(
                db=db_session,
                snapshot_interval_sec=10.0,
                session_id=args.session_id,
                queue_supported=caps["queue_supported"],
                entrance_supported=caps["entrance_supported"],
                base_timestamp_utc=base_ts_utc,
            )
            if roi_manager:
                event_adapter.seed_tables_if_needed(args.rois)
            sess_repo = SessionRepository(db_session)
            if args.session_id != "LEGACY_SESSION":
                sess_repo.delete_session_data(args.session_id, include_session_row=False)
            sess_repo.upsert_session(
                session_id=args.session_id,
                video_source=str(args.source),
                roi_config_path=str(args.rois),
                queue_supported=caps["queue_supported"],
                entrance_supported=caps["entrance_supported"],
                source_fps=reader.source_fps or 0.0,
                total_frames=reader.total_frames,
                duration_seconds=(reader.total_frames / reader.source_fps) if (reader.total_frames > 0 and reader.source_fps > 0) else 0.0,
                status="RUNNING",
            )
        except Exception as e:
            print(f"[Warning] Could not initialize database event adapter: {e}")

    meta = reader.get_metadata()
    print(f"Resolution   : {meta['target_resolution']}\n")
    print("Keyboard Shortcuts:")
    print("  [SPACE] / [p] : Pause / Resume")
    print("  [r]           : Restart video and reset state engines")
    print("  [+] / [-]     : Dynamically adjust frame sampling")
    print("  [m]           : Live cycle modes (RAW -> DETECT -> TRACK -> FULL)")
    print("  [q] or [ESC]  : Quit\n")

    window_name = "DineSight AI - Master Application"
    if not args.headless:
        cv2.namedWindow(window_name, cv2.WINDOW_NORMAL)
        cv2.resizeWindow(window_name, args.width, args.height)

    delay_ms = max(1, int(1000.0 / (reader.source_fps or 30.0)))
    paused = False
    current_frame: Optional[np.ndarray] = None
    current_mode = mode
    current_idx = 0

    try:
        while True:
            now = time.time()

            if not paused:
                success, frame, current_idx = reader.read_frame()
                if not success or frame is None:
                    print("\n[DineSight AI] Video playback completed.")
                    break
                current_frame = frame
            else:
                time.sleep(0.03)

            if current_frame is not None:
                annotated = current_frame.copy()
                count = 0
                total_unique = 0
                inf_time_ms = 0.0
                table_states = {}
                queue_metrics = {}
                entrance_metrics = {}

                # Mode branching
                if current_mode == "detect":
                    if detector is None:
                        detector = YOLODetector(
                            model_path=args.model,
                            conf_threshold=args.conf,
                            iou_threshold=args.iou,
                            imgsz=args.imgsz,
                            target_classes=[0],
                            device=args.device,
                        )
                    dets = detector.detect(current_frame)
                    annotated = detector.draw_detections(annotated, dets)
                    count = len(dets)
                    inf_time_ms = detector.last_inference_time_ms
                    device_name = detector.device_name

                elif current_mode in ("track", "full"):
                    if tracker is None:
                        include_tw = (current_mode == "full" or args.tableware)
                        tracker = ByteTracker(
                            model_path=args.model,
                            conf_threshold=args.conf,
                            tracker_type=args.tracker_config,
                            imgsz=args.imgsz,
                            include_tableware=include_tw,
                            device=args.device,
                        )
                    trks = tracker.update(current_frame)
                    inf_time_ms = tracker.last_track_time_ms
                    device_name = tracker.device_name

                    if current_mode == "full" and roi_manager and state_engine:
                        video_now_sec = (
                            current_idx / reader.source_fps
                            if (reader.source_fps and reader.source_fps > 0 and current_idx > 0)
                            else now
                        )
                        h, w = current_frame.shape[:2]
                        # Separate person tracks from tableware items
                        person_trks, tableware_items = ByteTracker.separate_tracks(trks)
                        count = len(person_trks)
                        total_unique = tracker.total_unique_tracks_seen

                        spatial_map = roi_manager.associate_tracks(person_trks, frame_width=w, frame_height=h)
                        table_tableware = roi_manager.associate_tableware(tableware_items, frame_width=w, frame_height=h)

                        table_states = state_engine.update(
                            spatial_map["tables"],
                            table_tableware=table_tableware,
                            now=video_now_sec,
                        )
                        occ_cnt_now = sum(
                            1 for st in table_states.values() if st not in ("VACANT", "NONE", "UNKNOWN")
                        )
                        peak_occupied_seen = max(peak_occupied_seen, occ_cnt_now)
                        if queue_monitor and caps["queue_supported"]:
                            queue_metrics = queue_monitor.update(
                                queue_tracks=spatial_map["queue"],
                                counter_tracks=spatial_map.get("counter", []),
                                now=video_now_sec,
                            )
                        else:
                            queue_metrics = {"available": False, "current_queue_length": None}

                        if entrance_monitor and caps["entrance_supported"]:
                            e_poly = roi_manager.entrance_region.get_pixel_polygon(w, h) if roi_manager.entrance_region else None
                            entrance_metrics = entrance_monitor.update(
                                tracks=person_trks,
                                frame_width=w,
                                frame_height=h,
                                now=video_now_sec,
                                entrance_polygon=e_poly,
                            )
                        else:
                            entrance_metrics = {"available": False}

                        # Draw ROIs
                        table_counts = {t_id: len(spatial_map["tables"].get(t_id, [])) for t_id in roi_manager.tables}
                        annotated = roi_manager.draw_rois(
                            annotated,
                            table_states=table_states,
                            table_occupant_counts=table_counts,
                            queue_count=queue_metrics.get("current_queue_length") or 0,
                            counter_count=len(spatial_map.get("counter", [])),
                            entrance_metrics=entrance_metrics,
                            table_tableware=table_tableware,
                        )

                        if entrance_monitor:
                            annotated = entrance_monitor.draw_entrance_visuals(annotated)

                        # Phase 4: Feed live telemetry to SQLite event adapter
                        if event_adapter and state_engine:
                            table_statuses = state_engine.get_all_statuses(now=video_now_sec)
                            event_adapter.process_telemetry(
                                table_statuses=table_statuses,
                                queue_metrics=queue_metrics if caps["queue_supported"] else None,
                                entrance_metrics=entrance_metrics if caps["entrance_supported"] else None,
                                completed_queue_sessions=queue_monitor.completed_sessions if queue_monitor else None,
                                now_sec=video_now_sec,
                                current_fps=reader.current_fps,
                                active_customers=count,
                            )
                    else:
                        count = len(trks)
                        total_unique = tracker.total_unique_tracks_seen

                    # Draw person tracking boxes
                    annotated = tracker.draw_tracks(annotated, trks, show_center=True)

                # Draw Master HUD
                draw_master_hud(
                    frame=annotated,
                    mode=current_mode,
                    frame_idx=current_idx,
                    total_frames=reader.total_frames,
                    pipeline_fps=reader.current_fps,
                    inf_time_ms=inf_time_ms,
                    device_name=device_name,
                    count=count,
                    total_unique=total_unique,
                    table_states=table_states,
                    queue_metrics=queue_metrics,
                    entrance_metrics=entrance_metrics,
                    frame_skip=reader.frame_skip,
                    paused=paused,
                )

                if not args.headless:
                    cv2.imshow(window_name, annotated)

            if args.max_frames > 0 and current_idx >= args.max_frames:
                print(f"\n[DineSight AI] Reached target max frames ({args.max_frames}). Completed.")
                break

            # Keyboard controls (GUI mode only)
            if not args.headless:
                key = cv2.waitKey(delay_ms if not paused else 30) & 0xFF
                if key in (ord('q'), 27):
                    print("\n[DineSight AI] Exiting application.")
                    break
                elif key in (ord('p'), ord(' ')):
                    paused = not paused
                    print(f"[Playback] {'PAUSED' if paused else 'RESUMED'}")
                elif key == ord('r'):
                    reader.restart()
                    if tracker:
                        tracker.reset()
                    if state_engine:
                        state_engine.reset()
                    if queue_monitor:
                        queue_monitor.reset()
                    if entrance_monitor:
                        entrance_monitor.reset()
                    if event_adapter:
                        event_adapter.reset()
                    print("[Playback] Rewound and all state engines reset.")
                elif key in (ord('+'), ord('=')):
                    reader.frame_skip += 1
                    print(f"[Config] Frame skip: {reader.frame_skip}")
                elif key in (ord('-'), ord('_')):
                    reader.frame_skip = max(1, reader.frame_skip - 1)
                    print(f"[Config] Frame skip: {reader.frame_skip}")
                elif key == ord('m'):
                    modes = ["raw", "detect", "track", "full"]
                    current_mode = modes[(modes.index(current_mode) + 1) % len(modes)]
                    print(f"[Mode Switch] Active mode: {current_mode.upper()}")

    finally:
        if db_session:
            try:
                from backend.app.repositories.session_repository import SessionRepository
                s_repo = SessionRepository(db_session)
                obs_sec = (
                    current_idx / reader.source_fps
                    if (reader.source_fps and reader.source_fps > 0 and current_idx > 0)
                    else 0.0
                )
                s_repo.update_progress(
                    session_id=args.session_id,
                    processed_frames=current_idx,
                    skipped_frames=0,
                    dropped_frames=reader.dropped_frames,
                    processed_duration_seconds=obs_sec,
                    avg_pipeline_fps=reader.current_fps,
                    mean_inference_ms=inf_time_ms if "inf_time_ms" in locals() else 0.0,
                    peak_occupancy_tables=peak_occupied_seen,
                    status="COMPLETED",
                    completed=True,
                )
            except Exception as e:
                print(f"[Warning] Failed to finalize session row: {e}")
            db_session.close()
        reader.release()
        if not args.headless:
            cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
