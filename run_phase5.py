"""
DineSight AI - Phase 5 Runner Script
====================================
Interactive launcher for the React Web Dashboard & Full-Stack Operations Console.

Components:
- React 18 + Vite Web Application (frontend/)
- Tailwind CSS Operational Theme & Recharts Data Visualizations
- Interactive Normalized SVG Floor Plan (derived from calibrated ROIs, e.g. config/rois_1796713816471.json)
- Real-time communication with FastAPI REST backend (http://127.0.0.1:8000)

Usage:
    python run_phase5.py                    # Start Vite frontend dev server
    python run_phase5.py --with-backend     # Start both FastAPI backend and Vite frontend
    python run_phase5.py --build            # Run production frontend build
    python run_phase5.py --port 3000        # Custom frontend port
"""
    
import os
import sys
import time
import subprocess
import argparse
import webbrowser
from pathlib import Path


def is_backend_running(host: str, port: int) -> bool:
    """Check if the FastAPI backend is already responding on host:port."""
    import socket
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            s.settimeout(0.6)
            return s.connect_ex((host, port)) == 0
    except Exception:
        return False


def main():
    parser = argparse.ArgumentParser(
        description="DineSight AI - Phase 5: React Web Dashboard & Full-Stack Console"
    )
    parser.add_argument(
        "--port",
        type=int,
        default=5173,
        help="Port for the Vite frontend development server (default: 5173)",
    )
    parser.add_argument(
        "--host",
        type=str,
        default="127.0.0.1",
        help="Host interface to bind Vite frontend (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--api-host",
        type=str,
        default="127.0.0.1",
        help="FastAPI backend host (default: 127.0.0.1)",
    )
    parser.add_argument(
        "--api-port",
        type=int,
        default=8000,
        help="FastAPI backend port (default: 8000)",
    )
    parser.add_argument(
        "--with-backend",
        action="store_true",
        help="Concurrently launch the FastAPI backend server in a background process",
    )
    parser.add_argument(
        "--vision",
        action="store_true",
        default=True,
        help="Concurrently run the background computer vision pipeline with live video streaming (default: True)",
    )
    parser.add_argument(
        "--no-vision",
        dest="vision",
        action="store_false",
        help="Disable the background computer vision pipeline",
    )
    parser.add_argument(
        "--video",
        type=str,
        default=os.getenv(
            "DEFAULT_VIDEO_SOURCE",
            "1796713816471.mp4" if os.path.exists("1796713816471.mp4") else "data/sample_videos/restaurant_cctv_sample.mp4",
        ),
        help="Video source path or webcam index for the vision pipeline",
    )
    parser.add_argument(
        "--build",
        action="store_true",
        help="Execute Vite production build (npm run build) to verify assets",
    )
    parser.add_argument(
        "--open",
        action="store_true",
        help="Automatically open the dashboard in your default web browser",
    )

    args = parser.parse_args()

    project_root = Path(__file__).resolve().parent
    frontend_dir = project_root / "frontend"

    if not frontend_dir.exists():
        print(f"[Error] Frontend directory not found at: {frontend_dir}", file=sys.stderr)
        sys.exit(1)

    print("\n" + "=" * 70)
    print("          DINESIGHT AI - PHASE 5: REACT WEB DASHBOARD")
    print("=" * 70)
    print(f"Project Root     : {project_root}")
    print(f"Frontend Dir     : {frontend_dir}")
    print(f"Frontend URL     : http://{args.host}:{args.port}")
    print(f"FastAPI Backend  : http://{args.api_host}:{args.api_port}")
    print("=" * 70 + "\n")

    # Production Build Mode
    if args.build:
        print("[Phase 5] Executing production frontend build (npm run build)...")
        res = subprocess.run(["npm", "run", "build"], cwd=frontend_dir, shell=True)
        if res.returncode == 0:
            print("\n[Phase 5] Build succeeded! Production assets ready in frontend/dist.")
        else:
            print(f"\n[Phase 5] Build failed with exit code {res.returncode}.", file=sys.stderr)
        sys.exit(res.returncode)

    backend_proc = None
    already_active = is_backend_running(args.api_host, args.api_port)

    if already_active:
        print(f"[Phase 5] Active FastAPI backend detected on http://{args.api_host}:{args.api_port}. Reusing running service.")
    else:
        print(f"[Phase 5] No active backend detected on port {args.api_port}.")
        print(f"[Phase 5] Auto-launching background FastAPI backend on http://{args.api_host}:{args.api_port}...")
        py_exe = sys.executable
        backend_cmd = [py_exe, str(project_root / "run.py"), "--mode", "api", "--host", args.api_host, "--port", str(args.api_port)]
        if args.vision:
            backend_cmd.extend(["--vision", "--source", str(args.video)])
            print(f"[Phase 5] Vision pipeline enabled on source: '{args.video}'.")
        backend_proc = subprocess.Popen(backend_cmd, cwd=project_root)
        # Wait actively until FastAPI binds port (cold PyTorch import takes ~4s)
        deadline = time.time() + 18.0
        while time.time() < deadline:
            if is_backend_running(args.api_host, args.api_port):
                print(f"[Phase 5] FastAPI backend is ready on http://{args.api_host}:{args.api_port}.")
                break
            if backend_proc.poll() is not None:
                print(f"[Phase 5] Warning: Backend process exited early with code {backend_proc.returncode}.")
                break
            time.sleep(0.4)

    if args.open:
        def open_browser():
            time.sleep(2.0)
            webbrowser.open(f"http://{args.host}:{args.port}")
        import threading
        threading.Thread(target=open_browser, daemon=True).start()

    print(f"[Phase 5] Starting Vite development server on http://{args.host}:{args.port}...")
    print("[Phase 5] Press Ctrl+C in this terminal to stop the application.\n")

    try:
        subprocess.run(
            ["npm", "run", "dev", "--", "--host", args.host, "--port", str(args.port)],
            cwd=frontend_dir,
            shell=True,
        )
    except KeyboardInterrupt:
        print("\n[Phase 5] Stopping frontend development server...")
    finally:
        if backend_proc:
            print("[Phase 5] Shutting down background backend process...")
            backend_proc.terminate()
            backend_proc.wait(timeout=3)
        print("[Phase 5] Exit complete.")


if __name__ == "__main__":
    main()
