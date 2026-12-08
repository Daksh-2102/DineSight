"""
DineSight AI - Live Full-Stack HTTP & Stream Verification Utility
=================================================================
Starts FastAPI (+ background VisionPipelineWorker) and Vite frontend dev server,
verifies live HTTP communication through the Vite /api proxy, validates RBAC,
analytics, peak hours, alerts, CSV export, and confirms annotated MJPEG frames
stream from /api/video/feed before shutting down cleanly.

Usage:
    python tools/verify_live_stack.py
"""

import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request


def http_req(url: str, method: str = "GET", body=None, headers=None, timeout: float = 5.0):
    hdrs = dict(headers or {})
    data = None
    if body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs.setdefault("Content-Type", "application/json")
    req = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read().decode("utf-8", errors="replace"), dict(resp.headers)
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode("utf-8", errors="replace"), dict(e.headers)


def wait_http_ok(url: str, timeout: float = 25.0):
    deadline = time.time() + timeout
    last_err = None
    while time.time() < deadline:
        try:
            with urllib.request.urlopen(url, timeout=2.0) as resp:
                if resp.status == 200:
                    return True
        except Exception as e:
            last_err = e
        time.sleep(0.5)
    raise RuntimeError(f"Timed out waiting for {url}: {last_err}")


def main():
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
    frontend_dir = os.path.join(root, "frontend")
    py = sys.executable

    backend_env = dict(os.environ)
    backend_env.setdefault("VISION_SESSION_ID", "CCTV_LIVE_SMOKE_TEST")

    backend_proc = subprocess.Popen(
        [py, os.path.join(root, "run.py"), "--mode", "api", "--vision", "--host", "127.0.0.1", "--port", "8000"],
        cwd=root,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        env=backend_env,
    )
    vite_proc = subprocess.Popen(
        ["npm", "run", "dev", "--", "--host", "127.0.0.1", "--port", "5173"],
        cwd=frontend_dir,
        shell=True,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
    )

    try:
        print("[1/6] Waiting for FastAPI (8000) & Vite (5173)...")
        wait_http_ok("http://127.0.0.1:8000/api/health", timeout=25.0)
        wait_http_ok("http://127.0.0.1:5173/", timeout=20.0)
        print("      Both servers reachable.")

        print("[2/6] Testing Vite -> FastAPI /api/health proxy...")
        st, txt, _ = http_req("http://127.0.0.1:5173/api/health")
        assert st == 200 and '"healthy"' in txt, f"/api/health failed: {st} {txt}"

        print("[3/6] Testing Owner & Manager RBAC login and permissions via proxy...")
        st, txt, _ = http_req(
            "http://127.0.0.1:5173/api/auth/login",
            method="POST",
            body={"username": "manager", "password": "manager123"},
        )
        assert st == 200, f"Manager login failed: {st} {txt}"
        mgr_token = json.loads(txt)["access_token"]

        st, _, _ = http_req(
            "http://127.0.0.1:5173/api/auth/users",
            headers={"Authorization": f"Bearer {mgr_token}"},
        )
        assert st == 403, f"Expected 403 for manager listing users, got {st}"

        st, txt, _ = http_req(
            "http://127.0.0.1:5173/api/auth/login",
            method="POST",
            body={"username": "owner", "password": "owner123"},
        )
        assert st == 200, f"Owner login failed: {st} {txt}"
        own_token = json.loads(txt)["access_token"]

        st, txt, _ = http_req(
            "http://127.0.0.1:5173/api/auth/users",
            headers={"Authorization": f"Bearer {own_token}"},
        )
        assert st == 200 and '"owner"' in txt, f"Owner users check failed: {st} {txt}"

        print("[4/6] Testing tables, queue, analytics, peak-hours, alerts & CSV export...")
        for path in (
            "/api/tables/states",
            "/api/queue/current",
            "/api/analytics/overview",
            "/api/analytics/peak-hours",
            "/api/analytics/table-utilization",
            "/api/alerts/active",
        ):
            st, txt, _ = http_req(f"http://127.0.0.1:5173{path}")
            assert st == 200, f"{path} failed: {st} {txt}"

        st, csv_txt, _ = http_req(
            "http://127.0.0.1:5173/api/analytics/export?period=all&format=csv",
            headers={"Authorization": f"Bearer {own_token}"},
        )
        assert st == 200 and "DineSight AI Operational Report" in csv_txt, f"CSV export failed: {st}"

        print("[5/6] Waiting for live background YOLOv8 + ByteTrack vision frames...")
        live_ok = False
        for _ in range(30):
            st, txt, _ = http_req("http://127.0.0.1:5173/api/video/status")
            if st == 200:
                v = json.loads(txt)
                if v.get("is_live") and v.get("has_frame"):
                    print(f"      Vision active! FPS={v.get('pipeline_fps'):.1f}, device={v.get('device_name')}")
                    live_ok = True
                    break
            time.sleep(0.5)
        assert live_ok, "Background VisionPipelineWorker did not produce live frames within 15s"

        print("[6/6] Probing live MJPEG stream (/api/video/feed)...")
        with urllib.request.urlopen("http://127.0.0.1:5173/api/video/feed", timeout=5.0) as resp:
            chunk = resp.read(512)
            assert b"--frame" in chunk and b"image/jpeg" in chunk, "Invalid MJPEG boundary chunk"
            print(f"      Received MJPEG boundary & JPEG header ({len(chunk)} bytes).")

        print("\n[SUCCESS] Complete full-stack live E2E verification PASSED!")
    finally:
        for p in (vite_proc, backend_proc):
            try:
                p.terminate()
                p.wait(timeout=4)
            except Exception:
                try:
                    p.kill()
                except Exception:
                    pass


if __name__ == "__main__":
    main()
