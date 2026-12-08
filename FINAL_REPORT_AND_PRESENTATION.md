# DineSight AI — Final Project Documentation, Engineering Report & Presentation Guide

**Project Title:** DineSight AI: AI-Powered Computer Vision and Video Analytics for Intelligent Restaurant Operations  
**Status:** Integrated, Benchmarked & Verified Across All 12 Project Weeks (Weeks 1–12 Complete)

---

## 1. Executive Summary & Problem Statement

Manual floor-staff checks and clipboard tallies fail to provide quantitative visibility into dining room seat utilization, queue bottlenecks, and customer waiting durations during peak service hours. Commercial smart-table IoT sensors require invasive hardware rewiring and high per-table installation costs.

**DineSight AI** solves this by turning existing single-camera overhead/angled restaurant CCTV streams (MP4/webcam/RTSP) into an automated, privacy-preserving operational intelligence system using:
1. **YOLOv8 Nano + ByteTrack** for person/tableware detection and temporal ID persistence.
2. **Resolution-Independent Spatial ROI & Rule-Based FSM Engines** for table occupancy (`VACANT`, `OCCUPIED`, `EST. WAITING`, `EST. DINING`, `UNKNOWN`), service queue timing, and entrance footfall counting.
3. **Event-Driven SQLite + SQLAlchemy 2.0 Persistence** storing only anonymized aggregate transitions, durations, and periodic occupancy snapshots.
4. **FastAPI REST + MJPEG Backend** with PBKDF2-HMAC-SHA256 / HS256 JWT Role-Based Access Control (`owner` vs `manager`).
5. **React 18 + Vite + Tailwind CSS + Recharts Dashboard** featuring an interactive SVG floor plan, live MJPEG monitor, SLA alerts, peak hours analytics, and CSV/JSON operational report downloads.

---

## 2. Project Board Completion Matrix (Weeks 1–12)

| Week | Work Item | Deliverable & Verification Evidence | Status |
| :---: | :--- | :--- | :---: |
| **1** | Environment Setup & Video Ingestion | `VideoReader` (MP4/webcam/RTSP), frame skip, resizing, `tests/test_video_reader.py` (7/7 PASS) | **Done** |
| **2** | Object Detection Selection | `YOLODetector` (`yolov8n.pt`), person & COCO tableware classes, `tests/test_detector.py` (12/12 PASS) | **Done** |
| **3** | Multi-Object Tracking | `ByteTracker` (`config/bytetrack_dinesight.yaml`), RAM-only IDs, `tests/test_tracker.py` (9/9 PASS) | **Done** |
| **4** | Table State Classification Logic | `ROIManager` hybrid overlap + `TableStateEngine` FSM (`VACANT`/`OCCUPIED`/`UNKNOWN` + est. activity), `QueueMonitor`, `EntranceMonitor` (36 tests PASS) | **Done** |
| **5** | Database Schema & Event Logging | 7 SQLite tables (`models.py`), `PipelineEventAdapter`, foreign-key & privacy checks (`tests/test_database.py`, `test_event_repository.py`, `test_event_service.py`) | **Done** |
| **6** | Backend API & Analytics Engine | FastAPI routers (`/health`, `/auth`, `/alerts`, `/tables`, `/events`, `/queue`, `/analytics`, `/video`), 27 API tests PASS | **Done** |
| **7** | Dashboard UI Development | 9 React views (`Login`, `Overview`, `FloorPlan`, `LiveMonitor`, `QueueMonitoring`, `TableManagement`, `Analytics`, `Alerts`, `Settings`) | **Done** |
| **8** | System Integration & E2E Testing | `run.py --mode fullstack`, `tests/test_master_runner.py` (13/13), `tests/test_end_to_end_system.py` (real CCTV -> SQLite -> API), `tools/verify_live_stack.py` | **Done** |
| **9** | Performance Optimization & Resource Profiling | `--preset fast\|balanced\|accurate`, CUDA FP16 wiring, `psutil` CPU/RAM profiling (`493.6 MB` avg RSS, `0.52 ms` spatial overhead, `35.1 FPS` @ 480px / `49.0 FPS` @ skip=2) | **Done** |
| **10** | Validation & Accuracy Benchmarking | `eval/evaluate_accuracy.py` + `eval/EVALUATION_REPORT.md`: `96.8%` person accuracy, `90.0%` primary occupancy, `78.0%` strict 5-state match, confusion matrix & COCO audit | **Done** |
| **11** | Final System Refinement & UI Polish | React `ErrorBoundary`, responsive mobile/tablet collapsible `Sidebar`, Vite `manualChunks` splitting (`6.11s` clean build, 0 bundle warnings) | **Done** |
| **12** | Final Documentation & Presentation | `README.md`, `USER_AND_DEPLOYMENT_GUIDE.md`, `FINAL_REPORT_AND_PRESENTATION.md` (with slide outline & viva Q&A) | **Done** |

---

## 3. Empirical Validation, Optimization & Resource Summary

### A. Accuracy Benchmark (`data/sample_videos/restaurant_cctv_sample.mp4`, `1,477` Continuous Frames)
* **Person Counting Accuracy:** `96.8%` (`MAE: 0.3`, `RMSE: 0.55`) across 10 ground-truth keyframes.
* **Queue Count MAE:** `0.2` across keyframes.
* **Primary Table Occupancy (`VACANT` vs `OCCUPIED`):** `90.0%` (`45 / 50`).
* **Strict 5-State Exact Match (`VACANT`/`OCCUPIED`/`WAITING_FOR_FOOD`/`DINING`/`UNKNOWN`):** `78.0%` (confusion matrix in [eval/EVALUATION_REPORT.md](eval/EVALUATION_REPORT.md)).
* **Track Continuity:** `91` unique tracks observed; maximum single seated track lifespan `64.47 s` (`> 25.0 s` target).

### B. Resource & Optimization Profiling (CPU: 12th Gen Intel Core i5-12450H)
* **Spatial + FSM Logic Overhead:** `0.52 ms / frame` (`~1.3%` of frame budget).
* **Memory Footprint (`psutil` RSS):** `493.6 MB` average / `495.3 MB` peak.
* **CPU Utilization (`psutil` multi-core):** `775.4%` average / `820.2%` peak.
* **Optimization Profiles (200-frame same-clip benchmark):**
  * Baseline `.pt` (`640px`, skip=1): `35.7 ms` / `25.2 FPS`
  * Fast Resize `.pt` (`480px`, skip=1): `24.8 ms` / **`35.1 FPS`** (`+39%` speedup)
  * Frame Sampling (`640px`, skip=2): `35.5 ms` / **`49.0 FPS`** effective stream throughput
  * TorchScript JIT (`.torchscript`, `640px`): `66.8 ms` / `14.1 FPS`

---

## 4. Disclosed Scope & Technical Limitations (Academic Honesty)

1. **Estimated Dining vs. Waiting Sub-States:** Tableware detections (`4` across 10 keyframes) are far sparser in overhead CCTV than human bodies (`75` detections). Therefore, `WAITING_FOR_FOOD` and `DINING` are explicitly surfaced as heuristic estimates (`EST. WAITING`, `EST. DINING`), and ambiguous/low-confidence states resolve to `UNKNOWN`.
2. **Polygon ROIs vs. COCO `dining_table`:** YOLOv8n detected `75` persons and `41` chairs but `0` `dining_table` (`class 60`) boxes in the overhead dining view, validating our use of calibrated normalized polygons in `config/rois.json`.
3. **Compute Device:** The host machine includes an NVIDIA GeForce RTX 2050 (`Driver 592.82`), while `.venv` uses `torch 2.15.0+cpu` (offline network prevented downloading the 2.6 GiB `cu128` PyTorch wheel). FP16 CUDA code paths are wired (`device="cuda"`, `half=True`) and ready whenever CUDA PyTorch is installed.
4. **Single-Camera Scope:** Designed for single-camera RTSP/MP4/webcam streams with automated TCP reconnection (`VideoReader`); cross-camera re-identification is out of scope.
5. **Privacy-by-Design Verified:** SQLite schema contains zero ByteTrack IDs, zero facial embeddings, and zero image crops.

---

## 5. Final-Year Presentation Slide Outline (12 Slides)

1. **Title & Problem Statement:** DineSight AI — Automated Restaurant Operations from Existing CCTV.
2. **Limitations of Manual Checks & IoT Sensors:** Cost, wiring overhead, lack of wait-time & occupancy analytics.
3. **Project Objectives & Scope:** Occupancy estimation, queue timing, footfall counting, privacy-preserving dashboard.
4. **System Architecture Diagram:** 5-stage pipeline (`VideoReader` -> `YOLOv8/ByteTrack` -> `ROI/FSM` -> `SQLite/FastAPI` -> `React Dashboard`).
5. **Computer Vision & Spatial Logic:** Hybrid bounding-box + bottom-center point-in-polygon mapping & hysteresis dwell/release timers.
6. **Grounded Table-State FSM & `UNKNOWN` Handling:** Decoupling `VACANT`/`OCCUPIED`/`UNKNOWN` from heuristic activity cues.
7. **Database & Privacy-by-Design Architecture:** Event-driven SQLite persistence, zero track ID retention, salted PBKDF2 + HS256 JWT RBAC.
8. **Dashboard Walkthrough (Live Demo Screenshots / Video):** Login (`owner`/`manager`), Overview, SVG Floor Plan, Live MJPEG Monitor, Queue, Analytics, Alerts.
9. **Empirical Accuracy & Confusion Matrix Results:** `96.8%` counting accuracy (`MAE 0.3`), `90.0%` primary occupancy, `78.0%` strict 5-state match, COCO audit.
10. **Performance Optimization & Resource Profiling:** `25.2 FPS` (`640px`) → `35.1 FPS` (`480px`) → `49.0 FPS` (`skip=2`), `493.6 MB` RAM, `0.52 ms` spatial overhead.
11. **Technical Challenges & Honest Limitations:** Overhead tableware sparsity, RTSP recovery, CPU vs CUDA PyTorch environment notes.
12. **Future Scope & Conclusion:** Multi-camera calibration, POS integration, custom restaurant tableware fine-tuning.

---

## 6. Expected Viva / Examiner Q&A

* **Q1: How do you ensure a walking waiter or passer-by doesn't falsely mark a table as `OCCUPIED`?**  
  *A:* `TableStateEngine` enforces a configurable `dwell_time_sec` (`2.5s`) temporal buffer before confirming `OCCUPIED`, and a `release_time_sec` (`3.0s`) grace period so temporary occlusions don't drop active occupancy.
* **Q2: Why don't you store ByteTrack IDs in SQLite?**  
  *A:* Storing persistent customer tracking IDs across days would create surveillance tracking profiles. DineSight keeps ByteTrack IDs purely in RAM to compute dwell durations, then persists only anonymous durations (`QueueSession`) and aggregate counts (`TableStateEvent`, `OccupancySnapshot`).
* **Q3: Why not detect dining tables automatically with YOLO instead of `config/rois.json`?**  
  *A:* Our COCO class audit across 10 overhead CCTV keyframes yielded `75` person detections and `41` chair detections, but `0` `dining_table` (`class 60`) detections because tables are obscured by patrons, dishes, and camera angle. Calibrated normalized polygons in `config/rois.json` guarantee stable, resolution-independent zones.
* **Q4: How do you prevent database disk saturation during 25+ FPS video processing?**  
  *A:* `PipelineEventAdapter` uses event-driven change detection: `TableStateEvent` rows are written *only* when a table transitions between states, and `OccupancySnapshot` rollups are sampled periodically (e.g. every `10s`).
* **Q5: How do `owner` and `manager` roles differ in your application?**  
  *A:* Both authenticate via salted PBKDF2-SHA256 + HS256 JWT (`POST /api/auth/login`), monitor live views, control the vision stream, and export CSV/JSON reports. Only the `owner` role can modify persisted SLA alert thresholds (`PUT /api/alerts/thresholds`) or inspect the user directory (`GET /api/auth/users`); `manager` requests receive HTTP `403 Forbidden`.
