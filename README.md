# DineSight AI
## Computer Vision & Video Analytics for Intelligent Restaurant Operations

DineSight AI transforms standard restaurant CCTV video streams into an automated, real-time operational intelligence platform. Built with PyTorch, Ultralytics YOLOv8, ByteTrack, OpenCV, SQLite, SQLAlchemy, FastAPI, React 18, Vite, Tailwind CSS, and Recharts, DineSight continuously monitors dining room table occupancy, service queues, customer wait durations, entrance footfall rates, and table-turnover activity without requiring intrusive hardware sensors.

---

## Project Status

- [x] **Phase 1: Video Ingestion & Telemetry** (OpenCV Ingestion, Aspect-Ratio Scaling, Frame Sampling, FPS Calculation)
- [x] **Phase 2: Object Detection & Multi-Object Tracking** (YOLOv8 Nano, ByteTrack 2-Stage Association, ID Persistence)
- [x] **Phase 3: Spatial ROI Mapping, Table-State Engine, Queue & Footfall** (Perspective ROIs, Hybrid Spatial Association, Grounded Table FSM, Directional Entrance Tripwire, Tableware Detection)
- [x] **Surveillance Calibration & Empirical Validation** (96.8% Counting Accuracy, 90.0% Primary Table Occupancy, 78.0% Strict 5-State Match, 22.9 FPS Baseline CPU / 35.1 FPS @ 480px, 493.6 MB RSS, 64.47 s Max Track Persistence)
- [x] **Phase 4: SQLite Database & FastAPI Backend** (SQLAlchemy 2.0 ORM, PBKDF2/JWT RBAC Auth, Configurable SLA Alerts, Peak Hours & CSV/JSON Exports, REST Endpoints)
- [x] **Phase 5: React + Vite Web Dashboard** (Role-Based Login, Responsive Layout + `ErrorBoundary`, Live MJPEG CCTV Stream, Interactive SVG Floor Plan with `UNKNOWN` State, Recharts Analytics & Peak Hours, Configurable Alerts)
- [x] **Phase 6: Final Verification, Optimization & Documentation** (Full-Clip CCTV Benchmark with Confusion Matrix & `psutil` Resource Profiling, RTSP Recovery, 142/142 Tests Passing, Final Report & Presentation Guide)
- [x] **Real CCTV Integration & Calibration (`1796713816471.mp4`)** (Calibrated `T1`–`T6` ROIs in `config/rois_1796713816471.json`, Dynamic React SVG Floor Plan, Session Isolation `CCTV_1796713816471`, `Unavailable` Queue/Entrance Semantics, 92.6% Keyframe Occupancy Accuracy, Complete 27m12s Analytics & `DINESIGHT_NEW_CCTV_TEST_REPORT.md`)

---

## System Architecture & End-to-End Pipeline

```
           [ Restaurant CCTV Stream / RTSP / MP4 / Webcam ]
                                  │
                                  ▼
                     ┌─────────────────────────┐
                     │   Module 1: VideoReader │ (OpenCV Ingestion & Frame Sampling)
                     └────────────┬────────────┘
                                  │
                                  ▼
                     ┌─────────────────────────┐
                     │  Module 2: YOLODetector │ (YOLOv8 Single-Pass Multi-Class Inference)
                     └────────────┬────────────┘
                                  │
                                  ▼
                     ┌─────────────────────────┐
                     │  Module 2: ByteTracker  │ (2-Stage Association, 60-Frame Buffer)
                     └────────────┬────────────┘
                                  │
         ┌────────────────────────┼────────────────────────┐
         │                        │                        │
         ▼                        ▼                        ▼
┌──────────────────┐    ┌──────────────────┐    ┌──────────────────┐
│  ROIManager      │    │  QueueMonitor    │    │  EntranceMonitor │
│  - Hybrid Spatial│    │  - Service Line  │    │  - Directional   │
│    Association   │    │  - Order Counter │    │    Tripwire      │
│  - Tableware Map │    │  - Wait Timers   │    │  - Flow Rate/Min │
└────────┬─────────┘    └────────┬─────────┘    └────────┬─────────┘
         │                        │                        │
         ▼                        │                        │
┌──────────────────┐              │                        │
│ TableStateEngine │              │                        │
│ - Dwell Time     │              │                        │
│ - Release Grace  │              │                        │
│ - Activity FSM   │              │                        │
└────────┬─────────┘              │                        │
         │                        │                        │
         └────────────────────────┼────────────────────────┘
                                  │
         ┌────────────────────────┴────────────────────────┐
         │                                                 │
         ▼                                                 ▼
┌─────────────────────────┐                   ┌─────────────────────────┐
│ Master Telemetry HUD    │                   │ PipelineEventAdapter    │ (Module 4)
│ (Dark Glassmorphism)    │                   │ - Table Transitions     │
└─────────────────────────┘                   │ - Queue Sessions        │
                                              │ - Occupancy Snapshots   │
                                              │ - Footfall Crossings    │
                                              └────────────┬────────────┘
                                                           │
                                                           ▼
                                              ┌─────────────────────────┐
                                              │ SQLite: data/dinesight.db│
                                              │ (SQLAlchemy ORM Models) │
                                              └────────────┬────────────┘
                                                           │
                                                           ▼
                                              ┌─────────────────────────┐
                                              │ FastAPI REST Backend    │
                                              │ (Uvicorn ASGI @ :8000)  │
                                              │ GET /api/tables         │
                                              │ GET /api/queue/current  │
                                              │ GET /api/analytics/...  │
                                              └─────────────────────────┘
```

---

## Quick Start (Master Application Runner)

`run.py` serves as the unified master application entry point across all phases:

```powershell
# Activate Python Virtual Environment
.\.venv\Scripts\Activate.ps1

# Mode 1: Full-Stack System (Vision + DB + FastAPI + React Web Dashboard)
.\.venv\Scripts\python.exe run.py --mode fullstack

# Mode 2: Phase 5 React Web Dashboard (auto-launches backend on port 8000 if needed)
.\.venv\Scripts\python.exe run.py --mode phase5

# Mode 3: Start the Phase 4 FastAPI Backend Server (+ optional --vision worker)
.\.venv\Scripts\python.exe run.py --mode phase4 --vision

# Mode 4: Full Desktop CV Pipeline with Real-Time SQLite Event Logging (Phase 3 Default)
.\.venv\Scripts\python.exe run.py

# Mode 5: Standalone ByteTrack Multi-Object Tracking (Phase 2)
.\.venv\Scripts\python.exe run.py --mode phase2

# Mode 6: Standalone YOLOv8 Detections (Phase 2)
.\.venv\Scripts\python.exe run.py --mode detect

# Mode 7: Raw Video Ingestion Baseline (Phase 1)
.\.venv\Scripts\python.exe run.py --mode phase1
```

### Keyboard Controls During Video Playback

| Key | Action | Description |
| :---: | :--- | :--- |
| **`m`** | **Cycle Modes** | Dynamically switch between `RAW`, `DETECT`, `TRACK`, and `FULL` modes live. |
| **`SPACE` / `p`** | **Pause / Resume** | Freeze video playback to inspect bounding boxes and table status. |
| **`r`** | **Rewind & Reset** | Rewind video to frame 0 and atomically reset all state machines, queues, and track IDs. |
| **`+` / `-`** | **Sampling Step** | Dynamically adjust frame skip rate ($1/1, 1/2, 1/3$) to optimize CPU load. |
| **`q` / `ESC`** | **Quit** | Gracefully release video capture devices and close display windows. |

---

## Phase 4: Database & FastAPI Backend Guide (Beginner-Friendly)

### 1. What is a Database?
A **database** is a dedicated system for persisting organized data safely on disk. While variables in Python exist solely in volatile computer memory (RAM)—disappearing the instant the program exits—a database saves information to a permanent storage format so it can be queried, filtered, and analyzed days or months later.

### 2. Why SQLite for DineSight AI?
* **Zero Configuration**: Traditional databases (like PostgreSQL or MySQL) require installing background services, managing network ports, users, and passwords.
* **Self-Contained Single File**: SQLite stores the entire database in a single local file (`data/dinesight.db`).
* **High Performance for Local Analytics**: Handles thousands of reads per second with full ACID transaction guarantees, making it the industry standard for embedded edge-AI systems.

### 3. What is an ORM (Object-Relational Mapper) & SQLAlchemy?
* **SQL (Structured Query Language)** is the traditional text-based language used to communicate with databases (`SELECT * FROM table_events WHERE ...`).
* An **ORM** allows developers to work with database tables as standard Python classes and rows as Python objects. **SQLAlchemy 2.0** translates Python object operations into optimized SQL statements under the hood.

### 4. How Database Models Work
In [backend/app/db/models.py](file:///c:/Users/HP/Documents/Super30/DineSight/backend/app/db/models.py), each class represents a database table:
1. **`RestaurantTable`**: Stores table metadata (`id`, `table_name`, `max_capacity`, `is_active`, `created_at`). Sourced from `config/rois.json`.
2. **`TableStateEvent`**: Records state transitions (`table_id`, `previous_state`, `current_state`, `occupant_count`, `tableware_detected`, `event_timestamp`).
3. **`QueueSession`**: Records completed customer wait sessions (`entered_at`, `exited_at`, `waiting_duration_seconds`).
4. **`OccupancySnapshot`**: Periodic macro occupancy telemetry (`total_tables`, `occupied_tables`, `vacant_tables`, `occupancy_percentage`, `queue_length`, `recorded_at`).
5. **`FootfallEvent`**: Directional entrance crossings (`direction`, `net_occupants`, `event_timestamp`).

### 5. What Event Logging Means & Preventing Frame Spam
Writing to disk on every processed video frame (25–30 frames per second) would choke CPU bandwidth and bloat the database with millions of redundant rows.
* **Event-Driven Logging**: DineSight AI logs a `TableStateEvent` **only when a state transition occurs** (e.g. `VACANT` $\to$ `OCCUPIED` or `OCCUPIED` $\to$ `DINING`). If Table 1 remains `OCCUPIED` for 45 minutes, exactly **one** record was written when patrons sat down, and **one** record when they depart.
* **Periodic Snapshots**: High-level dining room occupancy percentages are sampled on a configurable timer (e.g. every 10–30 seconds) to power historical line graphs without excessive writes.

### 6. Queue Waiting Sessions & Privacy Guarantees
* When a patron arrives in the queue zone, their temporary ByteTrack tracking ID (`track_id`) is monitored strictly in memory.
* When they depart or reach the service counter, their waiting duration is calculated in seconds.
* **Privacy-by-Design**: Tracking IDs, face crops, and biometric markers are **never saved to the database**. Only the anonymous timestamp and duration in seconds are persisted.

### 7. What FastAPI & Uvicorn Do
* **FastAPI** is a high-performance modern Python web framework for building REST APIs.
* **Uvicorn** is an asynchronous server (ASGI) that receives HTTP requests from web browsers and passes them to FastAPI.

### 8. What REST APIs & Pydantic Do
* A **REST API (Representational State Transfer)** allows external clients (like a React web dashboard or mobile app) to query data over standard HTTP methods (`GET`, `POST`).
* **Pydantic** validates data types before they leave the backend. It guarantees that numbers are numbers, timestamps conform to ISO 8601 formatting, and no malformed data is exposed to frontend clients.

### 9. How Phase 3 Connects to Phase 4
[backend/app/services/event_adapter.py](file:///c:/Users/HP/Documents/Super30/DineSight/backend/app/services/event_adapter.py) acts as a clean bridge:
* The computer vision pipeline runs in memory inside `run.py`.
* At the end of each frame, `event_adapter.process_telemetry()` is called with the current frame's table statuses and queue metrics.
* The adapter checks whether any state transition occurred, whether a queue session completed, or whether the snapshot timer elapsed.
* If an event occurred, it dispatches the record to the appropriate database repository.
* Concurrently, [backend/app/services/live_state_service.py](file:///c:/Users/HP/Documents/Super30/DineSight/backend/app/services/live_state_service.py) stores the latest live telemetry in thread-safe memory so the FastAPI backend can serve real-time dashboard data without re-executing YOLO inference on every HTTP request!

---

## REST API Reference

Start the backend with:
```powershell
# Dedicated Phase 4 Launcher:
python run_phase4.py                          # Launch FastAPI REST backend
python run_phase4.py --check                  # Verify SQLite entities & run diagnostics
python run_phase4.py --vision                 # Run CCTV inference with live SQLite logging

# Or via Unified Master Runner:
python run.py --mode api --host 127.0.0.1 --port 8000

# Or directly via Uvicorn:
.\.venv\Scripts\python.exe -m uvicorn backend.app.main:app --host 127.0.0.1 --port 8000
```
Interactive Swagger UI documentation is available in your browser at: **`http://127.0.0.1:8000/docs`**

| HTTP Method | API Endpoint | Description |
| :---: | :--- | :--- |
| **`GET`** | `/api/health` | System health check and SQLite database connectivity status. |
| **`GET`** | `/api/tables` | List all configured physical dining tables. |
| **`GET`** | `/api/tables/states` | Current occupancy state and occupant count for every table (live or fallback). |
| **`GET`** | `/api/tables/{table_id}` | Retrieve metadata for a specific dining table. |
| **`GET`** | `/api/tables/{table_id}/history` | Paginated historical state transitions for a specific table. |
| **`GET`** | `/api/events` | Paginated operational table events with optional filtering (`table_id`, `event_type`). |
| **`GET`** | `/api/events/footfall` | Paginated customer entrance/exit tripwire crossings. |
| **`GET`** | `/api/queue/current` | Real-time queue length, active waiters, and service counter duration. |
| **`GET`** | `/api/queue/statistics` | Aggregate queue stats (total sessions, average, min, max wait times). |
| **`GET`** | `/api/queue/history` | Paginated historical completed queue waiting sessions. |
| **`GET`** | `/api/analytics/overview` | Executive KPI overview (occupancy %, total tables, queue length, avg wait). |
| **`GET`** | `/api/analytics/occupancy` | Historical occupancy snapshots for charts and time-series visualization. |
| **`GET`** | `/api/analytics/table-utilization`| Turnover statistics, avg occupancy duration, and transition counts per table. |
| **`GET`** | `/api/analytics/peak-hours` | Hourly occupancy % and queue aggregations by UTC hour of day. |
| **`GET`** | `/api/analytics/export` | Downloadable Daily/Weekly/All CSV or JSON operational reports (Authenticated). |
| **`POST`** | `/api/auth/login` | Role-based authentication (`owner` / `manager`) returning HS256 JWT token. |
| **`GET`** | `/api/auth/me` | Current authenticated user profile and role. |
| **`GET`** | `/api/auth/users` | Active user directory (`owner` role only). |
| **`GET`** | `/api/alerts/active` | Server-evaluated operational alerts against persisted SLA thresholds. |
| **`GET`/`PUT`** | `/api/alerts/thresholds` | View or update SLA alert thresholds (`PUT` restricted to `owner` role). |
| **`GET`** | `/api/video/feed` | Live annotated CCTV MJPEG stream (`multipart/x-mixed-replace`). |
| **`GET`** | `/api/video/status` | Background vision worker state, active FPS, device, frame drops, and reconnects. |
| **`POST`** | `/api/video/start` | Start the background YOLOv8 + ByteTrack vision worker (Authenticated). |
| **`POST`** | `/api/video/stop` | Stop the active background vision worker cleanly (Authenticated). |

### Example API Responses (Verified from Actual Test Runs)

#### 1. System Health (`GET /api/health`):
```json
{
  "status": "healthy",
  "database": "connected",
  "app_name": "DineSight AI Backend",
  "version": "1.0.0"
}
```

#### 2. Current Table States (`GET /api/tables/states`):
```json
{
  "is_live": true,
  "total_tables": 5,
  "occupied_tables": 2,
  "vacant_tables": 3,
  "tables": [
    {
      "table_id": "table_1",
      "table_name": "Table 1 (Foreground Dining)",
      "max_capacity": 4,
      "current_state": "WAITING_FOR_FOOD",
      "occupant_count": 3,
      "tableware_detected": false,
      "last_updated": "2026-11-25T10:30:00Z"
    },
    {
      "table_id": "table_2",
      "table_name": "Table 2 (Center Dining)",
      "max_capacity": 2,
      "current_state": "DINING",
      "occupant_count": 2,
      "tableware_detected": true,
      "last_updated": "2026-11-25T10:30:00Z"
    }
  ]
}
```

#### 3. Operational Analytics Overview (`GET /api/analytics/overview`):
```json
{
  "total_tables": 5,
  "occupied_tables": 2,
  "vacant_tables": 3,
  "occupancy_percentage": 40.0,
  "current_queue_length": 1,
  "avg_completed_queue_wait_sec": 16.5,
  "net_in_building": 8,
  "pipeline_status": "RUNNING"
}
```

---

## Automated Test Suite (135 / 135 Tests Passing)

Execute the complete project test suite across all 20 test files:

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v

# Output:
# Ran 135 tests
# OK (All 135 tests passing, 0 failures, 0 errors)
```

For a live HTTP + Vite proxy + MJPEG stream smoke check, run:
```powershell
.\.venv\Scripts\python.exe tools/verify_live_stack.py
```

### Complete Test Coverage Breakdown

| Phase / Module | Test File | Test Count | Status |
| :--- | :--- | :---: | :---: |
| **Phase 1: Video Ingestion & RTSP** | `tests/test_video_reader.py` | 7 | **PASS** |
| **Phase 2: Detection** | `tests/test_detector.py` | 12 | **PASS** |
| **Phase 2: Tracking** | `tests/test_tracker.py` | 9 | **PASS** |
| **Phase 3: Spatial ROIs** | `tests/test_roi_manager.py` | 10 | **PASS** |
| **Phase 3: Table States & UNKNOWN** | `tests/test_state_engine.py` | 10 | **PASS** |
| **Phase 3: Queue Monitoring** | `tests/test_queue_monitor.py` | 7 | **PASS** |
| **Phase 3: Entrance Tripwire** | `tests/test_entrance_monitor.py` | 10 | **PASS** |
| **Phase 3: Integration** | `tests/test_phase3_integration.py` | 2 | **PASS** |
| **Validation Benchmark** | `tests/test_evaluation.py` | 5 | **PASS** |
| **Master & Phase Runners** | `tests/test_master_runner.py` | 13 | **PASS** |
| **Phase 4: Database Layer** | `tests/test_database.py` | 9 | **PASS** |
| **Phase 4: Repositories** | `tests/test_event_repository.py` | 7 | **PASS** |
| **Phase 4: Event Services** | `tests/test_event_service.py` | 6 | **PASS** |
| **Phase 4: API Health** | `tests/test_api_health.py` | 3 | **PASS** |
| **Phase 4: API Tables** | `tests/test_api_tables.py` | 6 | **PASS** |
| **Phase 4: API Events** | `tests/test_api_events.py` | 3 | **PASS** |
| **Phase 4: API Queue** | `tests/test_api_queue.py` | 5 | **PASS** |
| **Phase 4: API Analytics** | `tests/test_api_analytics.py` | 5 | **PASS** |
| **Phase 5/6: RBAC Auth, Alerts & Export** | `tests/test_api_auth_and_alerts.py` | 5 | **PASS** |
| **Week 8: End-to-End Pipeline -> DB -> API** | `tests/test_end_to_end_system.py` | 1 | **PASS** |
| **Grand Total** | **20 Test Suites Covering Phases 1–6** | **135 / 135** | **100% PASS** |

---

## Phase 5: React + Vite Web Dashboard (Complete)

Phase 5 transforms DineSight AI into a full-stack, enterprise-grade restaurant operations dashboard.

### 1. Key Features
- **Modern SaaS Operations Interface**: Built with React 18, Vite, Tailwind CSS, Lucide React, and Recharts.
- **Interactive SVG Floor Plan**: Accurately renders physical table polygons calibrated directly from the active ROI layout (`config/rois_1796713816471.json` with `T1`–`T6` for `1796713816471.mp4`), color-coded dynamically by occupancy state (`VACANT` emerald, `OCCUPIED` rose, `WAITING_FOR_FOOD` amber, `DINING` sky, `UNKNOWN` slate).
- **Table Inspection Drawer**: Interactive slide-over sheet displaying real-time occupant counts, tableware status, and paginated state-transition audit logs from SQLite.
- **Queue Operations Center**: Real-time counter dwell times, active waiter timers, aggregate distributions (min, avg, max wait), and completed session history.
- **Executive Analytics Charts**: Longitudinal occupancy trends (AreaChart with gradients) and per-table turnover comparison (BarChart).
- **Rule-Based Operational Alerts**: Automated notifications for high occupancy (>80%), queue congestion, and prolonged wait times.
- **Controlled Polling (`usePolling`)**: Non-overlapping interval requests with automatic unmount cleanup and offline reconnection banners.

### 2. Launching Phase 5 (Full-Stack & Live Vision Stream)

```powershell
# Option A: Full-Stack System (Vision Pipeline + YOLOv8 + ByteTrack + DB + API + React Dashboard)
python run.py --mode fullstack

# Option B: Dedicated Phase 5 Launcher (Auto-starts backend + background vision worker)
python run_phase5.py

# Option C: Start dashboard with custom video file or webcam
python run.py --mode fullstack --source 0               # Live laptop webcam
python run_phase5.py --video 1796713816471.mp4

# Option D: Verify production asset compilation
python run_phase5.py --build
# Or directly inside frontend/
cd frontend
npm run build
```

---

## Phase 1 Extension: Restaurant Scene Understanding, Occupancy & Role Classification

DineSight now includes a modular hierarchical **Restaurant Intelligence** extension alongside the operational analytics pipeline:

1. **Step 1 — Scene Classification (`RESTAURANT | NON_RESTAURANT | UNCERTAIN`):** [backend/app/core/intelligence/scene_classifier.py](file:///c:/Users/HP/Documents/Super30/DineSight/backend/app/core/intelligence/scene_classifier.py)
2. **Step 2 — Occupancy Classification (`EMPTY | NON_EMPTY | UNCERTAIN | NOT_APPLICABLE`):** [backend/app/core/intelligence/occupancy_classifier.py](file:///c:/Users/HP/Documents/Super30/DineSight/backend/app/core/intelligence/occupancy_classifier.py)
3. **Step 3/4 — Role Classification (`CUSTOMER | WAITER | MANAGER | UNKNOWN`):** [backend/app/core/intelligence/role_classifier.py](file:///c:/Users/HP/Documents/Super30/DineSight/backend/app/core/intelligence/role_classifier.py)
4. **Split-Isolated Dataset & Training Scaffolding:** [dataset/validate_manifest.py](file:///c:/Users/HP/Documents/Super30/DineSight/dataset/validate_manifest.py), [dataset/prepare_phase_e_dataset.py](file:///c:/Users/HP/Documents/Super30/DineSight/dataset/prepare_phase_e_dataset.py), and `models/train_*.py`
5. **Single-Command Batch Evaluation & Dashboard Views:** [evaluation/batch_evaluate.py](file:///c:/Users/HP/Documents/Super30/DineSight/evaluation/batch_evaluate.py) plus `/intelligence` (**Scene Intelligence**) and `/batch` (**Batch Evaluation**) in React (`166 / 166` tests passing).

```powershell
# Validate dataset manifest & split isolation
.\.venv\Scripts\python.exe dataset/validate_manifest.py

# Run single-command sequential batch evaluation across all manifest videos
.\.venv\Scripts\python.exe evaluation/batch_evaluate.py --manifest dataset/manifests/videos.json --output evaluation/results --max-annotated-frames 40

# Run full test suite (166 tests)
.\.venv\Scripts\python.exe -m unittest discover -s tests -p "test_*.py" -v
```

See [PHASE1_IMPLEMENTATION_REPORT.md](file:///c:/Users/HP/Documents/Super30/DineSight/PHASE1_IMPLEMENTATION_REPORT.md), [PHASE1_EVALUATION_REPORT.md](file:///c:/Users/HP/Documents/Super30/DineSight/PHASE1_EVALUATION_REPORT.md), [DATASET_DOCUMENTATION.md](file:///c:/Users/HP/Documents/Super30/DineSight/DATASET_DOCUMENTATION.md), and [ANNOTATION_GUIDELINES.md](file:///c:/Users/HP/Documents/Super30/DineSight/ANNOTATION_GUIDELINES.md) for complete documentation.

---

## Phase 2 Extension: Advanced Video Intelligence & Temporal Event Engine

Phase 2 adds a deterministic temporal event layer converting detections, ByteTrack tracks, ROIs, and `TableStateEngine` transitions into structured SQLite events (`CUSTOMER_ENTERED`, `CUSTOMER_SEATED`, `STAFF_APPROACHED_TABLE`, `CUSTOMER_LEFT`) with deduplicated MP4 evidence clips and an optional failure-isolated async VLM hook:

- **Temporal Event Engine:** [temporal_event_engine.py](file:///c:/Users/HP/Documents/Super30/DineSight/backend/app/core/supervisor/temporal_event_engine.py) (`STAFF_CONFIRMED` / `STAFF_CANDIDATE` / `UNKNOWN` role guard, duplicate suppression cooldown, occlusion hysteresis)
- **Event Clip Recorder:** [clip_recorder.py](file:///c:/Users/HP/Documents/Super30/DineSight/backend/app/core/supervisor/clip_recorder.py) (pre/post rolling buffer, window deduplication, SHA-256 checksum, low-disk cutoff)
- **Optional Async VLM Adapter:** [vlm_interface.py](file:///c:/Users/HP/Documents/Super30/DineSight/backend/app/core/supervisor/vlm_interface.py) (local-only & disabled by default; error-isolated)
- **Supervisor Event API & RBAC Clips:** [supervisor_events.py](file:///c:/Users/HP/Documents/Super30/DineSight/backend/app/api/routes/supervisor_events.py)
- **Event Intelligence UI:** [EventIntelligence.jsx](file:///c:/Users/HP/Documents/Super30/DineSight/frontend/src/pages/EventIntelligence.jsx) (`/events`)

```powershell
# Run Phase 2 temporal event unit & integration tests
.\.venv\Scripts\python.exe -m unittest tests/test_phase2_event_engine.py -v

# Evaluate Phase 2 event precision/recall/F1 on verified CCTV benchmark
.\.venv\Scripts\python.exe evaluation/evaluate_phase2_events.py --gt evaluation/ground_truth/phase2_events_gt.json --output evaluation/results/phase2_events_eval.json
```

See [PHASE2_ARCHITECTURE_REPORT.md](file:///c:/Users/HP/Documents/Super30/DineSight/PHASE2_ARCHITECTURE_REPORT.md), [PHASE2_EVENT_TAXONOMY.md](file:///c:/Users/HP/Documents/Super30/DineSight/PHASE2_EVENT_TAXONOMY.md), [PHASE2_IMPLEMENTATION_REPORT.md](file:///c:/Users/HP/Documents/Super30/DineSight/PHASE2_IMPLEMENTATION_REPORT.md), and [PHASE2_EVALUATION_REPORT.md](file:///c:/Users/HP/Documents/Super30/DineSight/PHASE2_EVALUATION_REPORT.md).

---

## Phase 2.1 & 2.2: Accuracy Upgrade, 17-Keypoint Body Language, Local VLM & Waiter WSQI/RSQI

- **Temporal Event Engine (`temporal_rules_v1.2`)**: Multi-stage seating (`IDLE -> SEATING_CANDIDATE -> PRESENT`), 4-stage departure (`PRESENT -> TEMPORARILY_MISSING -> DEPARTURE_CANDIDATE -> DEPARTED`), low-FPS grace scaling, neighbor-table upper-torso bleed guard, and decoupled `detection_confidence` / `role_classification_confidence` / `event_confidence`.
- **17-Keypoint Pose Behavior & Unusual Event Analysis**: [pose_behavior_analyzer.py](file:///c:/Users/HP/Documents/Super30/DineSight/backend/app/core/supervisor/pose_behavior_analyzer.py) (`yolov8n-pose.pt`) extracts posture (`STANDING`, `SEATED`, `BENT_OR_LOW`), torso lean, raised-hand attention cues, and physical altercation candidates (`POSSIBLE_PHYSICAL_ALTERCATION`). Drop custom incident/fighting MP4 clips into `dataset/videos/incidents/` to inspect them automatically under `/events` -> **Analyze Behavior & VLM**.
- **Optional Local VLM Descriptions**: `HuggingFaceTB/SmolVLM-256M-Instruct` integration in [vlm_interface.py](file:///c:/Users/HP/Documents/Super30/DineSight/backend/app/core/supervisor/vlm_interface.py) (local-only, hourly-capped, error-isolated).
- **Waiter Service Quality (`WSQI` & `RSQI`)**: Calibrated ROIs for `ccvt7`, `ccvt8`, and `ccvt9` (`config/rois_ccvt7.json`, `config/rois_ccvt8.json`, `config/rois_ccvt9.json`) driving `/waiter-analytics` (`RSQI = 59.0` across 46 indexed shift seatings).

```powershell
# Run Phase 2.1 benchmark across verified CCTV segments & empty-hall negative test
$env:YOLO_CONFIG_DIR="$PWD\.ultralytics"
.\.venv\Scripts\python.exe evaluation/evaluate_phase2_events.py --gt evaluation/ground_truth/phase2_events_gt.json --output evaluation/results/phase2_1_events_eval.json

# Run Phase 2.1 accuracy + Phase 2.2 pose/VLM tests
.\.venv\Scripts\python.exe -m unittest tests/test_phase2_event_accuracy.py tests/test_phase2_2_behavior_vlm.py -v
```

See [PHASE2_1_AUDIT_REPORT.md](file:///c:/Users/HP/Documents/Super30/DineSight/PHASE2_1_AUDIT_REPORT.md), [PHASE2_1_ARCHITECTURE_REPORT.md](file:///c:/Users/HP/Documents/Super30/DineSight/PHASE2_1_ARCHITECTURE_REPORT.md), [PHASE2_1_EVALUATION_REPORT.md](file:///c:/Users/HP/Documents/Super30/DineSight/PHASE2_1_EVALUATION_REPORT.md), and [PHASE2_1_IMPLEMENTATION_REPORT.md](file:///c:/Users/HP/Documents/Super30/DineSight/PHASE2_1_IMPLEMENTATION_REPORT.md).
