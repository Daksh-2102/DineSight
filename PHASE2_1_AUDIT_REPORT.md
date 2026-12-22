# DineSight AI — Phase 2.1 Audit Report
**Temporal Event Engine Root-Cause Analysis & Improvement Plan**

---

## 1. Audited Codebase & Reusable Components

The following modules were inspected prior to any code changes:

- **Event Engine & Runner**: [temporal_event_engine.py](file:///c:/Users/HP/Documents/Super30/DineSight/backend/app/core/supervisor/temporal_event_engine.py) (`TemporalEventEngine`, `analyze_recorded_video_events`)
- **Spatial & State Modules**: [roi_manager.py](file:///c:/Users/HP/Documents/Super30/DineSight/backend/app/core/roi_manager.py), [state_engine.py](file:///c:/Users/HP/Documents/Super30/DineSight/backend/app/core/state_engine.py), [tracker.py](file:///c:/Users/HP/Documents/Super30/DineSight/backend/app/core/tracker.py)
- **Clip Recorder, DB, API & UI**: [clip_recorder.py](file:///c:/Users/HP/Documents/Super30/DineSight/backend/app/core/supervisor/clip_recorder.py), [vlm_interface.py](file:///c:/Users/HP/Documents/Super30/DineSight/backend/app/core/supervisor/vlm_interface.py), [pipeline_worker.py](file:///c:/Users/HP/Documents/Super30/DineSight/backend/app/core/pipeline_worker.py), [models.py](file:///c:/Users/HP/Documents/Super30/DineSight/backend/app/db/models.py), [connection.py](file:///c:/Users/HP/Documents/Super30/DineSight/backend/app/db/connection.py), [supervisor_events.py](file:///c:/Users/HP/Documents/Super30/DineSight/backend/app/api/routes/supervisor_events.py), [EventIntelligence.jsx](file:///c:/Users/HP/Documents/Super30/DineSight/frontend/src/pages/EventIntelligence.jsx), [supervisorService.js](file:///c:/Users/HP/Documents/Super30/DineSight/frontend/src/services/supervisorService.js), [App.jsx](file:///c:/Users/HP/Documents/Super30/DineSight/frontend/src/App.jsx), [Sidebar.jsx](file:///c:/Users/HP/Documents/Super30/DineSight/frontend/src/components/layout/Sidebar.jsx)
- **Evaluation & Tests**: [evaluate_phase2_events.py](file:///c:/Users/HP/Documents/Super30/DineSight/evaluation/evaluate_phase2_events.py), [phase2_events_gt.json](file:///c:/Users/HP/Documents/Super30/DineSight/evaluation/ground_truth/phase2_events_gt.json), [test_phase2_event_engine.py](file:///c:/Users/HP/Documents/Super30/DineSight/tests/test_phase2_event_engine.py)

### What Can Be Reused Unchanged
- `VideoReader`, `YOLODetector` (`yolov8n.pt`), `ByteTracker`, `ROIManager`, `TableStateEngine` (operational FSM stays intact for Phase 1–6 backward compatibility), `EventClipRecorder` (SHA-256 + deduplication), `VLMDescriptionAdapter` (async error isolation), `TemporalEventRecord` / `VideoSegmentRecord` SQLite tables, RBAC dependencies, and `/events` React timeline page.

---

## 2. Diagnostic Root Causes of Phase 2 False Positives

A frame-by-frame trace of YOLOv8n (`conf=0.18–0.20`) + `ROIManager` on `1796713816471.mp4` (`1920x1088 @ 6.0 FPS`) revealed the exact root causes of both benchmark false positives (`Precision=0.60, Recall=1.00, F1=0.75`):

### Issue A — Premature `CUSTOMER_LEFT` on `T2` (`8.17s`)
- **Observed trace**:
  - `f=18 (3.0s)`: `T2 = [(track 10, conf 0.24)]` (`CUSTOMER_SEATED` emitted).
  - `f=30–42 (5.0–7.0s)`: Back-turned dark-jacket customer at `T2` briefly dropped below YOLO confidence (`T2 = []` for ~`3.2s`).
  - `f=48 (8.0s)` & `f=54 (9.0s)`: `T2 = [(track 10, conf 0.39)]` and `[(track 10, conf 0.23)]` — **track #10 was visibly re-detected right at `8.0s`!**
- **Why `TemporalEventEngine` fired `CUSTOMER_LEFT` at `8.17s`**:
  1. `analyze_recorded_video_events` instantiated `TableStateEngine(..., release_time_sec=3.0)` and `TemporalEventEngine(..., occlusion_grace_sec=0.5)`.
  2. When `TableStateEngine` flipped transiently to `VACANT` around `7.67s`, `TemporalEventEngine` lacked a multi-stage departure FSM (`PRESENT → TEMPORARILY_MISSING → DEPARTURE_CANDIDATE → DEPARTED`), had only `0.5s` grace (`3` frames at `6 FPS`), and did not cancel departure confirmation when track detections returned at `8.0s`.

### Issue B — False `CUSTOMER_SEATED` on `T3` (`26.0s`, Track `U-71`)
- **Observed trace (`f=144–162`, `24.0–27.0s`)**:
  - Visual inspection of frame `f156` (`13:34:53`) confirms **`T3` (`[0.10..0.27, 0.75..0.99]`) is completely empty**, with only the front slatted chair visible.
  - At `f=150–162`, YOLOv8n emitted an elongated person/chair bounding box `[258, 547, 614, 1074]` (bottom-right normalized `x=0.13..0.32, y=0.50..0.99`) anchored by the foreground customer sitting at **`T2`** above `T3`.
- **Why `TemporalEventEngine` fired `CUSTOMER_SEATED` at `26.0s`**:
  1. Because the elongated box bottom-edge (`y=1074`) entered `T3` (`0.75..0.99`) for `~1.5s`, `TableStateEngine` (`dwell_time_sec=1.5s`) transitioned `T3` to `OCCUPIED`.
  2. `TemporalEventEngine` emitted `CUSTOMER_SEATED` immediately on that single state transition without verifying **track dwell confirmation inside `TemporalEventEngine`**, **minimum track observation continuity (`min_seating_obs`)**, **bbox vertical anchor / aspect plausibility**, or whether an `UNKNOWN`-role transient overlap merely clipped the corner of `T3`.

### Issue C — Role Confidence vs. Event Confidence Blending (`STAFF_APPROACHED_TABLE`)
- Previously `temporal_event_engine.py` computed `event_confidence = 0.60 + 0.35 * role_conf`, conflating heuristic role classification confidence with spatial-temporal event confidence, and promoted heuristic `STAFF_CANDIDATE` without a dedicated three-tier distinction (`STAFF_CONFIRMED` vs `STAFF_CANDIDATE` vs `UNKNOWN`).

---

## 3. Missing Validation & Evaluation Gaps

1. **Multi-class real CCTV coverage**: Previous `phase2_events_gt.json` tested `CUSTOMER_SEATED` (`1796713816471.mp4`) and negative empty room (`ccvt3.mp4`). `eval/ground_truth_1796713816471.json` already verifies `T2` turning `VACANT` between `330s` and `816s` (`CUSTOMER_LEFT`), and we should include verified later departure windows in `phase2_events_gt.json` while inspecting `ccvt8.mp4` / `ccvt9.mp4` for verified approach/seating segments without fabricating annotations.
2. **Metric Reporting Rule (Task E #6)**: Empty negative videos (`ccvt3.mp4`) with `0` GT and `0` predictions must be explicitly reported as **`negative_zero_event_pass`** (`FP=0`), not artificially inflating `Precision=1.0, Recall=1.0`.
3. **Additional Metrics**: Must report per-class P/R/F1, false alarms per video minute, event detection latency, memory/CPU overhead, and before-vs-after comparison.

---

## 4. Proposed Incremental Changes

1. **Stage 3 (`CUSTOMER_LEFT` Multi-Stage Departure FSM)**:
   - Implement explicit `PRESENT → TEMPORARILY_MISSING → DEPARTURE_CANDIDATE → DEPARTED` per-table state tracking using `last_visible_ts`, track re-appearance cancellation, low-FPS scaling (`fps < 10`), and configurable `missing_grace_sec` + `departure_confirm_sec`.
2. **Stage 4 (`CUSTOMER_SEATED` Temporal & Spatial Confirmation)**:
   - Implement explicit per-table `SEATING_CANDIDATE → SEATED_CONFIRMED` confirmation window requiring sustained track presence (`seating_confirm_sec`), minimum frame observations (`min_seating_observations`), track spatial stability inside the table ROI (filtering transient passing/corridor tracks and elongated neighbor-table chair extensions where torso anchor belongs outside `T3`).
3. **Stage 5 (`STAFF_APPROACHED_TABLE` Confidence Separation)**:
   - Decouple `detection_confidence`, `role_confidence`, and `event_confidence`; enforce `STAFF_CONFIRMED` (`role_confidence >= staff_confirmed_threshold` or manual override), `STAFF_CANDIDATE` (`>= staff_candidate_min_conf`), and `UNKNOWN` (`< staff_candidate_min_conf`).
4. **Stage 6 (`evaluate_phase2_events.py` & `phase2_events_gt.json`)**:
   - Compute per-class P/R/F1, false alarms/minute, detection latency, `psutil` RAM/CPU + pure engine overhead, separate real CCTV vs synthetic results, and report empty negative clips accurately without fake `P=1, R=1`.
5. **Regression Risks**:
   - Existing Phase 2 tests (`test_phase2_event_engine.py`, `test_srs_supervisor_modules.py`) call `process_frame_state` with fewer frames; all defaults and explicit test constructor args must keep short-sequence tests green or configure confirmation windows cleanly without weakening assertions.
