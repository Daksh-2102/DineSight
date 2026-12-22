# DineSight AI — Phase 2.1 Architecture Report
## Temporal Event Accuracy Improvement, Pose Body Language, Local VLM & Waiter Attribution Integration

**Model Versions:**
- Temporal Event Engine: `temporal_rules_v1.2` / `candidate_rules_v1.2` (`backend/app/core/supervisor/temporal_event_engine.py`)
- Pose & Body Language Analyzer: `yolov8n-pose` (`backend/app/core/supervisor/pose_behavior_analyzer.py`)
- Local VLM Interface: `HuggingFaceTB/SmolVLM-256M-Instruct` (`backend/app/core/supervisor/vlm_interface.py`)
- Service Quality Engine: `compute_wsqi_for_track`, `compute_rsqi`, `run_weight_sensitivity_check` (`backend/app/core/supervisor/service_quality_index.py`)

---

## 1. End-to-End Architecture

DineSight AI extends the operational YOLOv8n + ByteTrack + ROIManager + TableStateEngine pipeline without replacing it:

```
Recorded / Live Video (MP4 / RTSP / dataset/videos/incidents/)
  ├─► YOLOv8n + ByteTrack (Tracker & ROIManager polygon assignment)
  │      ├──► RoleClassifier (multi-cue track role aggregation + tuple adapter)
  │      ├──► TableStateEngine (VACANT / OCCUPIED / WAITING_FOR_FOOD / DINING / UNKNOWN)
  │      └──► TemporalEventEngine (`temporal_rules_v1.2`)
  │             ├── CUSTOMER_ENTERED (tripwire crossing with entry dedup)
  │             ├── CUSTOMER_SEATED (`IDLE -> SEATING_CANDIDATE -> PRESENT`)
  │             ├── STAFF_APPROACHED_TABLE (decoupled det/role/event confidence)
  │             ├── CUSTOMER_LEFT (`PRESENT -> TEMPORARILY_MISSING -> DEPARTURE_CANDIDATE -> DEPARTED`)
  │             └── Candidate cues (`CUSTOMER_WAITING_ASSISTANCE`, `SERVICE_DELIVERY_ACTIVITY`, `UNUSUAL_INTERACTION`)
  ├─► YOLOv8n-Pose (`PoseBehaviorAnalyzer`)
  │      └── 17-keypoint posture (`STANDING`, `SEATED`, `BENT_OR_LOW`), torso lean,
  │          raised-hand attention cues, and short-interval wrist-velocity altercation checks
  └─► EventClipRecorder + SQLite (`data/dinesight.db`) + FastAPI (`/api/supervisor/*`)
         ├── Optional asynchronous local VLM (`LocalSmolVLMEngine` / `VLMDescriptionAdapter`)
         ├── Waiter Analytics & WSQI / RSQI (`waiter_metrics.py`)
         └── React Dashboard (`/events`, `/waiter-analytics`, `/incidents`, `/video-search`)
```

---

## 2. Core Phase 2.1 Temporal Engine Redesign (`temporal_rules_v1.2`)

### 2.1 Evidence-Based `CUSTOMER_SEATED` State Machine
- **Stages:** `IDLE -> SEATING_CANDIDATE -> PRESENT`
- **Confirmation Gate:** Requires sustained dwell (`seating_confirm_sec = 2.0`s default), minimum observations (`min_seating_observations = 3`), bounded displacement (`max_seated_disp_norm = 0.06`), and brief drop tolerance (`candidate_miss_grace_sec = 1.2`s).
- **Spatial Neighbor Bleed Guard (`_belongs_primarily_to_table`):** Evaluates bounding-box center, bottom anchor, and upper-torso anchor (`y1 + 0.36 * (y2 - y1)`) across all table ROIs. If a person's upper torso lies cleanly inside another table ROI while their feet/chair edge touch a foreground ROI, bleed onto the vacant neighbor table is rejected.

### 2.2 Multi-Stage `CUSTOMER_LEFT` State Machine
- **Stages:** `PRESENT -> TEMPORARILY_MISSING -> DEPARTURE_CANDIDATE -> DEPARTED`
- **Occlusion Immunity & Low-FPS Scaling:** A missing track enters `TEMPORARILY_MISSING` for `missing_grace_sec = 3.5`s (scaled by `1.3x` when `source_fps < 10.0`), then `DEPARTURE_CANDIDATE` until both `missing_grace_sec + departure_confirm_sec` (`7.5`s total) have elapsed AND the table is not actively held occupied. Re-appearance cancels departure immediately and restores `PRESENT`.
- **Falsy Zero-Timestamp Fix:** All `video_time_sec` timestamp checks use explicit `is not None` instead of Python truthiness (`or`), ensuring events starting at `t = 0.0s` preserve exact start timestamps.

### 2.3 Decoupled Confidence Schema (`STAFF_APPROACHED_TABLE`)
- **Role Tiers:**
  - `STAFF_CONFIRMED`: `role_conf >= staff_confirmed_threshold (0.85)` or manual override (`confirmed_staff_tracks`).
  - `STAFF_CANDIDATE`: `staff_candidate_min_conf (0.55) <= role_conf < 0.85`.
  - `UNKNOWN`: excluded from staff approach triggers.
- **Explicit Separation in Evidence Payload:**
  - `detection_confidence`: YOLO bounding-box confidence.
  - `role_classification_confidence`: multi-cue or manual role score.
  - `event_confidence`: proximity & dwell score for the table approach itself.

### 2.4 Role-Tuple Adapter & Kinematic History Propagation
- Fixed `analyze_recorded_video_events` in `temporal_event_engine.py` so tuple responses `(role, conf)` from `RoleClassifier.as_occupancy_role_fn()` are unpacked properly instead of stringified, and fed cumulative per-track `observations`, `mean_norm_displacement`, `spatial_span_norm`, and `tableware_tracks` so real waiter tracks in `ccvt7`, `ccvt8`, and `ccvt9` are attributed cleanly.

---

## 3. Point 1 Body Language & Local VLM Architecture
- **`PoseBehaviorAnalyzer` (`pose_behavior_analyzer.py`):** Uses `data/models/yolov8n-pose.pt` across paired short-interval frames (`~0.2s` gap, `reset_temporal_state()` between checkpoints) so wrist speed is normalized by `frame_diag / dt_sec` without cross-person leakage within the same frame.
- **Safe Incident Auto-Discovery:** `_discover_incident_videos()` scans `dataset/videos/incidents/` without allowing arbitrary filesystem traversal.
- **Local-Only Failure-Isolated VLM (`vlm_interface.py`):** `LocalSmolVLMEngine` runs only when explicitly requested (`use_local_vlm=True` or owner-enabled policy), uses `local_files_only=True` fallback, enforces `hourly_cap`, prefixes every generated note with `[Model-generated VLM insight - verify visually]`, and isolates exceptions to `status="error_isolated"` so deterministic events never break.
