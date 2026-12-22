# DineSight AI — Phase 2 Architecture Report
**Advanced Video Intelligence & Temporal Event Engine**

---

## 1. Repository Audit Summary (Reusable Foundation vs. Phase 2 Extensions)

An audit of the existing DineSight codebase identified the following reusable layers and newly added Phase 2 components:

| Architectural Layer | Existing Reusable Modules | Phase 2 Additions (`temporal_rules_v1.1`) |
| :--- | :--- | :--- |
| **Ingestion & Detection** | `VideoReader`, `YOLODetector` (`data/models/yolov8n.pt`) | Preserved unmodified (no YOLO base weights overwritten). |
| **Tracking** | `ByteTracker` (session-scoped integer track IDs, no biometric features) | Reused directly to feed `TemporalEventEngine`. |
| **Spatial Mapping** | `ROIManager`, `RegionOfInterest` | Added `reliably_visible` flag (`FR-06`) and `waiting`/`service_zones` zone support. |
| **State Machines** | `TableStateEngine`, `QueueMonitor`, `EntranceMonitor` | Preserved intact; consumed as state-transition inputs by `TemporalEventEngine`. |
| **Temporal Event Layer** | `PipelineEventAdapter` (Phase 3–4 telemetry snapshots) | Added [temporal_event_engine.py](file:///c:/Users/HP/Documents/Super30/DineSight/backend/app/core/supervisor/temporal_event_engine.py) emitting structured `StructuredTemporalEvent` records without per-frame DB writes. |
| **Clip Storage** | Existing static MJPEG stream (`/api/video/feed`) | Added [clip_recorder.py](file:///c:/Users/HP/Documents/Super30/DineSight/backend/app/core/supervisor/clip_recorder.py) rolling buffer, deduplicated MP4 writer, SHA-256 checksums, and disk-space cutoff. |
| **Exploratory VLM** | Scene/Role baseline classifiers | Added switchable, async, failure-isolated [vlm_interface.py](file:///c:/Users/HP/Documents/Super30/DineSight/backend/app/core/supervisor/vlm_interface.py) (`enabled=False` and cloud off by default). |
| **Database & Search** | `data/dinesight.db` (`SQLAlchemy 2.0`), `event_repository.py` | Added `TemporalEventRecord` (with `evidence_json`, `vlm_*` metadata), `VideoSegmentRecord`, and SQLite FTS5 `event_fts` via safe column migrations. |
| **API & RBAC** | FastAPI + PBKDF2-HMAC-SHA256 + JWT (`owner`, `manager`) | Added [supervisor_events.py](file:///c:/Users/HP/Documents/Super30/DineSight/backend/app/api/routes/supervisor_events.py) enforcing camera-scoped RBAC & audited clip streaming. |
| **Dashboard** | 8+ React 18 / Vite pages (`Overview`, `FloorPlan`, `LiveMonitor`, etc.) | Added dedicated [EventIntelligence.jsx](file:///c:/Users/HP/Documents/Super30/DineSight/frontend/src/pages/EventIntelligence.jsx) timeline & clip evidence inspector (`/events`). |

---

## 2. Phase 2 Processing Pipeline Architecture

```
VideoReader (MP4 / RTSP)
   │
   ▼
YOLODetector (YOLOv8n) ──► ByteTracker (Ephemeral IDs)
                                │
        ┌───────────────────────┼───────────────────────┐
        ▼                       ▼                       ▼
   ROIManager           TableStateEngine        EntranceMonitor
 (reliably_visible)    (VACANT/OCCUPIED/...)    (Directional LINE)
        └───────────────────────┼───────────────────────┘
                                │
                                ▼
                     TemporalEventEngine (temporal_rules_v1.1)
                     - Duplicate Suppression Cooldown (8s)
                     - Occlusion Grace Window (3s)
                     - Role Provenance Guard (STAFF_CONFIRMED / STAFF_CANDIDATE / UNKNOWN)
                     - Structured Evidence JSON
                                │
          ┌─────────────────────┴─────────────────────┐
          ▼                                           ▼
  EventClipRecorder (data/clips/)             SQLite + FTS5 Store
  - Pre/Post Rolling Buffer                   - temporal_events (rule truth)
  - Clip Window Deduplication                 - video_segments (SHA-256)
  - Disk Free Space Guard (FR-60)                     │
          │                                           │
          └──────────────► Async VLMDescriptionAdapter (OFF by default)
                           - Local-only, hourly budget cap
                           - Error-isolated ThreadPoolExecutor
                           - Writes vlm_* columns ONLY (never overwrites rules)
```

---

## 3. Architectural Design Principles

1. **Zero Replacement of Phase 1–6 Pipeline**: `VisionPipelineWorker` and `PipelineEventAdapter` remain fully backward-compatible; Phase 2 runs cleanly both as a non-blocking live worker hook and offline via `analyze_recorded_video_events`.
2. **Truth Layer Separation**: Deterministic rule fields (`event_type`, `system_caption`, `evidence_json`, `confidence`, `method`) are stored separately from optional model-generated VLM columns (`vlm_description`, `vlm_model_name`, `vlm_model_version`, `vlm_confidence`, `vlm_status`).
3. **Privacy-by-Design**: Zero facial recognition, zero appearance embeddings, zero emotional/intent inference as fact, anonymous filename convention (`<camera_id>_<clip_id>.mp4`), and authenticated clip serving only.
