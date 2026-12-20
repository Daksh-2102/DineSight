# DineSight AI — Phase 1 Implementation Report
**Scope:** Restaurant Scene Understanding, Occupancy Classification & Customer/Waiter/Manager Role Classification (`Phases A–I`)  
**Date:** December 19, 2026

---

## 1. Status Classification (Strict Truthfulness Breakdown)

### A. Implemented
- **Phase A — Repository Audit & Video Ingestion Verification:**
  - Verified all existing DineSight operational components (`VideoReader`, `YOLODetector`, `ByteTracker`, `ROIManager`, `TableStateEngine`, `QueueMonitor`, `EntranceMonitor`, FastAPI REST APIs, SQLite ORM, and React dashboard) remained untouched.
  - Probed all **10 newly uploaded CCTV clips** (`cctv1.mp4`, `ccvt2.mp4`–`ccvt10.mp4`) alongside existing `1796713816471.mp4` and `data/sample_videos/pedestrians_surveillance.mp4`.
- **Phase B — Dataset Organization & Manifest (`dataset/`):**
  - Created structured folders: `dataset/{videos,frames,annotations,ground_truth,manifests}`, `models/{scene_classifier,role_classifier,detection}`, and `evaluation/{results,reports}`.
  - Authored [DATASET_DOCUMENTATION.md](DATASET_DOCUMENTATION.md), [ANNOTATION_GUIDELINES.md](ANNOTATION_GUIDELINES.md), [dataset/manifests/videos.json](dataset/manifests/videos.json), and [dataset/validate_manifest.py](dataset/validate_manifest.py) with complete-video + `venue_group` split separation (`venue_resort_terrace_07` grouped across `ccvt7`/`ccvt8`/`ccvt9`).
- **Phase C — Step 1: Restaurant vs. Non-Restaurant (`RESTAURANT | NON_RESTAURANT | UNCERTAIN`):**
  - Implemented [backend/app/core/intelligence/scene_classifier.py](backend/app/core/intelligence/scene_classifier.py) (`SceneClassifier`): EfficientNet-B0 / ResNet-50 backbones, exact-set ImageNet semantic grouping (fixing false substring matches), custom 2-class checkpoint loading, `64x64` grayscale L1 near-duplicate suppression, confidence/consistency aggregation, optional `open_clip` VLM hook, and explicit `UNCERTAIN` abstention.
- **Phase D — Step 2: Empty vs. Non-Empty (`EMPTY | NON_EMPTY | UNCERTAIN | NOT_APPLICABLE`):**
  - Implemented [backend/app/core/intelligence/occupancy_classifier.py](backend/app/core/intelligence/occupancy_classifier.py) (`OccupancyClassifier`): Step 1 scene gating, multi-burst `ByteTracker` tracking (`include_tableware=True`), visibility checks (brightness, Laplacian blur variance, Canny edge density), temporal consecutive hysteresis smoothing, and `role_classifier_fn` integration excluding confirmed `WAITER` and `MANAGER` tracks from customer occupancy counts.
- **Phase E — Step 3/4: Role Classification & Split-Isolated Frame Dataset:**
  - Implemented [backend/app/core/intelligence/role_classifier.py](backend/app/core/intelligence/role_classifier.py) (`RoleClassifier`, `TrackRoleAggregator`, `PersonRole`): safe person-crop extraction, 4-class crop head checkpoint loader, conservative anti-shortcut multi-cue baseline (forbids heuristic `MANAGER` guesses and refuses single-cue `WAITER` labels), and per-track temporal smoothing with `UNKNOWN` margin/confidence abstention.
  - Created [dataset/annotations/dinesight_phase1.yaml](dataset/annotations/dinesight_phase1.yaml) (7-class schema) and [dataset/prepare_phase_e_dataset.py](dataset/prepare_phase_e_dataset.py), extracting **`144` images** (`66` train, `36` validation, `42` test) and `1,288` COCO draft starter boxes cleanly isolated by video.
- **Phase F — Reproducible Training & Readiness Scaffolding:**
  - Implemented [models/training_utils.py](models/training_utils.py), [models/train_scene_classifier.py](models/train_scene_classifier.py), [models/train_role_classifier.py](models/train_role_classifier.py), [models/train_detector.py](models/train_detector.py), and [evaluation/metrics.py](evaluation/metrics.py), guarded against unverified/leaking datasets and tuned safely (`batch=4`, `workers=2`) for RTX 2050 4 GB VRAM.
- **Phase G — Multi-Video Sequential Batch Evaluator:**
  - Implemented [evaluation/batch_evaluate.py](evaluation/batch_evaluate.py): single-command sequential inference across all manifest videos, fault tolerance on missing/corrupt MP4s, annotated MP4 video generation (`evaluation/results/annotated_videos/`), per-video JSONs, combined CSV/JSON exports, and baseline confusion matrices.
- **Phase H — Isolated Backend, SQLite & React Dashboard Integration:**
  - Added isolated `IntelligenceEvaluationRecord` SQLAlchemy model in [backend/app/db/models.py](backend/app/db/models.py).
  - Implemented `/api/intelligence/*` REST, MJPEG annotated stream, MP4 download, background sequential batch runner, and CSV/JSON export endpoints in [backend/app/api/routes/intelligence.py](backend/app/api/routes/intelligence.py) with Owner/Manager RBAC.
  - Built [RestaurantIntelligence.jsx](frontend/src/pages/RestaurantIntelligence.jsx) (`/intelligence`), [BatchEvaluation.jsx](frontend/src/pages/BatchEvaluation.jsx) (`/batch`), and [intelligenceService.js](frontend/src/services/intelligenceService.js), integrated into [App.jsx](frontend/src/App.jsx) and [Sidebar.jsx](frontend/src/components/layout/Sidebar.jsx).

### B. Tested (Automated Software Verification)
- **Full Regression Suite:** **`166 / 166` automated unit & integration tests passing** (`python -m unittest discover -s tests -p "test_*.py" -v` in `104.798s`), including **24 new Phase 1 tests** across:
  - `tests/test_scene_classifier.py` (`6/6`)
  - `tests/test_occupancy_classifier.py` (`5/5`)
  - `tests/test_role_classifier.py` (`6/6`)
  - `tests/test_batch_and_training.py` (`3/3`)
  - `tests/test_api_intelligence.py` (`4/4` — RBAC 401/403, traversal block, DB isolation, and live end-to-end inference on `ccvt3` + `pedestrians_surveillance.mp4`)
- **Frontend Production Build:** `npm run build` (`vite build`) completed cleanly in `5.77s` (`2,126` modules).
- **Live Batch Pipeline Execution:** Executed `evaluation/batch_evaluate.py` across all 15 manifest entries (`11` completed, `4` gracefully logged `MISSING_FILE`, `0` unexpected failures).

### C. Validated vs. Not Yet Trained / Blocked on External Inputs
- **Validated on Real Video Baselines (Zero-Training Models):** Software execution, frame decoding, ByteTrack persistence, `EMPTY` vs `NON_EMPTY` temporal hysteresis, `UNKNOWN` abstention, and DB/API isolation are verified against actual `.mp4` inputs (`11` manifest videos + `pedestrians_surveillance.mp4`).
- **Not Yet Custom-Trained (No Fake Claims):** Custom fine-tuning of `EfficientNet-B0` scene/role weights and the 7-class YOLO detector has **not** been executed because training prerequisites are not yet satisfied:
  1. **Missing 4 Non-Restaurant Videos:** `office_01.mp4`, `shopping_01.mp4`, `waiting_room_01.mp4`, and `public_indoor_01.mp4` remain missing.
  2. **Manual Annotation Review Required:** The `1,288` draft `.txt` boxes in `dataset/frames/` need human verification/relabeling (`customer` vs `waiter` vs `manager`, plus `dining_table` and `tray`) in CVAT or Roboflow, and provisional ground-truth flags in `dataset/manifests/videos.json` must be marked `labels_verified: true`.
  3. **Missing Verified `MANAGER` Examples:** No clear `MANAGER` samples were confirmed across the 10 uploaded CCTV clips.

### D. Future Work
1. Collect the 4 non-restaurant indoor MP4 videos and additional verified `MANAGER` clips.
2. Complete CVAT/Roboflow annotation review on the extracted split-isolated frames (`dataset/frames/{train,validation,test}`).
3. Execute `models/train_scene_classifier.py`, `models/train_role_classifier.py`, and `models/train_detector.py` cleanly once readiness passes, then re-run `evaluation/batch_evaluate.py --scene-checkpoint ... --role-checkpoint ... --yolo-weights ...` to measure validated post-training accuracy on held-out unseen `test` videos (`ccvt2`, `ccvt6`, `1796713816471`, `public_indoor_01`).
4. Extend `OccupancyClassifier.extensible_occupancy_level` from binary `EMPTY`/`OCCUPIED_NON_EMPTY` to multi-tier `PARTIALLY_OCCUPIED` and `FULL` utilization levels once dining-table detector mAP is validated.
