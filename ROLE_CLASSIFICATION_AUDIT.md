# DineSight AI — Phase 1.2 Role Classification Technical Audit (`TASK 1`)
**Date:** December 19, 2026  
**Scope:** Complete pre-modification inspection of `CUSTOMER`, `WAITER`, `MANAGER`, and `UNKNOWN` classification across detection, tracking, crop extraction, heuristics, temporal aggregation, batch evaluation, APIs, and existing annotations.

---

## 1. End-to-End Pipeline Trace (Actual Code Behavior)

1. **Detection (`backend/app/core/detector.py`) & Tracking (`backend/app/core/tracker.py`):**
   - `YOLODetector` loads `data/models/yolov8n.pt` (COCO pretrained weights; `conf=0.25`, `iou=0.50`, `imgsz=640`). It outputs `person` (COCO class `0`), `chair` (`56`), `dining table` (`60`), and `COCO_TABLEWARE_CLASSES` (`39–45`: `bottle`, `wine glass`, `cup`, `fork`, `knife`, `spoon`, `bowl`).
   - `ByteTracker` runs `self.model.track(..., persist=True)` with `config/bytetrack_dinesight.yaml` (`track_high_thresh=0.25`, `track_low_thresh=0.10`, `new_track_thresh=0.20`, `track_buffer=60`, `match_thresh=0.80`, `fuse_score=True`).
   - Tracks without a ByteTrack ID (`box.id is None`) are skipped. Neither `YOLODetector` nor `ByteTracker` assigns restaurant roles.

2. **Person Crop Extraction (`RoleClassifier.extract_person_crop`, `role_classifier.py:265–296`):**
   - Receives `frame_bgr` and `[x1, y1, x2, y2]`, applies `pad_ratio=0.05` (`5%` box padding), clamps to frame bounds `[0..w, 0..h]`, validates `ch >= 8` and `cw >= 8`, and computes `aspect_h_over_w = bh / max(1.0, bw)`.
   - Notice that padded crops contain no occlusion mask or keypoint visibility metadata.

3. **Per-Frame Role Inference (`RoleClassifier.classify_person_crop`, `role_classifier.py:429–493`):**
   - **Mode 1 (`fine_tuned_checkpoint`):** Loads a PyTorch checkpoint (`EfficientNet-B0` or `ResNet-50`, trained head over `ROLE_CLASS_ORDER`), resizes crop to `128x256` RGB with ImageNet normalization (`mean=[0.485,0.456,0.406]`, `std=[0.229,0.224,0.225]`), and computes softmax probabilities. **Currently unused:** `models/role_classifier/` contains `.gitkeep` only (zero `.pt` checkpoints exist).
   - **Mode 2 (Active Default — `multi_cue_pretraining_baseline` via `_baseline_multicue_probs`, `role_classifier.py:325–427`):**
     - Guards out tiny/weak detections immediately to `UNKNOWN=0.70` when `det_conf < 0.35`, `min(crop_h, crop_w) < 20`, or `observations < 2`.
     - **Cue 1 (Mobility vs. Dwell):**
       - `active_floor_traversal` (`waiter_cues += 1`): `spatial_span >= 0.050` (track bbox moved `>= 5%` of frame diagonal) OR `mean_norm_displacement >= 0.030`.
       - `stationary_dwell` (`customer_cues += 1`): `observations >= 3`, `spatial_span <= 0.048`, `mean_disp <= 0.025`.
     - **Cue 2 (Bounding-Box Aspect `bh / bw`):**
       - `aspect >= 2.05` & `spatial_span >= 0.050` (`upright_mobile_posture`) -> `waiter_cues += 1`.
       - `aspect >= 2.40` & `spatial_span < 0.050` (`upright_full_body`) -> `waiter_cues += 1`.
       - `aspect <= 2.30` & `spatial_span <= 0.048` (`seated_aspect_profile`) -> `customer_cues += 1`.
     - **Cue 3 (Dwell Duration / Tableware Proximity):**
       - `observations >= 6` & `spatial_span <= 0.048` & `aspect <= 2.55` (`sustained_seated_dine`) -> `customer_cues += 1`.
       - Else if near COCO tableware (`center distance <= 0.14 * frame_diag`): `customer_cues += 1` when `spatial_span <= 0.048`, or `waiter_cues += 1` when `spatial_span >= 0.050`.
     - **Deterministic Probability Assignment:**
       - `waiter_cues >= 2 and customer_cues == 0` -> `WAITER = 0.63` (2 cues) or `0.68` (3 cues); `CUSTOMER = 0.16`; `MANAGER = 0.0`; remainder `UNKNOWN`.
       - `customer_cues >= 2 and waiter_cues == 0` -> `CUSTOMER = 0.70` (2 cues) or `0.78` (3 cues); `WAITER = 0.08`; `MANAGER = 0.0`; remainder `UNKNOWN`.
       - `customer_cues == 1 and waiter_cues == 0 and aspect <= 2.05` -> `CUSTOMER = 0.60`, `WAITER = 0.12`, `UNKNOWN = 0.28`.
       - Otherwise -> `CUSTOMER = 0.28`, `WAITER = 0.22`, `MANAGER = 0.0`, `UNKNOWN = 0.50`.
     - Per-frame verdict abstains to `UNKNOWN` if `probs["UNKNOWN"] >= best_non_unk` or `best_non_unk < frame_min_confidence (0.56)`.

4. **Track-Level Temporal Aggregation (`TrackRoleAggregator`, `role_classifier.py:98–188`):**
   - Stores every frame's `probs` dictionary in a list per `track_key` and takes an **unweighted arithmetic mean** across all observations (`mean_probs`).
   - Computes `margin = top_p - second_p` among `(CUSTOMER, WAITER, MANAGER)`.
   - Forces `UNKNOWN` if `observations < 2`, `unk_p >= top_p`, `top_p < 0.58`, or `margin < 0.12`.

5. **Batch Evaluation, Annotated Videos & Dashboard API (`evaluation/batch_evaluate.py`, `backend/app/api/routes/intelligence.py`):**
   - `_run_tracking_and_annotate()` runs ByteTrack sequentially across `60` consecutive frames (`annotate_stride=1`) from the clip midpoint (or start for `<120`-frame clips), computes full track trajectory (`observations`, `spatial_span_norm`), classifies every detection via `RoleClassifier`, aggregates via `TrackRoleAggregator`, remaps IDs sequentially (`#1..#N`), draws 2-pass boxes + compact pill badges (`_draw_compact_role_badge`), writes `<video_id>_annotated.mp4`, and returns `C/W/M/U` + `track_summaries`.
   - `intelligence.py` persists the JSON to SQLite (`intelligence_evaluations` table, isolated from live operational tables), exposes `/api/intelligence/results/{video_id}` and `/batch/results`, and streams the annotated MP4 to React (`RestaurantIntelligence.jsx`) via MJPEG (`/annotated-stream/{video_id}`).

6. **Existing Ground Truth & Annotations (`dataset/`, `eval/`):**
   - `dataset/annotations/dinesight_phase1.yaml` defines 7 classes (`customer`, `waiter`, `manager`, `dining_table`, `chair`, `tray`, `food`), but `dataset/frames/{train,validation,test}/labels/*.txt` currently contain **only unverified COCO starter draft boxes** (every human is draft class `0`; **0 verified waiter/manager annotations exist**).
   - `eval/ground_truth_*.json` contains table-occupancy/footfall ground truth only, with **zero role annotations**.
   - `dataset/manifests/videos.json` has `labels_verified: false` for `cctv1`, `ccvt7`, `ccvt8`, `ccvt9` (`PROVISIONAL_VISUAL_OBSERVATION_ONLY`), with `MANAGER` unconfirmed (`false` or `UNCERTAIN_NEEDS_REVIEW`).

---

## 2. Concrete Technical Limitations Identified

1. **Zero Visual Appearance Understanding in Default Mode:** `_baseline_multicue_probs()` **never inspects pixel content inside `crop_bgr`** (other than checking `ch, cw >= 20`). Uniforms, aprons, badges, held trays, menus, and handheld POS/notepads are completely invisible to the current baseline.
2. **Severe Structural Confusions from Posture + Mobility Rules:**
   - **Standing/Stationary Waiters Misclassified (`False Negative WAITER`):** In `ccvt7` (waiter cleaning table with spray bottle) and `ccvt9` (waiter standing beside table taking order with notepad), servers stand relatively stationary while leaning (`spatial_span < 0.050` or `aspect < 2.40`) — both fail Waiter Cues 1–2 (`W=0` reported in `batch_evaluate.py`!).
   - **Walking Customers Misclassified (`False Positive WAITER`):** Any customer walking cleanly through an aisle (`aspect >= 2.05` and `spatial_span >= 0.050`) hits Waiter Cue 1 + Cue 2 and becomes `WAITER` (`63%`).
   - **`MANAGER` Blindness:** Heuristic baseline hardcodes `MANAGER = 0.0` at all times; zero manager examples have been annotated.
3. **Rule-Derived Constants Masquerading as Probabilities:** Fixed lookup constants (`0.60`, `0.63`, `0.68`, `0.78`) appear in the dashboard (`Conf: 78%`) and video overlays even though they are uncalibrated heuristic weights, not calibrated model likelihoods.
4. **Unweighted Frame Averaging & Partial-Frame Pollution:** In `TrackRoleAggregator`, a track that sits visibly for 40 frames (`CUSTOMER`) and then gets briefly occluded (`1.0 UNKNOWN`) averages all frames equally without quality weighting or occlusion-resilient lock/hysteresis.
5. **Sampling Mismatch Between Steps:** `OccupancyClassifier` samples 3 separate bursts (`start/mid/end`) when gating Step 2, whereas `_run_tracking_and_annotate()` evaluates one 60-frame midpoint clip for Step 3/4 and annotated video output; similarly `RoleClassifier.evaluate_video()` differs from `_run_tracking_and_annotate()` (no sequential ID remap, different frame sample).
6. **Detector Coupling:** `YOLODetector` / `ByteTracker` drops low-visibility/partially occluded people under tables when COCO confidence drops below `0.20` and lacks custom `TRAY` or `WAITER`/`CUSTOMER` detection heads.
