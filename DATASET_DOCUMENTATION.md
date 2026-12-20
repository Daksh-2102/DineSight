# DineSight AI — Phase 1 Dataset Documentation & Classification Design

**Scope:** Phase B Dataset Organization, Readiness Assessment, Split Policy, and Pre-Training Design for Scene Classification & Occupancy Classification.  
**Manifest:** `dataset/manifests/videos.json`  
**Status Date:** `2026-12-19`  

---

## 1. Directory Organization (Non-Destructive)

All original files (`cctv1.mp4`, `ccvt2.mp4`–`ccvt10.mp4`, `1796713816471.mp4`, `data/models/yolov8n.pt`, existing backend/dashboard/tests) are preserved untouched. New Phase 1 directories are structured cleanly alongside them:

```text
dataset/
  videos/
    restaurant/         # Optional future restaurant clips
    non_restaurant/     # Slots for 4 required non-restaurant indoor MP4s
  frames/
    train/              # Extracted keyframes for training split only
    validation/         # Extracted keyframes for validation split only
    test/               # Extracted keyframes for held-out test split only
  annotations/          # Exported YOLO/COCO label files from CVAT/Roboflow
  ground_truth/         # Manually verified video/frame ground-truth JSONs
  manifests/
    videos.json         # Central video inventory & split manifest
  validate_manifest.py  # Read-only manifest & readiness verification script

models/
  scene_classifier/     # Saved Step 1 ResNet/EfficientNet checkpoints
  role_classifier/      # Saved Step 4 crop/temporal role classifier weights
  detection/            # Custom fine-tuned YOLO weights (never overwrites yolov8n.pt)

evaluation/
  results/              # Per-video & combined Phase 1 JSON/CSV results
  reports/              # Confusion matrices and Phase 1 evaluation summaries
```

---

## 2. Registered Video Inventory (`dataset/manifests/videos.json`)

> [!IMPORTANT]
> All scene, occupancy, and role labels below for the 10 newly uploaded clips are **PROVISIONAL** visual estimates derived from start/middle/end frames and baseline YOLO inspections. **`labels_verified` is `false` until manually verified.** No model accuracy figures are reported or claimed for these clips.

### A. User-Supplied Restaurant CCTV Videos (10 Clips — Unchanged)

| Video ID | File | Resolution & FPS | Frames / Duration | Provisional Scene | Provisional Occupancy | Provisional Roles Observed | Verification Status |
| :--- | :--- | :---: | :---: | :--- | :--- | :--- | :--- |
| `cctv1` | `cctv1.mp4` | `1280x720` @ `29.97` | `17,815` / `594.43s` | `RESTAURANT` | `NON_EMPTY` | Customer (`Y`), Waiter/Host (`Y`), Manager (`Uncertain`) | `UNVERIFIED_PROVISIONAL` |
| `ccvt2` | `ccvt2.mp4` | `1280x720` @ `24.00` | `359` / `14.96s` | `RESTAURANT` | `NON_EMPTY` | Customer (`Y`), Waiter (`N`), Manager (`N`) | `UNVERIFIED_PROVISIONAL` |
| `ccvt3` | `ccvt3.mp4` | `1280x720` @ `25.00` | `253` / `10.12s` | `RESTAURANT` | `EMPTY` | None (`0` people detected start/mid/end) | `UNVERIFIED_PROVISIONAL` |
| `ccvt4` | `ccvt4.mp4` | `596x336` @ `23.98` | `194` / `8.09s` | `RESTAURANT` | `EMPTY` | None (`0` people detected start/mid/end) | `UNVERIFIED_PROVISIONAL` |
| `ccvt5` | `ccvt5.mp4` | `898x506` @ `23.98` | `340` / `14.18s` | `RESTAURANT` | `NON_EMPTY` | Customer (`Y` — back-right table), Waiter (`N`), Manager (`N`) | `UNVERIFIED_PROVISIONAL` |
| `ccvt6` | `ccvt6.mp4` | `960x720` @ `50.00` | `1,436` / `28.72s` | `RESTAURANT` | `EMPTY` | None (`0` people detected start/mid/end) | `UNVERIFIED_PROVISIONAL` |
| `ccvt7` | `ccvt7.mp4` | `596x336` @ `29.97` | `671` / `22.39s` | `RESTAURANT` | `NON_EMPTY` | **Customer (`Y`) + Uniformed Waiter (`Y`)** | `PRIORITY_ROLE_CANDIDATE` |
| `ccvt8` | `ccvt8.mp4` | `596x336` @ `29.97` | `511` / `17.05s` | `RESTAURANT` | `NON_EMPTY` | **Customer (`Y`) + Uniformed Staff (`Y`)** | `PRIORITY_ROLE_CANDIDATE` |
| `ccvt9` | `ccvt9.mp4` | `596x336` @ `29.97` | `596` / `19.89s` | `RESTAURANT` | `NON_EMPTY` | **Customer (`Y`) + Uniformed Waiter w/ Notepad (`Y`)** | `PRIORITY_ROLE_CANDIDATE` |
| `ccvt10` | `ccvt10.mp4` | `898x506` @ `29.97` | `600` / `20.02s` | `RESTAURANT` | `EMPTY` | None (`0` people detected start/mid/end) | `UNVERIFIED_PROVISIONAL` |

*(Plus existing repository reference recording: `ref_cctv_1796713816471` (`1796713816471.mp4`, `1920x1088` @ `6.0 FPS`, `9,793` frames / `1,632.16s`), verified for occupancy/scene on 9 keyframes; roles unannotated.)*

### B. Missing Non-Restaurant Video Slots (4 Required MP4 Uploads)

Because all 10 uploaded clips show restaurants, **4 non-restaurant indoor slots** are pre-registered in `dataset/manifests/videos.json` so you can drop real MP4s into `dataset/videos/non_restaurant/`:

| Slot Video ID | Expected Path | Target Environment | Why Needed | Status |
| :--- | :--- | :--- | :--- | :--- |
| `non_restaurant_office_01` | `dataset/videos/non_restaurant/office_01.mp4` | Office / workspace | Tests desks & seated office workers vs. restaurant dining | `MISSING_AWAITING_USER_UPLOAD` |
| `non_restaurant_shopping_01` | `dataset/videos/non_restaurant/shopping_01.mp4` | Shopping aisle / retail store | Tests standing/walking shoppers & shelves vs. diners | `MISSING_AWAITING_USER_UPLOAD` |
| `non_restaurant_waiting_room_01` | `dataset/videos/non_restaurant/waiting_room_01.mp4` | Clinic / transit waiting room | Critical hard negative: chairs + seated people with no food service | `MISSING_AWAITING_USER_UPLOAD` |
| `non_restaurant_public_indoor_01` | `dataset/videos/non_restaurant/public_indoor_01.mp4` | Lobby / corridor / hall | Tests indoor non-dining pedestrian flow | `MISSING_AWAITING_USER_UPLOAD` |

---

## 3. Recommended Complete-Video Split (Train / Validation / Test)

Splitting randomly by adjacent frame leaks near-identical camera backgrounds between training and testing. Furthermore, visual inspection revealed that **`ccvt7.mp4`, `ccvt8.mp4`, and `ccvt9.mp4` were recorded in the exact same open-air resort restaurant venue** (`venue_resort_terrace_07`, matching wooden slats, woven pendant lights, and burgundy-white uniforms).

To prevent venue leakage into the final held-out test set:

| Split | Video IDs Included | Composition & Rationale |
| :--- | :--- | :--- |
| **Train** | `cctv1`, `ccvt7`, `ccvt8`, `ccvt4`, `ccvt10` + `office_01`, `shopping_01` *(pending)* | 3 occupied (`cctv1` busy lobby/dining + `ccvt7`/`ccvt8` primary customer/waiter pairs), 2 empty (`ccvt4`, `ccvt10`), plus 2 non-restaurant scenes |
| **Validation** | `ccvt5`, `ccvt9`, `ccvt3` + `waiting_room_01` *(pending)* | Tune confidence thresholds, temporal smoothing, and waiter/customer weights. *(Note: `ccvt9` shares `venue_resort_terrace_07` with `ccvt7`/`ccvt8`, so treat `ccvt9` strictly as same-venue validation, not unseen-venue proof.)* |
| **Test (Held-Out Unseen Venues)** | `ccvt2`, `ccvt6`, `ref_cctv_1796713816471` + `public_indoor_01` *(pending)* | **Zero venue overlap** with train/validation: tests unseen occupied cafe (`ccvt2`), unseen empty overhead CCTV (`ccvt6`), long 27m cafe CCTV (`1796713816471`), and unseen indoor non-restaurant space |

---

## 4. Architecture Design: Tasks A & B (Before Training)

### Task A — `RESTAURANT` / `NON_RESTAURANT` / `UNCERTAIN`

1. **Why Not Rely Only on YOLO Object Counts?**  
   Pretrained COCO `yolov8n.pt` misidentified ceiling lamps as `sink` (`ccvt2`, `ccvt6`) or `umbrella` (`cctv1`), and an office breakroom or clinic waiting area also has `chair` and `dining table` detections. Dedicated whole-frame visual representation is needed.
2. **Model Choice (`models/scene_classifier/`):**
   - **Primary Candidate:** Lightweight `torchvision` **EfficientNet-B0** (or **ResNet-50** / **MobileNetV3-Large**) transfer-learned with a 2-class head (`RESTAURANT`, `NON_RESTAURANT`) trained on whole-frame RGB inputs (`224x224`, ImageNet mean/std normalization). Runs comfortably on CPU or RTX 2050 (`< 10 ms/frame`).
   - **Optional Non-Mandatory Baseline Comparison:** Zero-shot **CLIP** (`ViT-B/32`) text-image similarity comparing prompts such as *"CCTV view of a restaurant dining room with tables"* vs *"office, retail store, or waiting room"* (only as an optional comparison script, never a mandatory external API dependency).
3. **Frame Sampling & Near-Duplicate Suppression:**
   - Sample at most 1 frame every `2.0 s` (capped at e.g. `max_frames = 24` evenly spaced frames per video so 10-minute clips stay fast).
   - Skip redundant static frames by comparing resized grayscale histogram correlation (or L1 pixel delta `< 0.015`) against the previous kept frame while enforcing a minimum representative floor (at least 5 diverse frames if video duration allows).
4. **Confidence Aggregation & `UNCERTAIN` Policy:**
   - Compute softmax probabilities `[P(RESTAURANT), P(NON_RESTAURANT)]` per sampled frame.
   - Measure **mean probability** ($\bar{p}$) and **cross-frame agreement consistency** (`fraction of frames agreeing on top class`).
   - Return `UNCERTAIN` whenever:
     - Too few valid frames decoded (`< 3`), OR
     - Max mean confidence `< 0.65` (weak visual signal / ambiguous decor), OR
     - Frame consistency `< 0.70` (conflicting predictions across camera panning or scene transitions).

---

### Task B — `EMPTY` / `NON_EMPTY` / `UNCERTAIN` (Restaurant Videos Only)

Executes **only** when Step 1 returns `RESTAURANT` (if Step 1 is `NON_RESTAURANT` or `UNCERTAIN`, skip occupancy or mark `NOT_APPLICABLE` / `UNCERTAIN`).

1. **Core Logic (Customers Only, Never Blind Person Counts):**
   - Run person detection + ByteTrack + Step 4 role classifier per sampled frame (`1–2 FPS`).
   - Count `customer_candidates` = tracks classified as `CUSTOMER` (plus track-verified seated table occupants when role classifier confidence is pending, **explicitly excluding confirmed `WAITER` and `MANAGER` tracks** so a solo waiter cleaning an empty dining room does not falsely trigger `NON_EMPTY`).
2. **Temporal Smoothing (Hysteresis):**
   - Slide a confirmation window (e.g., `K >= 3` consecutive or rolling frames across `>= 2.0 s` of video):
     - A brief `1`-frame false positive detection on a chair or waiter cannot flip `EMPTY` -> `NON_EMPTY`.
     - Requires sustained `customer_count >= 1` (or `>= 1` customer-role track confirmed over the temporal buffer) to vote `NON_EMPTY`.
3. **Occlusion & Visibility Safety (`UNCERTAIN`):**
   - Compute frame quality / visibility metrics (extreme blur/Laplacian variance, dark underexposed frame mean brightness `< 25`, camera glare/obstruction covering dining zone).
   - If frames are heavily obstructed or tracking confidence on all detected humans falls in the ambiguous band (`all people = UNKNOWN` with `0` clear customer/staff separation), output **`UNCERTAIN`** instead of claiming the restaurant is empty.
4. **Extensibility:**
   - Architecture stores `customer_count`, `table_utilization_ratio`, and `chair_occupancy_ratio` alongside the binary verdict so a later phase can subdivide `NON_EMPTY` into `PARTIALLY_OCCUPIED` and `FULL` cleanly without changing the interface.

---

## 5. Dataset Readiness Report (Current State)

| Readiness Check | Current Status | Details |
| :--- | :---: | :--- |
| **10 Restaurant Videos Registered & Readable** | **READY** | `cctv1.mp4` + `ccvt2.mp4`–`ccvt10.mp4` (plus `1796713816471.mp4`) all open and decode cleanly |
| **Manifest & Split Separation** | **READY** | `dataset/manifests/videos.json` created with venue-grouped splits |
| **Annotation Guidelines** | **READY** | `ANNOTATION_GUIDELINES.md` defines 7 classes + `UNKNOWN` + anti-shortcut rules |
| **Non-Restaurant Dataset Slots** | **BLOCKED (4 Missing)** | `office_01.mp4`, `shopping_01.mp4`, `waiting_room_01.mp4`, `public_indoor_01.mp4` await user MP4s |
| **Manual Ground-Truth Verification** | **NOT READY (`0 / 10`)** | Scene, occupancy, and role presence labels on the 10 new clips are provisional only |
| **Role Bounding-Box Labels (`CUSTOMER`/`WAITER`/`MANAGER`)** | **NOT READY** | Priority clips (`ccvt7`, `ccvt8`, `ccvt9`, `cctv1`) require CVAT/Roboflow annotation |
| **`MANAGER` Class Examples** | **INSUFFICIENT GAP** | No verified manager instances observed in the 10 clips; needs dedicated labeled footage or `UNKNOWN` fallback |
| **PyTorch CUDA & Pretrained Backbones** | **CPU-ONLY OFFLINE** | RTX 2050 (4 GB) hardware exists, but `.venv` runs `torch 2.15.0+cpu` and cache has no ResNet/EfficientNet weights |

**Required Before Any Custom Model Training Begins:**
1. Supply the 4 non-restaurant indoor MP4 videos into `dataset/videos/non_restaurant/`.
2. Manually verify all video-level scene/occupancy labels in `dataset/manifests/videos.json` (`labels_verified: true`).
3. Annotate frames from `ccvt7`, `ccvt8`, `ccvt9` (and `cctv1`) in CVAT/Roboflow following `ANNOTATION_GUIDELINES.md` for `CUSTOMER` & `WAITER` (plus additional `MANAGER` clips if 3-role supervised training is required).
4. Install CUDA PyTorch (optional for GPU speed on RTX 2050) and download pretrained ResNet/EfficientNet weights when ready for Phase C/F.
