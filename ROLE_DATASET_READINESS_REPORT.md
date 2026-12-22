# DineSight AI — Role Dataset Readiness Report (`PHASE 1.2`)
**Date:** December 20, 2026  
**Manifest:** [dataset/role_crops/role_crops_manifest.json](dataset/role_crops/role_crops_manifest.json)  
**Labeling Sheet:** [dataset/role_crops/role_labeling_sheet.csv](dataset/role_crops/role_labeling_sheet.csv)  
**Integrity Audit Script:** [dataset/audit_role_annotations.py](dataset/audit_role_annotations.py)

---

## 1. Extracted Person-Crop Integrity Audit (`183 / 183` Validated)

Every row in `role_labeling_sheet.csv` was cross-checked programmatically against its source MP4 video (`cctv1.mp4`, `ccvt7.mp4`, `ccvt8.mp4`, `ccvt9.mp4`), manifest split assignment, frame count, FPS timestamp, and pixel dimensions on disk:

- **Total Extracted Crops:** `183` (`cctv1`: `39`, `ccvt7`: `48`, `ccvt8`: `48`, `ccvt9`: `48`)
- **Integrity Check Result:** **`PASSED (0 issues)`** — every `crop_id`, `frame_index`, `timestamp_sec`, `track_id`, `split`, JPEG existence, and `(crop_width, crop_height)` matches exact source data.
- **Verified Count:** **`0 / 183`** (no heuristic predictions were written into `manual_role_label`).

---

## 2. Video-Level & Venue-Level Split Separation Audit

| Dataset / Artifact | `train` Videos | `validation` Videos | `test` Videos | Split Audit Verdict |
| :--- | :--- | :--- | :--- | :--- |
| **Role Crops (`183` crops)** | `cctv1`, `ccvt7`, `ccvt8` (`135` crops) | `ccvt9` (`48` crops) | **None (`0` crops)** | **Zero video-ID overlap**, but **`venue_resort_terrace_07` caveat** (`ccvt7`/`ccvt8` train share resort terrace venue with `ccvt9` validation) and **missing held-out `test` role crops**. |
| **Full Manifest (`15` entries)** | `cctv1`, `ccvt4`, `ccvt7`, `ccvt8`, `ccvt10` + 2 missing negatives (`office_01`, `shopping_01`) | `ccvt3`, `ccvt5`, `ccvt9` + 1 missing negative (`waiting_room_01`) | `ccvt2`, `ccvt6`, `ref_cctv_1796713816471` + 1 missing negative (`public_indoor_01`) | Zero `train` vs. `test` venue overlap (`ccvt2`, `ccvt6`, `1796713816471` strictly held out); **`1 / 15` manifest entries manually verified** (`ref_cctv_1796713816471`). |
| **Draft YOLO Frames (`1,288` boxes)** | `66` images (`673` boxes) | `36` images (`332` boxes) | `42` images (`283` boxes) | Clean complete-video separation, **`UNVERIFIED_COCO_STARTER_DRAFTS_ONLY`**. |

---

## 3. Insufficient Classes & Recommended Additional Footage

1. **`MANAGER` Class (`0` verified — Hardware/Data Gap):**
   - Visual inspection across `cctv1`, `ccvt7`, `ccvt8`, and `ccvt9` showed no unambiguous supervisor/manager instances. Do **not** fabricate manager annotations from podium hosts or formal guests.
   - *Recommendation:* Supply **2–3 dedicated restaurant clips showing verified managers** (e.g., distinct supervisory dress + greeting/coaching staff/POS overrides), OR train an initial **3-class `(CUSTOMER, WAITER, UNKNOWN)`** prototype first.
2. **Held-Out `test` Role Crops (`0` crops extracted in `test`):**
   - *Recommendation:* Extract and manually label unseen-venue `test` person crops from **`ccvt2.mp4`** and **`1796713816471.mp4`** before claiming generalization accuracy.
3. **`NON_RESTAURANT` Scene Clips (`4` Missing MP4 Slots):**
   - Required for Step 1 SceneClassifier (`dataset/videos/non_restaurant/office_01.mp4`, `shopping_01.mp4`, `waiting_room_01.mp4`, `public_indoor_01.mp4`).

---

## 4. Custom Model Training Prerequisites (All Gates Strictly Enforced)

Custom training (`models/train_role_classifier.py`, `models/train_scene_classifier.py`, `models/train_detector.py`) remains **BLOCKED** (`Ready=False`) until:
1. Integrity check passes (`PASSED` — `0` errors).
2. Annotator completes manual crop verification in `/annotate` (`role_labeling_sheet.csv`) with **`>= 40` verified `train` crops** and **`>= 15` verified `validation` crops** covering at least **`>= 20` `CUSTOMER`** and **`>= 15` `WAITER`** examples (plus **`>= 10` `MANAGER`** if training 4-class).
3. Run `.venv\Scripts\python.exe dataset/prepare_role_crops.py --organize` and `.venv\Scripts\python.exe dataset/audit_role_annotations.py`.
4. For Step 1 Scene & Step 3 YOLO fine-tuning: supply the 4 non-restaurant MP4s, manually verify `dataset/frames/` draft boxes in CVAT/Roboflow, and set `"labels_verified": true` in `dataset/manifests/videos.json`.
