# DineSight AI — Phase 1 Evaluation Report
**Evaluation Run Date:** December 19, 2026  
**Hardware Environment Observed:** CPU PyTorch (`2.15.0+cpu`, OpenCV `5.0.0`, `YOLOv8n` + `ByteTrack`, `EfficientNet-B0`); NVIDIA GeForce RTX 2050 (`4096 MiB`) present in system hardware, running sequential 1-worker inference safely on CPU without CUDA torch installed in `.venv`.  
**Ground-Truth Verification Status:** **`PROVISIONAL_UNVERIFIED_BASELINE_ONLY`** (10 uploaded restaurant clips + 1 reference clip have provisional visual labels only; 4 non-restaurant manifest slots await user MP4 upload).

---

## 1. Combined Multi-Video Batch Run (`evaluation/batch_evaluate.py`)

Executed single-command sequential pipeline (`--manifest dataset/manifests/videos.json --output evaluation/results --max-annotated-frames 40`), completing all **11 available videos** and handling **4 missing non-restaurant slots** without error crashes in **`32.33s`** total runtime.

| Video ID | Split | Batch Status | GT Scene *(Provisional)* | Pred Scene (Conf) | GT Occupancy | Pred Occupancy | Unique Tracks | `CUSTOMER` | `WAITER` | `MANAGER` | `UNKNOWN` | Clip FPS | Total Time |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cctv1` | `train` | `COMPLETED` | `RESTAURANT` | `NON_RESTAURANT` (`0.807`) | `NON_EMPTY` | `NOT_APPLICABLE` | `0` | `0` | `0` | `0` | `0` | `90.6` | `2.60s` |
| `ccvt2` | `test` | `COMPLETED` | `RESTAURANT` | `NON_RESTAURANT` (`0.854`) | `NON_EMPTY` | `NOT_APPLICABLE` | `0` | `0` | `0` | `0` | `0` | `130.0` | `1.31s` |
| `ccvt3` | `validation` | `COMPLETED` | `RESTAURANT` | `RESTAURANT` (`0.995`) | `EMPTY` | `EMPTY` | `0` | `0` | `0` | `0` | `0` | `105.5` | `1.91s` |
| `ccvt4` | `train` | `COMPLETED` | `RESTAURANT` | `UNCERTAIN` (`0.596`) | `EMPTY` | `UNCERTAIN` | `0` | `0` | `0` | `0` | `0` | `912.8` | `0.44s` |
| `ccvt5` | `validation` | `COMPLETED` | `RESTAURANT` | `RESTAURANT` (`0.903`) | `NON_EMPTY` | `EMPTY` | `0` | `0` | `0` | `0` | `0` | `214.0` | `1.79s` |
| `ccvt6` | `test` | `COMPLETED` | `RESTAURANT` | `NON_RESTAURANT` (`0.927`) | `EMPTY` | `NOT_APPLICABLE` | `0` | `0` | `0` | `0` | `0` | `96.1` | `1.74s` |
| `ccvt7` | `train` | `COMPLETED` | `RESTAURANT` | `RESTAURANT` (`0.963`) | `NON_EMPTY` | `NON_EMPTY` | `12` | `2` | `0` | `0` | `10` | `9.8` | `7.37s` |
| `ccvt8` | `train` | `COMPLETED` | `RESTAURANT` | `RESTAURANT` (`0.957`) | `NON_EMPTY` | `NON_EMPTY` | `26` | `5` | **`1`** | `0` | `20` | `22.4` | `3.59s` |
| `ccvt9` | `validation` | `COMPLETED` | `RESTAURANT` | `RESTAURANT` (`0.977`) | `NON_EMPTY` | `NON_EMPTY` | `12` | `7` | `0` | `0` | `5` | `15.6` | `3.90s` |
| `ccvt10` | `train` | `COMPLETED` | `RESTAURANT` | `RESTAURANT` (`0.910`) | `EMPTY` | `EMPTY` | `0` | `0` | `0` | `0` | `0` | `119.3` | `2.97s` |
| `ref_cctv_1796713816471` | `test` | `COMPLETED` | `RESTAURANT` | `NON_RESTAURANT` (`0.934`) | `NON_EMPTY` | `NOT_APPLICABLE` | `0` | `0` | `0` | `0` | `0` | `33.5` | `4.70s` |
| `non_restaurant_*` (`4`) | `train/val/test` | `MISSING_FILE` | `NON_RESTAURANT` | `-` | `NOT_APPLICABLE` | `-` | `-` | `-` | `-` | `-` | `-` | `-` | `0.00s` |

- **Additional Non-Restaurant Reference Sample Check (`data/sample_videos/pedestrians_surveillance.mp4`):**
  - Predicted **`NON_RESTAURANT`** (`conf=0.959`, `cons=0.88`, `16` frames evaluated) cleanly in both CLI baseline (`phase_c_pedestrians_sample.json`) and end-to-end API test (`test_api_intelligence.py`).

---

## 2. Provisional Baseline Metrics & Confusion Matrices (`PROVISIONAL_UNVERIFIED_BASELINE_ONLY`)

> **Important Scientific Caveat:** Metrics below compare zero-training pretrained baseline models (`EfficientNet-B0` ImageNet-1K keyword grouping and `multi_cue_pretraining_baseline`) against **unverified provisional labels**, and 4 non-restaurant videos are still missing (`NON_RESTAURANT support = 0` inside manifest batch). Do not present these as custom-trained model accuracy.

### Step 1: Scene Classification (`11` Manifest Videos)
- **Provisional Accuracy:** `0.5455` (`6/11` `RESTAURANT` correct; `1/11` abstained as `UNCERTAIN`; `4/11` overhead CCTV clips predicted `NON_RESTAURANT`)
- **Provisional Macro F1:** `0.7059` (`RESTAURANT`: Precision `1.000`, Recall `0.5455`, F1 `0.7059`)
- **Abstention (`UNCERTAIN`) Rate:** `0.0909` (`ccvt4` at `0.596 < 0.600`)
- **Confusion Matrix (`[RESTAURANT, NON_RESTAURANT, UNCERTAIN]`):**
  - True `RESTAURANT` (`11`): `6` `RESTAURANT` | `4` `NON_RESTAURANT` | `1` `UNCERTAIN`

### Step 2: Occupancy Classification (Strict Hierarchy — `6` Clips Passing Step 1)
- **Provisional Accuracy:** `0.8333` (`5/6` clips matching provisional status)
- **Provisional Macro F1:** `0.8286` (`EMPTY` F1: `0.8000`, `NON_EMPTY` F1: `0.8571`)
- **Standalone Step 2 Baseline Across All 11 Clips (`phase_d_occupancy_baseline.json`):** `EMPTY`: `ccvt3`, `ccvt4`, `ccvt5`, `ccvt6`, `ccvt10` (`0` customers); `NON_EMPTY`: `cctv1`, `ccvt2`, `ccvt7`, `ccvt8`, `ccvt9`, `ref_cctv_1796713816471` (`max_customer_count = 4..7`, runtime `1.17s–5.50s` per clip).

### Step 3/4: Role Classification (`phase_e_role_baseline.json` & Batch Clip)
- Without a human-labeled custom role checkpoint, the conservative multi-cue baseline abstains to **`UNKNOWN`** (`5–20` tracks in busy clips) whenever cues are ambiguous, classifies stationary table occupants as **`CUSTOMER`** (`2–7` in batch; `6–14` in multi-burst standalone baseline), outputs **`WAITER = 1`** in smooth continuous tracking on `ccvt8`, and strictly outputs **`MANAGER = 0`** rather than guessing.
- Formal `mAP50`, `mAP50-95`, role `Precision/Recall/F1`, confusion matrix, and `IDF1`/`HOTA` tracking validation require manual ground-truth bounding boxes & track IDs in `dataset/annotations/`.

---

## 3. Root-Cause Findings & Key Takeaways

1. **Overhead CCTV Domain Shift in Zero-Shot Scene Classification:** Eye-level and medium-angle dining rooms (`ccvt3`, `ccvt5`, `ccvt7`–`ccvt10`) scored `0.90–0.995` `RESTAURANT`, whereas ceiling-angle CCTV clips (`cctv1`, `ccvt2`, `ccvt6`, `1796713816471.mp4`) fired non-dining ImageNet categories (`library`, `barbershop`, `limousine`). Fine-tuning `train_scene_classifier.py` once the 4 non-restaurant MP4s arrive directly addresses this gap.
2. **Visual Uniform & Object Cues Required for `WAITER` vs. `CUSTOMER`:** Bounding-box kinematics alone conservatively preserve precision by routing uncertain standing figures to `UNKNOWN`. Training `train_role_classifier.py` / `train_detector.py` on CVAT-reviewed crops from the `144` already-extracted frames (`train=66`, `val=36`, `test=42`) is the required next step for high-recall staff role recognition.

---

## 4. Saved Export & Visual Evidence Artifacts

- **Batch Exports:** [evaluation/results/batch_summary.json](evaluation/results/batch_summary.json), [evaluation/results/batch_summary.csv](evaluation/results/batch_summary.csv)
- **Standalone Step Baselines:** [phase_c_scene_baseline.json](evaluation/results/phase_c_scene_baseline.json), [phase_c_pedestrians_sample.json](evaluation/results/phase_c_pedestrians_sample.json), [phase_d_occupancy_baseline.json](evaluation/results/phase_d_occupancy_baseline.json), [phase_e_role_baseline.json](evaluation/results/phase_e_role_baseline.json)
- **Per-Video Reports (`15` JSONs):** `evaluation/results/per_video/<video_id>.json`
- **Annotated Output Videos (`11` MP4s):** `evaluation/results/annotated_videos/<video_id>_annotated.mp4`
- **Dataset Split Summary:** [dataset/annotations/phase_e_extraction_summary.json](dataset/annotations/phase_e_extraction_summary.json)
