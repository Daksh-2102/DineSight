# DineSight AI — Phase 1.2 Role Classification Evaluation Report
**Date:** December 19, 2026  
**Evaluation Script:** [evaluation/evaluate_roles.py](evaluation/evaluate_roles.py)  
**Saved Output JSON:** [evaluation/results/role_evaluation_summary.json](evaluation/results/role_evaluation_summary.json)

---

## 1. Supervised Accuracy Evaluation Status (Strict Ground-Truth Gate)

| Metric Scope | Status | Verified Crops | Customer / Waiter / Manager P, R, F1 | Confusion Matrix |
| :--- | :---: | :---: | :---: | :---: |
| **Custom Learned Role Model (`MobileNetV3` / `EfficientNet-B0`)** | **`NOT_YET_TRAINED`** | `0 / 183` | *Withheld — requires human verification in `role_labeling_sheet.csv`* | *Awaiting verified labels* |
| **Verified Crop Evaluation (`evaluate_verified_crop_csv`)** | **`BLOCKED_NO_VERIFIED_LABELS`** | `0 / 183` | *Pipeline verified on synthetic tests (`test_09`), blocked on unverified crops* | *4x4 matrix implemented (`metrics.py`)* |

> **Honest Assessment:** No Precision, Recall, F1, or Confusion Matrix percentages are claimed on unverified crops. All code infrastructure (`models/train_role_classifier.py`, `evaluation/evaluate_roles.py`, `evaluation/metrics.py`) blocks metric reporting unless `label_status == VERIFIED` rows exist.

---

## 2. Learned Crop Backbone Inference Latency Benchmark (CPU)

Measured across `24` forward passes (`128x256` RGB crop tensor, warmup excluded, PyTorch `2.15.0+cpu`):

| Backbone Architecture | Parameters (M) | Mean Latency (ms / crop) | P95 Latency (ms / crop) | Throughput (crops / sec) | Recommendation |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`mobilenet_v3_small`** | `1.52M` | `19.73 ms` | `21.07 ms` | **`50.7 crops/s`** | Best for ultra-low-latency CPU multi-person scenes |
| **`mobilenet_v3_large`** | `4.21M` | `39.29 ms` | `44.16 ms` | **`25.5 crops/s`** | **Recommended default** (`~23%` faster than EfficientNet-B0 with strong capacity) |
| **`efficientnet_b0`** | `4.01M` | `50.98 ms` | `54.16 ms` | `19.6 crops/s` | Viable baseline alternative |

---

## 3. Heuristic Baseline Track Consistency & Latency (`multi_cue_pretraining_baseline` Only)

Measured with `RoleClassifier.evaluate_video()` across 3 continuous bursts (`24` frames per video, `YOLO + ByteTrack + Quality-Weighted TrackRoleAggregator`). These reflect **heuristic consistency and runtime telemetry**, **not** validated role accuracy:

| Video ID | Split | Unique Tracks | `CUSTOMER` / `WAITER` / `MANAGER` / `UNKNOWN` | `UNKNOWN` Rate | Mean Track Consistency | Track Switches | Mean Role Conf (vs. Det Conf) | Processing Time / FPS |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `cctv1.mp4` | `train` | `20` | `8` / `0` / `0` / `12` | `60.0%` | `0.9056` | `12` | `0.6618` vs `0.4697` | `7.40s` (`3.24 FPS`) |
| `ccvt7.mp4` | `train` | `28` | `9` / `1` / `0` / `18` | `64.3%` | `0.9479` | `5` | `0.6493` vs `0.5244` | `5.81s` (`4.13 FPS`) |
| `ccvt8.mp4` | `train` | `49` | `14` / `0` / `0` / `35` | `71.4%` | `0.9602` | `8` | `0.6821` vs `0.5119` | `5.80s` (`4.14 FPS`) |
| `ccvt9.mp4` | `validation` | `29` | `17` / `0` / `0` / `12` | `41.4%` | `0.9473` | `11` | `0.6971` vs `0.5569` | `4.84s` (`4.96 FPS`) |

*(Note: When evaluated on a continuous 60-frame midpoint sequence in `evaluation/batch_evaluate.py`, `ccvt8` resolves `C=5, W=2, M=0, U=14` and `ccvt7` resolves `C=5, W=0, M=0, U=5` because continuous consecutive tracking avoids inter-burst displacement gaps.)*

---

## 4. Key Takeaways from Evaluation

1. **Detection Confidence & Role Confidence Now Cleanly Separated:** Notice mean YOLO `det_confidence` (`0.47–0.56`) vs. aggregated `role_confidence` (`0.65–0.70`) are tracked independently throughout `FrameRoleObservation`, `TrackRoleSummary`, JSON exports, and the React dashboard.
2. **Track Stability Improved (`0.91–0.96` consistency):** Quality-weighted averaging and switching hysteresis suppress frame-level noise spikes without hiding true ambiguities (`41%–71%` conservative `UNKNOWN` rate in heuristic mode).
3. **Why Learned `MobileNetV3` Training Remains Essential:** As `evaluate_roles.py` shows (`W=0..1`, `M=0`), geometric heuristics miss stationary waiters (`ccvt7`/`ccvt9`) and cannot detect `MANAGER`. Reviewing `role_labeling_sheet.csv` and training `--backbone mobilenet_v3_large` is the direct next step once labeled crops are ready.
