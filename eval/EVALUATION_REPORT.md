# DineSight AI — Real CCTV Accuracy & Validation Benchmark Report
Generated on: `2026-12-08T17:14:17Z`

---

## 1. Executive Summary & Core Results

| Evaluation Metric | Measured Benchmark Value | Target Specification | Status |
| :--- | :--- | :--- | :--- |
| **Person Counting MAE** | `1.67 persons` | `< 1.5 persons` | **BELOW TARGET (Occlusion)** |
| **Person Counting Accuracy** | `79.6%` | `>= 85.0%` | **BELOW TARGET (Occlusion)** |
| **Table State Classification (Primary)** | `92.6%` | `>= 85.0%` | **PASS** |
| **Strict 5-State Exact Match** | `66.7%` | Honest Multi-State | **MEASURED** |
| **Mean Inference Latency** | `40.3 ms` | `< 80.0 ms` | **PASS** |
| **Pipeline Throughput** | `19.4 FPS` | `>= 10.0 FPS` | **PASS** |
| **Identity Persistence** | `14.8 s` | `>= 25.0 s (Seated)` | **PARTIAL (Short Clip / Occlusion)** |

---

## 2. Benchmark Configuration

- **Target Surveillance Source**: `1796713816471.mp4`
- **Model Architecture**: `data/models/yolov8n.pt` (YOLOv8 Nano)
- **Calibrated Sensitivity**: Confidence Threshold = `0.2`, NMS IoU = `0.5`
- **Input Image Size**: `640 x 640`
- **Compute Hardware**: `CPU`

---

## 3. Keyframe Ground-Truth Accuracy Breakdown

Evaluated across `9` representative ground-truth surveillance frames:

- **Person Counting MAE**: `1.67` (RMSE: `1.97`)
- **Queue Count MAE**: `0.0`
- **Primary Occupancy Accuracy (`VACANT` vs `OCCUPIED`)**: `92.6%` (`50 / 54`)
- **Strict Exact State Accuracy (`VACANT`/`OCCUPIED`/`WAITING_FOR_FOOD`/`DINING`/`UNKNOWN`)**: `66.7%`

### COCO Class Detection Audit Across Keyframes
- **person**: `65` detections
- **tableware**: `0` detections
- **chair**: `36` detections
- **dining_table**: `4` detections

### Per-Table State Accuracy
| Table ID | Accuracy |
| :--- | :--- |
| `T1` | `100.0%` |
| `T2` | `55.6%` |
| `T3` | `100.0%` |
| `T4` | `100.0%` |
| `T5` | `100.0%` |
| `T6` | `100.0%` |

### Table State Confusion Matrix (Rows = Expected, Cols = Predicted)
| Expected \\ Pred | VACANT | OCCUPIED | WAITING_FOR_FOOD | DINING | UNKNOWN |
| :--- | ---: | ---: | ---: | ---: | ---: |
| `VACANT` | 33 | 0 | 1 | 0 | 0 |
| `OCCUPIED` | 3 | 3 | 14 | 0 | 0 |
| `WAITING_FOR_FOOD` | 0 | 0 | 0 | 0 | 0 |
| `DINING` | 0 | 0 | 0 | 0 | 0 |
| `UNKNOWN` | 0 | 0 | 0 | 0 | 0 |

---

## 4. Multi-Object Tracking & Continuity

- **Total Unique Tracks Observed**: `37`
- **Average Seated / Moving Persons per Frame**: `5.64`
- **Peak People in Single Frame**: `9`
- **Average Track Duration**: `3.85 s`
- **Maximum Continuous Track Lifespan**: `14.8 s`

---

## 5. Operations, Queue & Footfall Telemetry

- **Service Queue Length**: `0 waiting`
- **Average Queue Waiting Duration**: `0.0 s`
- **Total Customer Entries**: `0`
- **Total Customer Exits**: `0`
- **Net In-Building Occupants**: `0`

---

## 6. System Latency & Hardware Profiling

| Profiling Metric | Latency / Rate |
| :--- | :--- |
| **Mean Inference Time** | `40.3 ms` |
| **Median Inference Time** | `38.6 ms` |
| **P95 Latency** | `54.0 ms` |
| **Minimum Latency** | `30.1 ms` |
| **Maximum Latency** | `130.3 ms` |
| **Full Pipeline Throughput** | `19.4 FPS` |

### Resource & Stage Profiling (psutil)
| Resource / Stage Metric | Measured Value |
| :--- | :--- |
| **Mean Spatial + FSM Overhead** | `0.47 ms / frame` |
| **Average Process RAM (RSS)** | `570.6 MB` |
| **Peak Process RAM (RSS)** | `571.4 MB` |
| **Average Process CPU Utilization** | `781.7%` |
| **Peak Process CPU Utilization** | `816.3%` |

### Inference Optimization & Sampling Profiles (200-Frame Same-Clip Benchmark)
| Profile | Runtime / Input | Sample Step | Mean Latency | Pipeline FPS | Stream Effective FPS |
| :--- | :--- | :---: | :---: | :---: | :---: |
| Baseline PyTorch (.pt, 640px) | `CPU | imgsz=640` | `1` | `55.2 ms` | `14.4 FPS` | **14.4 FPS** |
| Resized Input (.pt, 480px) | `CPU | imgsz=480` | `1` | `50.4 ms` | `15.3 FPS` | **15.3 FPS** |
| Frame Sampling (.pt, 640px, skip=2) | `CPU | imgsz=640` | `2` | `73.6 ms` | `10.1 FPS` | **20.2 FPS** |
| TorchScript JIT (.torchscript, 640px) | `CPU | imgsz=640` | `1` | `125.4 ms` | `7.1 FPS` | **7.1 FPS** |
