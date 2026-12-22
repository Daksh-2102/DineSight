# DineSight AI — Phase 2 Evaluation Report

Generated from verified execution of [evaluate_phase2_events.py](file:///c:/Users/HP/Documents/Super30/DineSight/evaluation/evaluate_phase2_events.py) (`evaluation/results/phase2_events_eval.json`) and [test_phase2_event_engine.py](file:///c:/Users/HP/Documents/Super30/DineSight/tests/test_phase2_event_engine.py).

---

## 1. Automated Verification Coverage (`tests/test_phase2_event_engine.py`)

All **4 test methods (covering 11 Phase 2 scenarios)** passed (`2.591s`):

| Scenario Verified | Test Case | Result |
| :--- | :--- | :--- |
| Entrance Event Detection (`CUSTOMER_ENTERED`) | `test_01_entrance_and_duplicate_suppression` | **PASS** |
| Duplicate Event Suppression (Entry & Staff Approach Cooldowns) | `test_01` & `test_02` | **PASS** |
| Customer Seating (`CUSTOMER_SEATED`) & Triggering Evidence | `test_02_seating_staff_approach_and_uncertain_role_guard` | **PASS** |
| Staff Approach (`STAFF_APPROACHED_TABLE`) & `UNKNOWN` Role Guard | `test_02_seating_staff_approach_and_uncertain_role_guard` | **PASS** |
| Missing Tracks, `UNKNOWN` Occlusion Immunity & `CUSTOMER_LEFT` | `test_03_occlusion_flicker_immunity_departure_and_timestamps` | **PASS** |
| Wall-Clock / Offset Timestamp & Duration Correctness | `test_03_occlusion_flicker_immunity_departure_and_timestamps` | **PASS** |
| Clip Creation, Window Deduplication & SHA-256 Checksum | `test_04_clip_deduplication_sqlite_migration_rbac_and_vlm_isolation` | **PASS** |
| Legacy SQLite `temporal_events` Column Migration | `test_04_clip_deduplication_sqlite_migration_rbac_and_vlm_isolation` | **PASS** |
| SQLite Persistence & Authenticated Clip Stream Retrieval | `test_04_clip_deduplication_sqlite_migration_rbac_and_vlm_isolation` | **PASS** |
| Owner / Manager / Administrator RBAC API Enforcement | `test_04_clip_deduplication_sqlite_migration_rbac_and_vlm_isolation` | **PASS** |
| Asynchronous VLM Failure Isolation (`error_isolated`) | `test_04_clip_deduplication_sqlite_migration_rbac_and_vlm_isolation` | **PASS** |

---

## 2. Real CCTV Ground-Truth Evaluation (`evaluation/results/phase2_events_eval.json`)

Evaluated offline using YOLOv8n (`conf=0.20`) + ByteTrack + `ROIManager` + `TableStateEngine` + `TemporalEventEngine` (`temporal_rules_v1.1`) on **240 real CCTV frames** across two visually verified ground-truth clips from [phase2_events_gt.json](file:///c:/Users/HP/Documents/Super30/DineSight/evaluation/ground_truth/phase2_events_gt.json):

### Overall Real CCTV Metrics
- **Clips Evaluated**: `2` (`1796713816471.mp4 [0–30s @ 6 FPS]` and `ccvt3.mp4 [empty dining hall @ 25 FPS]`)
- **Total Frames Processed**: `240` in `20.834 s` (**`11.52 FPS`** overall; **`73.8 ms`** average per-frame total pipeline latency)
- **True Positives (`TP`)**: `3` (`CUSTOMER_SEATED` at `T2`, `T4`, `T5` around `1.67 s`)
- **False Positives (`FP`)**: `2`
- **Missed Events (`FN`)**: `0`
- **Precision**: **`0.60`** (`60.0%`)
- **Recall**: **`1.00`** (`100.0%`)
- **F1-Score**: **`0.75`** (`75.0%`)

### Per-Clip Breakdown & Error Analysis

| Benchmark Clip | Frames | Processing FPS | Mean Frame Latency | TP | FP | FN | Precision | Recall | F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `ref_1796713816471_0_30s` (`1796713816471.mp4`) | 180 | 10.31 FPS | 99.82 ms | 3 | 2 | 0 | 0.60 | 1.00 | 0.75 |
| `ccvt3_empty_dining_hall` (`ccvt3.mp4`) | 60 | 21.26 FPS | 47.77 ms | 0 | 0 | 0 | 1.00 | 1.00 | 1.00 |

**Observed Real-Video False Positives (`FP=2`)**:
1. `CUSTOMER_LEFT` on `T2` at `8.17 s`: Two customers remain seated at `T2` in verified frames `0s` and `10s`, but back-to-camera occlusion caused YOLOv8n/ByteTrack to temporarily miss `T2`'s occupant for longer than `TableStateEngine`'s `3.0s` release grace window.
2. `CUSTOMER_SEATED` on `T3` at `26.0 s` (`track U-71`): Transient foreground track near the bottom-left `T3` corner triggered short dwell seating while `T3` remained unoccupied.

---

## 3. Controlled Multi-Class Sequence Check (`synthetic_multi_class_check`)

*(Separated cleanly from real CCTV results)* — Evaluated all 4 primary classes (`CUSTOMER_ENTERED`, `CUSTOMER_SEATED`, `STAFF_APPROACHED_TABLE`, `CUSTOMER_LEFT`) including a transient `UNKNOWN` occlusion dip across `6` frames:

- **TP / FP / FN**: `4 / 0 / 0`
- **Precision / Recall / F1**: `1.00 / 1.00 / 1.00`
- **Pure Rule Engine Overhead**: **`0.0447 ms / frame`**

---

## 4. Known Phase 2 Limitations

1. **Ground-Truth Sample Scope**: Verified real CCTV segments cover table seating, occlusion-induced departure errors, and empty-room false-positive checks (`T1`–`T6` + `ccvt3`). `CUSTOMER_ENTERED` and `STAFF_APPROACHED_TABLE` lack frame-by-frame manually verified ground-truth intervals on calibrated multi-zone CCTV (the `1796713816471.mp4` main entrance is out of frame, and role classification remains provisional pre-training baseline).
2. **Dark/Back-Turned Diner Occlusion**: At `6.0 FPS` (`1796713816471.mp4`), multi-second YOLOv8n misses on heavily occluded diners exceed `release_time_sec=3.0s` and produce premature `CUSTOMER_LEFT` events unless table-specific occlusion grace is extended or person detection sensitivity/model capacity improves.
3. **Exploratory VLM**: `VLMDescriptionAdapter` executes async when enabled, but requires a configured local VLM runtime (e.g. quantized Qwen2-VL/LLaVA) before returning non-stub model descriptions (`disabled` by default).
