# DineSight AI — Phase 2.1 Evaluation Report
## Real CCTV Benchmark, Per-Class Metrics, Performance & Honest Scope

**Evaluation Artifact:** `evaluation/results/phase2_1_events_eval.json`  
**Ground Truth:** `evaluation/ground_truth/phase2_events_gt.json`  
**Evaluator:** `evaluation/evaluate_phase2_events.py` (`greedy one-to-one temporal bipartite match`, tolerance `±18.0s`)

---

## 1. Old (Phase 2 v1.1) vs. New (Phase 2.1 `temporal_rules_v1.2`) Real CCTV Benchmark

| Metric | Old Phase 2 (`v1.1`, `0–30s` only) | New Phase 2.1 (`v1.2`, `0–30s` clip) | New Phase 2.1 (`v1.2`, 3-clip suite) |
| :--- | :---: | :---: | :---: |
| **True Positives (TP)** | 3 | **3** | **7** |
| **False Positives (FP)** | 2 | **0** | **2** (`T3` momentary aisle flicker) |
| **False Negatives (FN)** | 0 | **0** | **0** |
| **Precision** | 0.6000 | **1.0000** | **0.7778** |
| **Recall** | 1.0000 | **1.0000** | **1.0000** |
| **F1-Score** | 0.7500 | **1.0000** | **0.8750** |
| **False Alarms / Min** | 4.00 | **0.00** | **0.78** |
| **Pipeline Processing FPS** | 11.52 FPS | **17.84 FPS** | **18.67 FPS** |
| **Mean Frame Latency** | — | 56.29 ms | **50.51 ms** |
| **Process RAM (RSS)** | — | — | 217.1 MB -> 392.7 MB |

---

## 2. Per-Clip Real CCTV Results (600 Frames, 2.58 Minutes Verified Video)

| Clip ID | Duration | TP | FP | FN | Precision | Recall | F1 | Processing FPS | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `ref_1796713816471_0_30s` | 0.50m | 3 | 0 | 0 | **1.0000** | **1.0000** | **1.0000** | 17.84 | Seated `T2`, `T4`, `T5` @ `2.17s` (`0.17s` error); zero neighbor bleed onto `T1`/`T3`/`T6`. |
| `ref_1796713816471_550_670s` | 2.00m | 4 | 2 | 0 | **0.6667** | **1.0000** | **0.8000** | 18.61 | Matched `T4`, `T5`, `T2` seating + real `CUSTOMER_LEFT(T2)` @ `598.0s` (`4.0s` lag). 2 FPs on `T3` (`U-1` pause @ `555.33s` & exit @ `565.66s`). |
| `ccvt3_empty_dining_hall` | 0.08m | 0 | 0 | 0 | N/A | N/A | N/A | 24.86 | **Negative Zero-Event Pass:** `negative_zero_event_pass = true` (0 FPs). |

---

## 3. Per-Event-Class Breakdown (Real CCTV)

| Event Class | GT | Pred | TP | FP | FN | Precision | Recall | F1 | Notes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| `CUSTOMER_SEATED` | 6 | 7 | 6 | 1 | 0 | **0.8571** | **1.0000** | **0.9231** | `T2/T4/T5` detected reliably across both windows. |
| `CUSTOMER_LEFT` | 1 | 2 | 1 | 1 | 0 | **0.5000** | **1.0000** | **0.6667** | Real `T2` departure verified at `598.0s`; 1 cascade FP from `T3` false seat. |
| `CUSTOMER_ENTERED` | 0 | 0 | 0 | 0 | 0 | N/A | N/A | N/A | No verified entrance tripwire GT in benchmark clips (camera framing omits entrance). |
| `STAFF_APPROACHED_TABLE` | 0 | 0 | 0 | 0 | 0 | N/A | N/A | N/A | Zero false staff alarms when no role classifier is supplied; waitered evaluation verified separately on `ccvt7/8/9`. |

---

## 4. Controlled Synthetic Multi-Class Fixture (Separated from Real CCTV)
- **All 4 Primary Classes (`CUSTOMER_ENTERED`, `CUSTOMER_SEATED`, `STAFF_APPROACHED_TABLE`, `CUSTOMER_LEFT`):** `TP=4, FP=0, FN=0 | Precision=1.0, Recall=1.0, F1=1.0`
- **Temporal Rule Engine Mean Step Latency:** `0.0567 ms` per frame.

---

## 5. Point 1 (Pose + Local VLM) & Point 2 (`ccvt7/8/9` + WSQI/RSQI) Observed Results

### 5.1 Pose Body Language Check (`ccvt9.mp4`, 8 paired keyframes @ `yolov8n-pose.pt`)
- `sampled_frames`: `8`, `elapsed_sec`: `3.309s`
- `posture_distribution`: `STANDING=18`, `SEATED=16`, `BENT_OR_LOW=2`
- `top_body_language_cues`: `upright_posture (30)`, `extended_arm_reach (12)`, `leaning_forward_engaged (4)`, `neutral_relaxed_posture (2)`, `low_or_crouched_body_axis (2)`
- `altercation_candidates_count`: `0`, `unusual_activity_flagged`: `false` (no false fight alarms on normal dining).

### 5.2 Waiter Service Quality & RSQI Across Indexed Multi-Camera Sessions
- Combined operational database across indexed clips (`CCTV_1796713816471`, `SUP_ccvt7`, `SUP_ccvt8`, `SUP_ccvt9`, `SAMPLE_RESTAURANT_CCTV`, `SUP_ref_cctv_1796713816471`):
  - **Total Observed Seatings:** `46` (cleanly above `N_min_seatings = 10` at shift level)
  - **Active Staff Tracks:** `34`
  - **Computed Restaurant Service Quality Index (`RSQI`):** `59.0` (`status: computed_experimental`)
  - **Per-Track `WSQI`:** Individual 20-second sample clips attribute `0–4` seatings per ephemeral track (`< N_min = 10`), so per-track WSQI honestly reports `"attributed seatings (< N_min)"` until longer shift-length footage is processed for a single waiter track.

---

## 6. Known Limitations & Remaining Data Gaps
1. **No Real Fighting / Physical Altercation MP4 in Workspace:** Current workspace contains only normal dining and empty-room clips; physical altercation kinematics (`POSSIBLE_PHYSICAL_ALTERCATION`) are validated on synthetic multi-person pose sequences (`tests/test_phase2_2_behavior_vlm.py`) and await user-supplied clips dropped into `dataset/videos/incidents/`.
2. **Local SmolVLM-256M Weights Downloading:** Large `model.safetensors` download (`489.2 MB`) from HuggingFace is subject to link throughput; adapter safely isolates missing local checkpoints without crashing deterministic event output.
3. **Entrance & Per-Waiter Shift Horizon:** 20s sample clips do not span enough single-track seatings (`< 10`) for individual `WSQI` scores without multi-minute continuous footage.
