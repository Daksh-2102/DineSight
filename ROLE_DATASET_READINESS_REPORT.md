# DineSight AI — Role Dataset Readiness Report (`PHASE 1.2`)
**Date:** December 19, 2026  
**Manifest:** [dataset/role_crops/role_crops_manifest.json](dataset/role_crops/role_crops_manifest.json)  
**Labeling Sheet:** [dataset/role_crops/role_labeling_sheet.csv](dataset/role_crops/role_labeling_sheet.csv)

---

## 1. Extracted Person-Crop Inventory (Unlabeled, Ready for Human Review)

Crops were extracted using `YOLOv8n + ByteTrack` (`conf=0.30`, `min_crop_px=28`) strictly within **video-level splits** without heuristic pre-filling (`manual_role_label = ""`, `label_status = "UNVERIFIED"`):

| Video ID | Split Assignment | Status | Crops Extracted | Verified Crops | Visual Contact Sheet |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `cctv1.mp4` | `train` | `EXTRACTED` | `39` | `0` | `dataset/role_crops/contact_sheet_cctv1.jpg` |
| `ccvt7.mp4` | `train` | `EXTRACTED` | `48` | `0` | `dataset/role_crops/contact_sheet_ccvt7.jpg` |
| `ccvt8.mp4` | `train` | `EXTRACTED` | `48` | `0` | `dataset/role_crops/contact_sheet_ccvt8.jpg` |
| `ccvt9.mp4` | `validation` | `EXTRACTED` | `48` | `0` | `dataset/role_crops/contact_sheet_ccvt9.jpg` |
| **Total** | **`train=135` / `val=48`** | **Unverified** | **`183`** | **`0`** | **`4` Contact Sheets Generated** |

---

## 2. Dataset Quality & Gap Observations (From Direct Visual Inspection)

1. **`CUSTOMER` & `WAITER` Contrast Is Strong in `ccvt7` / `ccvt8` / `ccvt9`:**
   - Visual inspection of `contact_sheet_ccvt7.jpg` and `contact_sheet_ccvt9.jpg` confirms crisp, manually verifiable pairs: uniformed burgundy/white servers wiping tables (`ccvt7 f53 #3`) and holding order notepads (`ccvt9 f47 #2`) alongside seated diners (`ccvt7 f53 #1, #2, #4, #6`).
   - *Important Venue-Split Caveat:* `ccvt7`, `ccvt8`, and `ccvt9` share the same resort terrace environment (`venue_resort_terrace_07`). Keeping `ccvt9` in `validation` is acceptable for hyperparameter/threshold tuning, **but unseen-venue generalization must be evaluated on separate venues** (`cctv1`, `ccvt2`, `1796713816471.mp4`).
2. **Noise & False-Positive Person Crops Filtered via `UNKNOWN`:**
   - Pretrained COCO `yolov8n` occasionally fires false `person` detections on foliage/background props (e.g., `ccvt9 f47 #10` visually verified in the contact sheet). Annotators must mark these `UNKNOWN` rather than corrupting `CUSTOMER`/`WAITER` classes.
3. **CRITICAL GAP — Insufficient `MANAGER` Examples:**
   - Across `cctv1`, `ccvt7`, `ccvt8`, and `ccvt9`, **`0` verified `MANAGER` instances exist** (`ccvt1` podium/lobby staff cannot be distinguished visually from host/waitstaff without guesswork).
   - **Action Required:** Collect 2–3 dedicated restaurant clips featuring confirmed floor managers interacting with POS/staff/guests before expecting supervised `MANAGER` recall (`0%` until verified examples exist), OR train initially as `(CUSTOMER, WAITER, UNKNOWN)` and add `MANAGER` once dedicated footage is supplied.
4. **Custom Training Gate Status:**
   - **`READY_FOR_TRAINING?: NO`** (`0 / 183` verified labels). `models/train_role_classifier.py` and `evaluation/evaluate_roles.py` both block custom training & accuracy reporting until human annotators set `label_status=VERIFIED` in `role_labeling_sheet.csv`.
