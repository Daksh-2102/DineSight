# DineSight AI — Person-Crop Role Annotation Guidelines (`PHASE 1.2`)
**Target Labels:** `CUSTOMER`, `WAITER`, `MANAGER`, `UNKNOWN`  
**Workflow File:** [dataset/role_crops/role_labeling_sheet.csv](dataset/role_crops/role_labeling_sheet.csv)  
**Source Videos:** `cctv1.mp4`, `ccvt7.mp4`, `ccvt8.mp4`, `ccvt9.mp4` (`183` unlabeled crops + visual contact sheets)

---

## 1. Strict Annotation Principles

1. **Zero Heuristic Pre-Labeling:** `manual_role_label` starts strictly blank (`label_status = UNVERIFIED`). Never copy baseline heuristic predictions into ground truth.
2. **Preserve Video-Level Splits:** Every crop from a video stays strictly in that video's split (`cctv1`, `ccvt7`, `ccvt8` &rarr; `train`; `ccvt9` &rarr; `validation`). Unseen held-out venue testing uses separate clips (`ccvt2`, `1796713816471.mp4`).
3. **Require Multi-Cue Context Before Committing:** Open the source clip around `timestamp_sec` or inspect adjacent crops sharing the same `track_id` whenever a single crop is ambiguous.
4. **Abstain to `UNKNOWN` Rather Than Guessing:** Never inflate `WAITER` or `MANAGER` training data with uncertain crops.

---

## 2. Class Definitions & Inclusion / Exclusion Rules

### `CUSTOMER`
- **Label `CUSTOMER` when:**
  - Person is seated at a dining table/booth eating, drinking, talking, or looking at a menu/phone (e.g., foreground guests in `ccvt7` `#1/#2/#4/#6`, `ccvt8`, `ccvt9`).
  - Person is waiting/checking in at the lobby podium or walking with personal handbag/casual coats (e.g., arriving patrons in `cctv1`).
- **Anti-Shortcut Guard:** Do **not** label someone wearing restaurant staff uniform/apron as `CUSTOMER` even if momentarily sitting at a counter stool.

### `WAITER`
- **Label `WAITER` when (`>= 2` visual or contextual cues agree):**
  - Recognizable staff uniform/apron/badge/matching collared shirt (such as the burgundy/white polo + white trousers observed in `ccvt7`, `ccvt8`, `ccvt9`), **AND/OR**
  - Active service behavior confirmed in neighboring frames (`track_id` carrying food trays/plates, cleaning/spraying tables as in `ccvt7 f53 #3`, taking orders with notepad/tablet as in `ccvt9 f47 #2`, or operating the staff service station).
- **STRICT ANTI-SHORTCUT RULE:** **Never** mark a standing person next to a table as `WAITER` unless uniform or service action confirms it.

### `MANAGER`
- **Label `MANAGER` only when confirmed:**
  - Distinct supervisory attire/name badge differentiating them from both aproned servers and casual guests, **AND**
  - Sustained supervisory floor behavior (overseeing podium/POS, coaching servers, greeting tables without carrying trays).
- **STRICT ANTI-SHORTCUT RULE:** **Never** mark a guest in a formal suit/blazer (or an unverified host/podium clerk in `cctv1`) as `MANAGER`. Currently, **insufficient confirmed `MANAGER` examples exist** across the 4 clips—leave `MANAGER` unlabeled until verified manager footage is added.

### `UNKNOWN` (Ambiguous / Background / Non-Person False Positives)
- **Label `UNKNOWN` when:**
  - Background detection captures foliage, chair backs, shadows, or false COCO person detections (e.g., `ccvt9 f47 #10` foliage crop spotted in visual inspection).
  - More than `60%` of the torso/upper body is occluded behind furniture, pillars, or overlapping patrons.
  - Resolution is too pixelated/blurred to distinguish civilian vs. staff clothing (`< 32px` width).

---

## 3. Step-by-Step Verification Workflow

1. Inspect contact sheets (`dataset/role_crops/contact_sheet_*.jpg`) and individual crop images under `dataset/role_crops/{train,validation}/unlabeled/`.
2. Open [dataset/role_crops/role_labeling_sheet.csv](dataset/role_crops/role_labeling_sheet.csv).
3. For each human-verified crop, fill:
   - `manual_role_label` = `CUSTOMER`, `WAITER`, `MANAGER`, or `UNKNOWN`
   - `label_status` = `VERIFIED`
   - `annotator_notes` = optional clue note (e.g., `"burgundy polo + notepad"`, `"seated at T2"`)
4. Organize verified folders cleanly without cross-split leakage:
   ```powershell
   .venv\Scripts\python.exe dataset/prepare_role_crops.py --organize
   ```
5. Train `MobileNetV3-Large` / `EfficientNet-B0` crop classifier cleanly once `train` and `validation` verified sets pass checks (`models/train_role_classifier.py --backbone mobilenet_v3_large`).
