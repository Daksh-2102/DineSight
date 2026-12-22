# DineSight AI — Phase 1.2 Annotation Progress & Distribution Report
**Date:** December 20, 2026  
**Audit Output JSON:** [dataset/role_crops/annotation_progress.json](dataset/role_crops/annotation_progress.json)  
**Labeling Sheet:** [dataset/role_crops/role_labeling_sheet.csv](dataset/role_crops/role_labeling_sheet.csv)  
**Local Annotation UI:** `/annotate` (**Crop Annotation** in DineSight Dashboard)

---

## 1. Current Annotation Progress Summary

| Metric | Value | Status |
| :--- | :---: | :--- |
| **Total Extracted Person Crops** | **`183`** | `100%` verified against source MP4s (`0` integrity errors) |
| **Manually Verified Role Crops** | **`0 / 183` (`0.0%`)** | Awaiting human review in `/annotate` or CSV |
| **Heuristically Pre-Filled Labels** | **`0`** | Strictly forbidden (`manual_role_label` starts empty) |
| **Verified `CUSTOMER` / `WAITER` / `MANAGER` / `UNKNOWN`** | `0` / `0` / `0` / `0` | Custom role training **BLOCKED** |
| **Separate Draft YOLO Boxes Audited** | **`1,288` boxes (`144` images)** | `UNVERIFIED_COCO_STARTER_DRAFTS_ONLY` |

---

## 2. Per-Video & Split Distribution (183 Person Crops)

| Video ID | Split | Crops Extracted | Unique Track IDs | Verified Crops | Contact Sheet Preview |
| :--- | :---: | :---: | :---: | :---: | :--- |
| `cctv1.mp4` | `train` | `39` | `8` | `0` | [contact_sheet_cctv1.jpg](dataset/role_crops/contact_sheet_cctv1.jpg) (`640x880`) |
| `ccvt7.mp4` | `train` | `48` | `9` | `0` | [contact_sheet_ccvt7.jpg](dataset/role_crops/contact_sheet_ccvt7.jpg) (`640x880`) |
| `ccvt8.mp4` | `train` | `48` | `12` | `0` | [contact_sheet_ccvt8.jpg](dataset/role_crops/contact_sheet_ccvt8.jpg) (`640x880`) |
| `ccvt9.mp4` | `validation` | `48` | `9` | `0` | [contact_sheet_ccvt9.jpg](dataset/role_crops/contact_sheet_ccvt9.jpg) (`640x880`) |
| **Test Split (`ccvt2`, `1796713816471`)** | `test` | **`0`** | `0` | `0` | *Awaiting held-out role-crop extraction* |
| **Total** | `train=135`, `val=48`, `test=0` | **`183`** | **`38` tracklets** | **`0`** | **All 4 contact sheets verified on disk** |

*(Note: Each visual contact sheet displays a 16-tile preview sample [`64` tiles total across 4 sheets], while all `183` individual crops are browsable cleanly with full-scene context frames inside `/annotate`.)*

---

## 3. Verified Class Distribution & Insufficient Class Gaps

| Role Class | Verified Total | Train (`135`) | Validation (`48`) | Test (`0`) | Assessment |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **`CUSTOMER`** | `0` | `0` | `0` | `0` | Needs >= `40` verified crops across `train`/`val`/`test` |
| **`WAITER`** | `0` | `0` | `0` | `0` | Needs >= `30` verified crops (`ccvt7`, `ccvt8`, `ccvt9` provide clear burgundy-white servers) |
| **`MANAGER`** | `0` | `0` | `0` | `0` | **INSUFFICIENT FOOTAGE GAP** — `0` confirmed floor managers in `cctv1`, `ccvt7`–`ccvt9`; do not fabricate |
| **`UNKNOWN`** | `0` | `0` | `0` | `0` | Reserved for occluded torso/foliage false positives (e.g., `ccvt9 f47 #10`) |

---

## 4. Separate 1,288 Draft Object Detection Annotations (`dataset/frames/`)

Audited independently from the `183` person crops using `dataset/audit_role_annotations.py`:

| Split | Images | Label `.txt` Files | Total Draft Boxes | `customer_draft_person` (cls `0`) | `chair` (cls `4`) | `food_or_tableware` (cls `6`) | `waiter`/`manager`/`table`/`tray` (`1,2,3,5`) | Out-of-Bounds Boxes |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`train`** | `66` | `66` | `673` | `341` | `317` | `15` | `0` | `0` |
| **`validation`** | `36` | `36` | `332` | `121` | `209` | `2` | `0` | `0` |
| **`test`** | `42` | `42` | `283` | `159` | `120` | `4` | `0` | `0` |
| **Total** | **`144`** | **`144`** | **`1,288`** | **`621`** | **`646`** | **`21`** | **`0`** | **`0`** |

- **Verification Status:** **`UNVERIFIED_COCO_STARTER_DRAFTS_ONLY`**. Because starter boxes were generated from COCO `yolov8n.pt`, every human is grouped temporarily under class `0` and zero `waiter`, `manager`, `dining_table`, or `tray` boxes have been manually verified in CVAT/Roboflow.

---

## 5. How to Begin Manual Annotation Now

1. Launch the full-stack server (`run.py --mode fullstack`) and sign in at `http://127.0.0.1:5173`.
2. Open **Crop Annotation** (`/annotate` in the sidebar under *Intelligence*).
3. Review each crop (toggle **Show Full Scene Frame** whenever you need surrounding table/uniform context).
4. Press keys **`1`** (`CUSTOMER`), **`2`** (`WAITER`), **`3`** (`MANAGER`), or **`4`** (`UNKNOWN`) — every click atomically saves directly to `role_labeling_sheet.csv`, preserves all previous verified rows, and updates `annotation_progress.json`.
