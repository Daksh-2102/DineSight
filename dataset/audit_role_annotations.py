"""
DineSight AI - Phase 1.2 Role Crop & Draft Annotation Integrity Auditor
======================================================================
Performs comprehensive verification of:
1. All rows in `dataset/role_crops/role_labeling_sheet.csv`:
   - Exact mapping from crop_id -> video_id, burst, frame_index, timestamp_sec, track_id
   - Existence & exact pixel dimensions (width x height) on disk
   - Bounds check against source MP4 frame count & FPS
   - Video-level & venue-level train/validation/test split alignment
2. Class distribution & human annotation progress (`CUSTOMER`, `WAITER`, `MANAGER`, `UNKNOWN`).
3. Audit of all 4 contact sheets (`contact_sheet_*.jpg`).
4. Audit of the separate draft YOLO object detection labels under `dataset/frames/`.

Never modifies or generates synthetic labels.
"""

import argparse
from collections import Counter, defaultdict
import csv
import json
import os
import re
import sys
from typing import Any, Dict, List
import cv2

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

VALID_ROLES = ("CUSTOMER", "WAITER", "MANAGER", "UNKNOWN")


def audit_role_crops_and_drafts(
    manifest_path: str = "dataset/manifests/videos.json",
    csv_path: str = "dataset/role_crops/role_labeling_sheet.csv",
    crops_root: str = "dataset/role_crops",
    frames_root: str = "dataset/frames",
    out_json: str = "dataset/role_crops/annotation_progress.json",
) -> Dict[str, Any]:
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")
    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Role labeling CSV not found: {csv_path}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest_data = json.load(f)
    manifest_videos = {v["video_id"]: v for v in manifest_data.get("videos", [])}

    # Probe actual source MP4 frame count and FPS cleanly
    source_video_meta: Dict[str, Dict[str, Any]] = {}
    for vid, entry in manifest_videos.items():
        vp = entry.get("file_path", "")
        if not os.path.exists(vp):
            continue
        cap = cv2.VideoCapture(vp)
        if cap.isOpened():
            source_video_meta[vid] = {
                "fps": float(cap.get(cv2.CAP_PROP_FPS) or 0.0),
                "frame_count": int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0),
                "width": int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0),
                "height": int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0),
            }
            cap.release()

    with open(csv_path, "r", encoding="utf-8") as cf:
        rows = list(csv.DictReader(cf))

    integrity_issues: List[str] = []
    verified_rows = 0
    unverified_rows = 0
    by_video = Counter()
    by_split = Counter()
    by_class: Dict[str, int] = {r: 0 for r in VALID_ROLES}
    by_class_split: Dict[str, Dict[str, int]] = {
        sp: {r: 0 for r in VALID_ROLES} for sp in ("train", "validation", "test")
    }
    unique_tracks: Dict[str, set] = defaultdict(set)
    duplicate_crop_ids = Counter()

    for idx, row in enumerate(rows, start=1):
        cid = row.get("crop_id", "").strip()
        vid = row.get("video_id", "").strip()
        split = row.get("split", "").strip()
        fidx = int(row.get("frame_index", -1))
        ts = float(row.get("timestamp_sec", -1.0))
        tid = int(row.get("track_id", -1))
        cw = int(row.get("crop_width", 0))
        ch = int(row.get("crop_height", 0))
        cpath = row.get("crop_path", "").strip()
        lbl = row.get("manual_role_label", "").strip().upper()
        status = row.get("label_status", "").strip().upper()

        duplicate_crop_ids[cid] += 1
        by_video[vid] += 1
        by_split[split] += 1
        unique_tracks[vid].add(tid)

        # 1. Verify crop_id encoding matches fields
        m = re.match(r"^(.+)_b(\d+)_f(\d+)_t(\d+)$", cid)
        if not m or m.group(1) != vid or int(m.group(3)) != fidx or int(m.group(4)) != tid:
            integrity_issues.append(f"Row {idx} ({cid}): crop_id does not match video_id/frame_index/track_id.")

        # 2. Verify manifest mapping & split consistency
        if vid not in manifest_videos:
            integrity_issues.append(f"Row {idx} ({cid}): video_id '{vid}' missing from manifest.")
        elif split != manifest_videos[vid].get("recommended_split"):
            integrity_issues.append(
                f"Row {idx} ({cid}): split '{split}' mismatches manifest split '{manifest_videos[vid].get('recommended_split')}'."
            )

        # 3. Verify frame bounds & timestamp accuracy against source MP4
        vmeta = source_video_meta.get(vid)
        if not vmeta:
            integrity_issues.append(f"Row {idx} ({cid}): source video '{vid}' unreadable.")
        else:
            if fidx < 0 or fidx >= vmeta["frame_count"]:
                integrity_issues.append(
                    f"Row {idx} ({cid}): frame_index {fidx} out of range [0, {vmeta['frame_count'] - 1}]."
                )
            elif vmeta["fps"] > 0:
                expected_ts = round(fidx / vmeta["fps"], 2)
                if abs(ts - expected_ts) > 0.02:
                    integrity_issues.append(
                        f"Row {idx} ({cid}): timestamp {ts} != expected {expected_ts} (@ {vmeta['fps']:.2f} FPS)."
                    )

        # 4. Verify image file exists & pixel dimensions match CSV metadata
        if not os.path.exists(cpath):
            integrity_issues.append(f"Row {idx} ({cid}): crop image missing at '{cpath}'.")
        else:
            img = cv2.imread(cpath)
            if img is None:
                integrity_issues.append(f"Row {idx} ({cid}): crop image failed to decode at '{cpath}'.")
            elif img.shape[1] != cw or img.shape[0] != ch:
                integrity_issues.append(
                    f"Row {idx} ({cid}): actual dims {img.shape[1]}x{img.shape[0]} != CSV {cw}x{ch}."
                )

        # 5. Track verification & class distribution honestly
        if status == "VERIFIED" and lbl in VALID_ROLES:
            verified_rows += 1
            by_class[lbl] += 1
            if split in by_class_split:
                by_class_split[split][lbl] += 1
        else:
            unverified_rows += 1
            if status == "VERIFIED" and lbl not in VALID_ROLES:
                integrity_issues.append(f"Row {idx} ({cid}): VERIFIED status with invalid label '{lbl}'.")

    dup_list = [k for k, v in duplicate_crop_ids.items() if v > 1]
    if dup_list:
        integrity_issues.append(f"Duplicate crop_ids detected: {dup_list}")

    # Audit contact sheets
    contact_sheets = {}
    for vid in sorted(by_video.keys()):
        sheet_p = os.path.join(crops_root, f"contact_sheet_{vid}.jpg").replace("\\", "/")
        exists = os.path.exists(sheet_p)
        dims = None
        if exists:
            sh = cv2.imread(sheet_p)
            if sh is not None:
                dims = [int(sh.shape[1]), int(sh.shape[0])]
        contact_sheets[vid] = {
            "path": sheet_p,
            "exists": exists,
            "dimensions": dims,
            "total_crops_for_video": by_video[vid],
        }

    # Venue & split isolation audit across both role_crops and full manifest
    venue_splits: Dict[str, Dict[str, List[str]]] = defaultdict(lambda: defaultdict(list))
    for vid, entry in manifest_videos.items():
        vg = entry.get("venue_group") or "unknown"
        sp = entry.get("recommended_split") or "unassigned"
        venue_splits[vg][sp].append(vid)

    venue_overlap_warnings = []
    for vg, sp_map in venue_splits.items():
        if len(sp_map) > 1:
            venue_overlap_warnings.append({
                "venue_group": vg,
                "splits": {k: sorted(v) for k, v in sp_map.items()},
                "severity": "HIGH_TRAIN_TEST_LEAKAGE" if ("train" in sp_map and "test" in sp_map) else "SAME_VENUE_VAL_CAVEAT",
            })

    # Audit the separate 1,288 draft YOLO object detection annotations
    draft_yolo_audit: Dict[str, Any] = {"splits": {}, "total_images": 0, "total_label_files": 0, "total_boxes": 0, "bad_coord_boxes": 0, "class_counts": {}}
    class_id_names = {0: "customer_draft_person", 1: "waiter", 2: "manager", 3: "dining_table", 4: "chair", 5: "tray", 6: "food_or_tableware"}
    global_cls_counts = Counter()

    for sp in ("train", "validation", "test"):
        img_dir = os.path.join(frames_root, sp, "images")
        lbl_dir = os.path.join(frames_root, sp, "labels")
        imgs = sorted(f for f in os.listdir(img_dir) if f.lower().endswith(".jpg")) if os.path.isdir(img_dir) else []
        lbls = sorted(f for f in os.listdir(lbl_dir) if f.lower().endswith(".txt")) if os.path.isdir(lbl_dir) else []
        sp_cls = Counter()
        sp_boxes = 0
        sp_bad = 0
        for lf in lbls:
            with open(os.path.join(lbl_dir, lf), "r", encoding="utf-8") as f:
                for line in f:
                    parts = line.strip().split()
                    if not parts:
                        continue
                    cid_num = int(float(parts[0]))
                    coords = [float(x) for x in parts[1:5]] if len(parts) >= 5 else []
                    if len(parts) != 5 or any(c < 0.0 or c > 1.0 for c in coords):
                        sp_bad += 1
                    sp_cls[cid_num] += 1
                    global_cls_counts[cid_num] += 1
                    sp_boxes += 1
        draft_yolo_audit["splits"][sp] = {
            "images": len(imgs),
            "label_files": len(lbls),
            "boxes": sp_boxes,
            "bad_coord_boxes": sp_bad,
            "classes": {class_id_names.get(k, str(k)): v for k, v in sorted(sp_cls.items())},
        }
        draft_yolo_audit["total_images"] += len(imgs)
        draft_yolo_audit["total_label_files"] += len(lbls)
        draft_yolo_audit["total_boxes"] += sp_boxes
        draft_yolo_audit["bad_coord_boxes"] += sp_bad
    draft_yolo_audit["class_counts"] = {class_id_names.get(k, str(k)): v for k, v in sorted(global_cls_counts.items())}
    draft_yolo_audit["verification_status"] = "UNVERIFIED_COCO_STARTER_DRAFTS_ONLY"

    # Identify insufficient classes & readiness for training
    insufficient_classes = []
    if by_class["CUSTOMER"] < 20:
        insufficient_classes.append(f"CUSTOMER: {by_class['CUSTOMER']} verified (recommend >= 40 across train/val/test).")
    if by_class["WAITER"] < 15:
        insufficient_classes.append(f"WAITER: {by_class['WAITER']} verified (recommend >= 30 across train/val/test).")
    if by_class["MANAGER"] < 10:
        insufficient_classes.append(
            f"MANAGER: {by_class['MANAGER']} verified (0 confirmed manager instances exist across cctv1, ccvt7, ccvt8, ccvt9; requires dedicated floor-manager clips or 3-class [CUSTOMER, WAITER, UNKNOWN] initial scope)."
        )
    if by_split.get("test", 0) == 0:
        insufficient_classes.append(
            "TEST SPLIT: 0 person crops extracted in held-out `test` split (ccvt2 / ref_cctv_1796713816471) for unseen-venue evaluation."
        )

    training_gates = {
        "has_zero_integrity_errors": len(integrity_issues) == 0,
        "has_verified_train_crops": sum(by_class_split["train"].values()) >= 40,
        "has_verified_val_crops": sum(by_class_split["validation"].values()) >= 15,
        "has_verified_customer_and_waiter": by_class["CUSTOMER"] >= 20 and by_class["WAITER"] >= 15,
        "has_verified_manager_examples": by_class["MANAGER"] >= 10,
        "has_held_out_test_crops": sum(by_class_split["test"].values()) >= 10,
    }
    ready_3class = (
        training_gates["has_zero_integrity_errors"]
        and training_gates["has_verified_train_crops"]
        and training_gates["has_verified_val_crops"]
        and training_gates["has_verified_customer_and_waiter"]
    )
    ready_4class = ready_3class and training_gates["has_verified_manager_examples"]

    report = {
        "total_crops": len(rows),
        "verified_crops": verified_rows,
        "unverified_crops": unverified_rows,
        "completion_percentage": round((verified_rows / len(rows)) * 100.0, 2) if rows else 0.0,
        "integrity_passed": len(integrity_issues) == 0,
        "integrity_issue_count": len(integrity_issues),
        "integrity_issues": integrity_issues,
        "crops_per_video": dict(by_video),
        "unique_tracks_per_video": {k: len(v) for k, v in unique_tracks.items()},
        "crops_per_split": dict(by_split),
        "verified_class_distribution": by_class,
        "verified_class_by_split": by_class_split,
        "contact_sheets": contact_sheets,
        "venue_split_audit": venue_overlap_warnings,
        "draft_yolo_object_annotations": draft_yolo_audit,
        "insufficient_classes": insufficient_classes,
        "training_gates": training_gates,
        "ready_for_3class_role_training": ready_3class,
        "ready_for_4class_manager_training": ready_4class,
    }

    if out_json:
        os.makedirs(os.path.dirname(out_json) or ".", exist_ok=True)
        with open(out_json, "w", encoding="utf-8") as jf:
            json.dump(report, jf, indent=2)
    return report


def main():
    parser = argparse.ArgumentParser(description="Audit DineSight Phase 1.2 Role Crops & Draft YOLO Annotations")
    parser.add_argument("--csv", default="dataset/role_crops/role_labeling_sheet.csv")
    parser.add_argument("--out", default="dataset/role_crops/annotation_progress.json")
    args = parser.parse_args()

    rep = audit_role_crops_and_drafts(csv_path=args.csv, out_json=args.out)
    print("=" * 72)
    print("   DINESIGHT AI — ROLE CROP & ANNOTATION INTEGRITY AUDIT")
    print("=" * 72)
    print(f" Total Person Crops      : {rep['total_crops']}")
    print(f" Manually Verified       : {rep['verified_crops']} ({rep['completion_percentage']}%)")
    issue_cnt = rep["integrity_issue_count"]
    integrity_msg = "YES (0 errors)" if rep["integrity_passed"] else f"NO ({issue_cnt} issues)"
    print(f" Integrity Passed?       : {integrity_msg}")
    print(f" Crops per Video         : {rep['crops_per_video']}")
    print(f" Unique Tracks per Video : {rep['unique_tracks_per_video']}")
    print(f" Split Distribution      : {rep['crops_per_split']}")
    print(f" Verified Classes        : {rep['verified_class_distribution']}")
    print(f" Draft YOLO Frames/Boxes : {rep['draft_yolo_object_annotations']['total_images']} images / {rep['draft_yolo_object_annotations']['total_boxes']} boxes ({rep['draft_yolo_object_annotations']['verification_status']})")
    print(f" Draft YOLO Classes      : {rep['draft_yolo_object_annotations']['class_counts']}")
    print(f" Ready for Custom Train? : 3-Class={rep['ready_for_3class_role_training']} | 4-Class(with MANAGER)={rep['ready_for_4class_manager_training']}")
    if rep["insufficient_classes"]:
        print("\n[Insufficient Classes / Gaps]")
        for item in rep["insufficient_classes"]:
            print(f"  - {item}")
    print("=" * 72)


if __name__ == "__main__":
    main()
