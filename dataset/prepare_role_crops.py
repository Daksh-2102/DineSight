"""
DineSight AI - Phase 1.2 Task 2: Person-Crop Role Dataset Builder
==================================================================
Extracts tracked person crops strictly within video-level dataset splits
from `cctv1.mp4`, `ccvt7.mp4`, `ccvt8.mp4`, and `ccvt9.mp4` for manual
role labeling (`CUSTOMER`, `WAITER`, `MANAGER`, `UNKNOWN`).

IMPORTANT SCIENTIFIC SAFEGUARD:
- NEVER pre-fills `manual_role_label` from heuristic role predictions.
- Every extracted crop starts `UNVERIFIED` (empty `manual_role_label`) so human
  annotators label purely from visual/contextual evidence.
- Enforces complete-video split separation (`train` vs `validation`).
"""

import argparse
import csv
import json
import os
import sys
from typing import Any, Dict, List
import cv2
import numpy as np

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(REPO_ROOT, ".ultralytics"))

from backend.app.core.intelligence.role_classifier import ROLE_CLASS_ORDER, RoleClassifier
from backend.app.core.tracker import ByteTracker

TARGET_ROLE_VIDEOS = [
    {"video_id": "cctv1", "file_path": "cctv1.mp4", "split": "train", "sample_frames": 24},
    {"video_id": "ccvt7", "file_path": "ccvt7.mp4", "split": "train", "sample_frames": 24},
    {"video_id": "ccvt8", "file_path": "ccvt8.mp4", "split": "train", "sample_frames": 24},
    {"video_id": "ccvt9", "file_path": "ccvt9.mp4", "split": "validation", "sample_frames": 24},
]


def _save_contact_sheet(crop_entries: List[Dict[str, Any]], out_path: str, cols: int = 4, limit: int = 16) -> None:
    """Create a human-verifiable visual contact sheet showing crop_id and crop image."""
    picked = crop_entries[:limit]
    if not picked:
        return
    tile_w, tile_h = 160, 220
    rows = int(np.ceil(len(picked) / cols))
    sheet = np.full((rows * tile_h, cols * tile_w, 3), 24, dtype=np.uint8)

    for i, item in enumerate(picked):
        img = cv2.imread(item["crop_path"])
        if img is None:
            continue
        r, c = divmod(i, cols)
        y0, x0 = r * tile_h, c * tile_w
        resized = cv2.resize(img, (tile_w - 12, tile_h - 38), interpolation=cv2.INTER_AREA)
        sheet[y0 + 6 : y0 + tile_h - 32, x0 + 6 : x0 + tile_w - 6] = resized
        label = f"{item['video_id']} f{item['frame_index']} #{item['track_id']}"
        cv2.putText(
            sheet,
            label[:22],
            (x0 + 6, y0 + tile_h - 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.38,
            (225, 235, 245),
            1,
            cv2.LINE_AA,
        )
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    cv2.imwrite(out_path, sheet)


def extract_role_crops(
    output_root: str = "dataset/role_crops",
    yolo_weights: str = "data/models/yolov8n.pt",
    conf_threshold: float = 0.30,
    min_crop_px: int = 28,
    max_crops_per_video: int = 48,
) -> Dict[str, Any]:
    """
    Sample continuous frame bursts from target videos, run ByteTracker (`person` only),
    and export unlabelled person crops + a blank human-verification CSV manifest.
    """
    os.makedirs(output_root, exist_ok=True)
    for sp in ("train", "validation", "test"):
        os.makedirs(os.path.join(output_root, sp, "unlabeled"), exist_ok=True)
        for cls_name in ROLE_CLASS_ORDER:
            os.makedirs(os.path.join(output_root, sp, cls_name), exist_ok=True)

    tracker = ByteTracker(model_path=yolo_weights, conf_threshold=conf_threshold, include_tableware=False)
    all_rows: List[Dict[str, Any]] = []
    video_stats: List[Dict[str, Any]] = []

    for spec in TARGET_ROLE_VIDEOS:
        vid = spec["video_id"]
        vpath = spec["file_path"]
        split = spec["split"]
        if not os.path.exists(vpath):
            video_stats.append({"video_id": vid, "split": split, "status": "MISSING_FILE", "crops_extracted": 0})
            continue

        cap = cv2.VideoCapture(vpath)
        if not cap.isOpened():
            video_stats.append({"video_id": vid, "split": split, "status": "ERROR_UNREADABLE", "crops_extracted": 0})
            continue

        tracker.reset()
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0) or 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            target_n = int(spec["sample_frames"])
            # Sample 3 short consecutive tracking windows (start/mid/end) so each person gets tracked crops
            per_burst = max(4, target_n // 3)
            step = max(1, int(round(fps * 0.4)))
            anchors = [
                max(0, int(0.08 * total_frames)),
                max(0, int(0.45 * total_frames)),
                max(0, int(0.78 * total_frames)),
            ]

            extracted_for_vid: List[Dict[str, Any]] = []
            seen_track_frame = set()
            for b_id, anc in enumerate(anchors):
                tracker.reset()
                for k in range(per_burst):
                    f_idx = min(max(0, total_frames - 1), anc + k * step)
                    cap.set(cv2.CAP_PROP_POS_FRAMES, f_idx)
                    ok, frame = cap.read()
                    if not ok or frame is None:
                        continue
                    tracks = tracker.update(frame)
                    for trk in tracks:
                        tid = int(trk.get("track_id", -1))
                        if tid < 0:
                            continue
                        # Sample at most once every 2nd burst frame per track to keep crops diverse
                        if (b_id, tid, k // 2) in seen_track_frame:
                            continue
                        seen_track_frame.add((b_id, tid, k // 2))

                        bbox = trk.get("bbox", [0, 0, 0, 0])
                        crop, meta = RoleClassifier.extract_person_crop(frame, bbox, pad_ratio=0.06)
                        if crop is None or not meta.get("valid", False):
                            continue
                        if min(meta["crop_width"], meta["crop_height"]) < min_crop_px:
                            continue

                        crop_id = f"{vid}_b{b_id}_f{f_idx:06d}_t{tid:04d}"
                        rel_crop_path = os.path.join(output_root, split, "unlabeled", f"{crop_id}.jpg").replace("\\", "/")
                        cv2.imwrite(rel_crop_path, crop, [cv2.IMWRITE_JPEG_QUALITY, 94])

                        entry = {
                            "crop_id": crop_id,
                            "video_id": vid,
                            "split": split,
                            "frame_index": f_idx,
                            "timestamp_sec": round(f_idx / fps, 2),
                            "track_id": tid,
                            "det_confidence": round(float(trk.get("confidence", 0.0)), 3),
                            "crop_width": meta["crop_width"],
                            "crop_height": meta["crop_height"],
                            "crop_path": rel_crop_path,
                            "manual_role_label": "",  # Strictly blank — human must verify!
                            "label_status": "UNVERIFIED",
                            "annotator_notes": "",
                        }
                        extracted_for_vid.append(entry)
                        if len(extracted_for_vid) >= max_crops_per_video:
                            break
                    if len(extracted_for_vid) >= max_crops_per_video:
                        break
                if len(extracted_for_vid) >= max_crops_per_video:
                    break

            all_rows.extend(extracted_for_vid)
            sheet_path = os.path.join(output_root, f"contact_sheet_{vid}.jpg").replace("\\", "/")
            _save_contact_sheet(extracted_for_vid, sheet_path)
            video_stats.append({
                "video_id": vid,
                "split": split,
                "status": "EXTRACTED",
                "crops_extracted": len(extracted_for_vid),
                "verified_crops": 0,
                "contact_sheet": sheet_path,
            })
            print(f"Extracted {len(extracted_for_vid):2d} unlabeled person crops from {vid:6s} (split={split})")
        finally:
            cap.release()

    csv_path = os.path.join(output_root, "role_labeling_sheet.csv").replace("\\", "/")
    cols = [
        "crop_id",
        "video_id",
        "split",
        "frame_index",
        "timestamp_sec",
        "track_id",
        "det_confidence",
        "crop_width",
        "crop_height",
        "crop_path",
        "manual_role_label",
        "label_status",
        "annotator_notes",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=cols)
        writer.writeheader()
        writer.writerows(all_rows)

    summary = {
        "workflow_note": "Crops are strictly UNVERIFIED (no heuristic auto-labeling). Human reviewer must fill `manual_role_label` with CUSTOMER, WAITER, MANAGER, or UNKNOWN and set `label_status=VERIFIED`.",
        "total_crops_extracted": len(all_rows),
        "verified_crops_count": 0,
        "ready_for_custom_training": False,
        "manager_examples_note": "Insufficient verified MANAGER examples in current 4 clips; leave MANAGER slots empty or collect dedicated floor-manager clips rather than fabricating.",
        "labeling_csv": csv_path,
        "videos": video_stats,
    }
    manifest_json = os.path.join(output_root, "role_crops_manifest.json").replace("\\", "/")
    with open(manifest_json, "w", encoding="utf-8") as jf:
        json.dump(summary, jf, indent=2)
    return summary


def organize_verified_crops_from_csv(csv_path: str = "dataset/role_crops/role_labeling_sheet.csv", output_root: str = "dataset/role_crops") -> Dict[str, int]:
    """Copy manually verified CSV rows into split/ROLE folders cleanly without leaking splits."""
    import shutil

    if not os.path.exists(csv_path):
        raise FileNotFoundError(f"Labeling CSV not found: {csv_path}")

    counts: Dict[str, int] = {r: 0 for r in ROLE_CLASS_ORDER}
    with open(csv_path, "r", encoding="utf-8") as cf:
        for row in csv.DictReader(cf):
            lbl = row.get("manual_role_label", "").strip().upper()
            status = row.get("label_status", "").strip().upper()
            if status != "VERIFIED" or lbl not in ROLE_CLASS_ORDER:
                continue
            src = row["crop_path"]
            split = row["split"]
            if not os.path.exists(src):
                continue
            dst_dir = os.path.join(output_root, split, lbl)
            os.makedirs(dst_dir, exist_ok=True)
            shutil.copy2(src, os.path.join(dst_dir, os.path.basename(src)))
            counts[lbl] += 1
    return counts


def main():
    parser = argparse.ArgumentParser(description="Extract unlabelled person crops cleanly for Role Dataset labeling.")
    parser.add_argument("--output-root", default="dataset/role_crops")
    parser.add_argument("--max-crops-per-video", type=int, default=48)
    parser.add_argument("--organize", action="store_true", help="Organize manually verified CSV entries into role folders")
    args = parser.parse_args()

    if args.organize:
        counts = organize_verified_crops_from_csv(
            csv_path=os.path.join(args.output_root, "role_labeling_sheet.csv"),
            output_root=args.output_root,
        )
        print("Verified crop distribution organized:", counts)
    else:
        extract_role_crops(output_root=args.output_root, max_crops_per_video=args.max_crops_per_video)


if __name__ == "__main__":
    main()
