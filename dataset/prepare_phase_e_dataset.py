"""
DineSight AI - Phase E Dataset Frame Extraction & CVAT Draft Pre-Labeler
========================================================================
Extracts evenly spaced frames from each video strictly inside its manifest
`recommended_split` (`train`, `validation`, `test`) so frames from the same
video/venue never leak across splits.

Optionally creates unverified YOLO `.txt` draft boxes (COCO person->0, chair->4,
tableware->6) strictly as a CVAT/Roboflow annotation starter. Draft boxes are
explicitly flagged as UNVERIFIED and must be reviewed and re-tagged (e.g.
separating `customer` vs `waiter` vs `manager`, plus drawing `dining_table` and
`tray`) before Phase F training.
"""

import argparse
import json
import os
import sys
from typing import Dict, List
import cv2
import numpy as np

# Allow standalone script execution from repo root
REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(REPO_ROOT, ".ultralytics"))

from backend.app.core.detector import (
    COCO_TABLEWARE_CLASSES,
    YOLODetector,
)

# COCO ID -> provisional draft Phase 1 class ID (NEVER treat as ground truth)
COCO_TO_DRAFT_PHASE1 = {
    0: 0,   # person -> provisional class 0 (requires manual customer/waiter/manager review)
    56: 4,  # chair -> 4: chair
    **{cid: 6 for cid in COCO_TABLEWARE_CLASSES},  # cups/bowls/bottles/cutlery -> 6: food
}


def extract_frames_for_dataset(
    manifest_path: str = "dataset/manifests/videos.json",
    frames_root: str = "dataset/frames",
    frames_per_video: int = 12,
    prelabel: bool = True,
    yolo_weights: str = "data/models/yolov8n.pt",
    conf_threshold: float = 0.25,
    summary_out: str = "dataset/annotations/phase_e_extraction_summary.json",
) -> Dict:
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    detector = None
    if prelabel:
        detector = YOLODetector(
            model_path=yolo_weights,
            conf_threshold=conf_threshold,
            target_classes=[0, 56] + list(COCO_TABLEWARE_CLASSES),
            imgsz=640,
        )

    split_totals: Dict[str, Dict[str, int]] = {
        "train": {"videos": 0, "images": 0, "draft_boxes": 0},
        "validation": {"videos": 0, "images": 0, "draft_boxes": 0},
        "test": {"videos": 0, "images": 0, "draft_boxes": 0},
    }
    video_reports: List[Dict] = []

    for entry in manifest.get("videos", []):
        vid = entry["video_id"]
        vpath = entry["file_path"]
        split = entry.get("recommended_split", "train")
        if split not in split_totals:
            split = "train"

        if not os.path.exists(vpath):
            video_reports.append({
                "video_id": vid,
                "split": split,
                "status": "SKIPPED_MISSING_FILE",
                "extracted_images": 0,
                "draft_boxes": 0,
            })
            continue

        img_dir = os.path.join(frames_root, split, "images")
        lbl_dir = os.path.join(frames_root, split, "labels")
        os.makedirs(img_dir, exist_ok=True)
        os.makedirs(lbl_dir, exist_ok=True)

        cap = cv2.VideoCapture(vpath)
        if not cap.isOpened():
            video_reports.append({
                "video_id": vid,
                "split": split,
                "status": "ERROR_UNREADABLE",
                "extracted_images": 0,
                "draft_boxes": 0,
            })
            continue

        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        count = max(1, int(frames_per_video))
        # Longer clips (> 3 min) can carry up to 18 frames; short clips get up to `count`
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0) or 25.0
        dur = total_frames / fps if total_frames > 0 else 0.0
        n_pick = min(total_frames, count + 6) if dur > 180.0 else min(max(1, total_frames), count)

        indices = np.linspace(0, max(0, total_frames - 1), num=n_pick, dtype=int)
        picked_indices = sorted(set(int(x) for x in indices))

        saved_imgs = 0
        vid_boxes = 0
        for idx in picked_indices:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                continue

            fh, fw = frame.shape[:2]
            stem = f"{vid}_f{idx:06d}"
            img_path = os.path.join(img_dir, f"{stem}.jpg")
            lbl_path = os.path.join(lbl_dir, f"{stem}.txt")

            cv2.imwrite(img_path, frame, [cv2.IMWRITE_JPEG_QUALITY, 92])
            saved_imgs += 1

            if detector is not None:
                dets = detector.detect(frame)
                lines = []
                for d in dets:
                    draft_cls = COCO_TO_DRAFT_PHASE1.get(int(d["class_id"]))
                    if draft_cls is None:
                        continue
                    x1, y1, x2, y2 = d["bbox"]
                    xc = max(0.0, min(1.0, ((x1 + x2) / 2.0) / fw))
                    yc = max(0.0, min(1.0, ((y1 + y2) / 2.0) / fh))
                    bw = max(0.0, min(1.0, (x2 - x1) / fw))
                    bh = max(0.0, min(1.0, (y2 - y1) / fh))
                    if bw > 0.0 and bh > 0.0:
                        lines.append(f"{draft_cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                with open(lbl_path, "w", encoding="utf-8") as lf:
                    lf.write("\n".join(lines) + ("\n" if lines else ""))
                vid_boxes += len(lines)

        cap.release()
        split_totals[split]["videos"] += 1
        split_totals[split]["images"] += saved_imgs
        split_totals[split]["draft_boxes"] += vid_boxes

        video_reports.append({
            "video_id": vid,
            "venue_group": entry.get("venue_group"),
            "split": split,
            "status": "EXTRACTED",
            "extracted_images": saved_imgs,
            "draft_unverified_boxes": vid_boxes,
            "annotation_review_status": "DRAFT_NEEDS_HUMAN_VERIFICATION",
        })
        print(f"Prepared {vid:24s} -> split={split:10s} | imgs={saved_imgs:2d} | draft_boxes={vid_boxes:3d}")

    summary = {
        "note": "Draft YOLO labels are unverified starter boxes from COCO yolov8n.pt; review and re-label customer/waiter/manager/dining_table/tray in CVAT or Roboflow before Phase F training.",
        "dataset_yaml": "dataset/annotations/dinesight_phase1.yaml",
        "split_totals": split_totals,
        "videos": video_reports,
    }
    os.makedirs(os.path.dirname(summary_out) or ".", exist_ok=True)
    with open(summary_out, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Prepare DineSight Phase E frame dataset with split isolation.")
    parser.add_argument("--manifest", default="dataset/manifests/videos.json")
    parser.add_argument("--frames-per-video", type=int, default=12)
    parser.add_argument("--no-prelabel", action="store_true", help="Extract images without starter YOLO draft boxes")
    args = parser.parse_args()

    extract_frames_for_dataset(
        manifest_path=args.manifest,
        frames_per_video=args.frames_per_video,
        prelabel=not args.no_prelabel,
    )


if __name__ == "__main__":
    main()
