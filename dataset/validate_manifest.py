"""
DineSight AI - Phase 1 Dataset Manifest Validator & Readiness Checker
====================================================================
Reads `dataset/manifests/videos.json`, verifies actual MP4 file presence
and decode status, checks complete-video / venue-group split integrity,
and prints an honest dataset readiness report before any model training.

Usage:
    python dataset/validate_manifest.py
"""

import json
import os
import sys
from collections import Counter, defaultdict
import cv2

MANIFEST_PATH = "dataset/manifests/videos.json"


def validate_manifest(manifest_path: str = MANIFEST_PATH) -> dict:
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Manifest not found: {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    videos = manifest.get("videos", [])
    split_counts = Counter()
    scene_counts = Counter()
    occupancy_counts = Counter()
    venue_splits = defaultdict(set)

    available_files = []
    missing_files = []
    unreadable_files = []
    verified_count = 0

    for entry in videos:
        vid = entry["video_id"]
        path = entry["file_path"]
        split = entry.get("recommended_split", "unassigned")
        gt = entry.get("ground_truth", {})
        scene = gt.get("scene_category", "UNKNOWN")
        occ = gt.get("occupancy_category", "UNKNOWN")

        split_counts[split] += 1
        scene_counts[scene] += 1
        if scene == "RESTAURANT":
            occupancy_counts[occ] += 1
        if gt.get("labels_verified"):
            verified_count += 1

        venue = entry.get("venue_group")
        if venue:
            venue_splits[venue].add((split, vid))

        if os.path.exists(path):
            cap = cv2.VideoCapture(path)
            ok = cap.isOpened()
            ok_read, _ = cap.read() if ok else (False, None)
            cap.release()
            if ok and ok_read:
                available_files.append(vid)
            else:
                unreadable_files.append((vid, path))
        else:
            missing_files.append((vid, path))

    # Warn if a venue group spans train & test
    venue_warnings = []
    for venue, items in venue_splits.items():
        splits_used = {s for s, _ in items}
        if len(splits_used) > 1:
            vids_list = sorted(f"{s}:{v}" for s, v in items)
            venue_warnings.append(f"{venue} -> {sorted(splits_used)} ({vids_list})")

    return {
        "total_manifest_entries": len(videos),
        "available_and_readable": len(available_files),
        "missing_files": missing_files,
        "unreadable_files": unreadable_files,
        "manually_verified_entries": verified_count,
        "scene_distribution": dict(scene_counts),
        "restaurant_occupancy_distribution": dict(occupancy_counts),
        "split_distribution": dict(split_counts),
        "same_venue_overlap_warnings": venue_warnings,
    }


def main():
    report = validate_manifest()
    print("\n" + "=" * 70)
    print("       DINESIGHT AI — PHASE 1 DATASET READINESS REPORT")
    print("=" * 70)
    print(f" Manifest Entries         : {report['total_manifest_entries']}")
    print(f" Available & Readable     : {report['available_and_readable']}")
    print(f" Manually Verified Labels : {report['manually_verified_entries']}")
    print(f" Scene Distribution       : {report['scene_distribution']}")
    print(f" Occupancy (Provisional)  : {report['restaurant_occupancy_distribution']}")
    print(f" Split Distribution       : {report['split_distribution']}")

    if report["missing_files"]:
        print("\n[Missing Video Slots Awaiting User Upload]")
        for vid, path in report["missing_files"]:
            print(f"  - {vid}: {path}")

    if report["unreadable_files"]:
        print("\n[Corrupted / Unreadable Videos]")
        for vid, path in report["unreadable_files"]:
            print(f"  - {vid}: {path}")

    if report["same_venue_overlap_warnings"]:
        print("\n[Venue Leakage Warnings (Non-Test Splits)]")
        for w in report["same_venue_overlap_warnings"]:
            print(f"  ! {w}")

    ready_for_training = (
        len(report["missing_files"]) == 0
        and len(report["unreadable_files"]) == 0
        and report["manually_verified_entries"] >= 10
    )
    print(f"\n Custom Training Ready?   : {'YES' if ready_for_training else 'NO (See blocking gaps above)'}")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
