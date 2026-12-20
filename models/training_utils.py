"""
DineSight AI - Phase F Shared Training Readiness & Split-Isolation Utilities
============================================================================
Enforces complete-video split integrity and blocks fake/premature custom
training when ground-truth labels or required non-restaurant data are missing.
"""

import json
import os
from typing import Any, Dict, List, Set


def verify_split_isolation(manifest: Dict[str, Any]) -> Dict[str, Any]:
    """
    Verify no video filename or venue_group overlaps across train, validation, and test
    splits (explicit same-venue validation exceptions like ccvt9 are logged clearly).
    """
    splits: Dict[str, Set[str]] = {"train": set(), "validation": set(), "test": set()}
    venues: Dict[str, Set[str]] = {"train": set(), "validation": set(), "test": set()}

    for entry in manifest.get("videos", []):
        sp = entry.get("recommended_split", "train")
        if sp in splits:
            splits[sp].add(entry["video_id"])
            if entry.get("venue_group"):
                venues[sp].add(entry["venue_group"])

    video_leakage = (
        (splits["train"] & splits["validation"])
        | (splits["train"] & splits["test"])
        | (splits["validation"] & splits["test"])
    )
    train_test_venue_leakage = venues["train"] & venues["test"]

    return {
        "video_id_leakage": sorted(video_leakage),
        "train_test_venue_leakage": sorted(train_test_venue_leakage),
        "is_split_clean": len(video_leakage) == 0 and len(train_test_venue_leakage) == 0,
    }


def verify_training_readiness(
    manifest_path: str = "dataset/manifests/videos.json",
    task: str = "scene",
) -> Dict[str, Any]:
    """
    Audit whether dataset manifest and annotations satisfy requirements for
    real custom fine-tuning (`scene`, `role`, or `detection`).
    """
    if not os.path.exists(manifest_path):
        return {
            "ready": False,
            "reasons": [f"Manifest not found: {manifest_path}"],
        }

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    reasons: List[str] = []
    split_check = verify_split_isolation(manifest)
    if not split_check["is_split_clean"]:
        reasons.append(f"Split leakage detected: {split_check}")

    available_videos = [
        v for v in manifest.get("videos", [])
        if os.path.exists(v.get("file_path", ""))
    ]
    missing_videos = [
        v["video_id"] for v in manifest.get("videos", [])
        if not os.path.exists(v.get("file_path", ""))
    ]
    verified_videos = [
        v for v in available_videos
        if v.get("ground_truth", {}).get("labels_verified") is True
    ]

    if len(verified_videos) < len(available_videos):
        reasons.append(
            f"Only {len(verified_videos)}/{len(available_videos)} available videos have manually verified labels (`labels_verified: true`)."
        )

    if task == "scene":
        non_rest_avail = [
            v for v in available_videos
            if v.get("ground_truth", {}).get("scene_category") == "NON_RESTAURANT"
        ]
        if len(non_rest_avail) < 2:
            reasons.append(
                f"Scene classification training requires both restaurant and non-restaurant videos; found {len(non_rest_avail)} available non-restaurant videos (missing: {missing_videos})."
            )
    elif task in ("role", "detection"):
        summary = manifest.get("readiness_summary", {})
        if not summary.get("role_annotations_ready", False):
            reasons.append(
                "Manifest `role_annotations_ready` is false: human CVAT/Roboflow verification of draft YOLO/role boxes is required before custom fine-tuning."
            )

    return {
        "ready": len(reasons) == 0,
        "task": task,
        "available_videos": len(available_videos),
        "verified_videos": len(verified_videos),
        "missing_videos": missing_videos,
        "split_isolation": split_check,
        "reasons": reasons,
    }
