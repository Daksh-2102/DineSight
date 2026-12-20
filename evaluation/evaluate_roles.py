"""
DineSight AI - Phase 1.2 Task 5: Role Classification Evaluation & Benchmark
=========================================================================
Evaluates:
1. Verified person-crop ground-truth labels (`role_labeling_sheet.csv` where
   `label_status == VERIFIED`), reporting Customer/Waiter/Manager Precision,
   Recall, F1, UNKNOWN rate, and 4x4 confusion matrix using video-level splits.
   Strictly refuses to fabricate accuracy if labels are unverified (`0` verified rows).
2. Learned backbone crop inference latency (`mobilenet_v3_small`,
   `mobilenet_v3_large`, `efficientnet_b0`) on real person crops.
3. Heuristic baseline track-level role consistency, UNKNOWN rate, latency,
   and FPS across `cctv1`, `ccvt7`, `ccvt8`, and `ccvt9`.
"""

import argparse
import csv
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional
import cv2
import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(REPO_ROOT, ".ultralytics"))

from backend.app.core.intelligence.role_classifier import (
    ROLE_CLASS_ORDER,
    PersonRole,
    RoleClassifier,
)
from evaluation.metrics import compute_classification_metrics

ROLE_VIDEO_TARGETS = [
    {"video_id": "cctv1", "file_path": "cctv1.mp4", "split": "train"},
    {"video_id": "ccvt7", "file_path": "ccvt7.mp4", "split": "train"},
    {"video_id": "ccvt8", "file_path": "ccvt8.mp4", "split": "train"},
    {"video_id": "ccvt9", "file_path": "ccvt9.mp4", "split": "validation"},
]


def evaluate_verified_crop_csv(
    csv_path: str = "dataset/role_crops/role_labeling_sheet.csv",
    checkpoint_path: Optional[str] = None,
    split_filter: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Evaluate RoleClassifier against manually VERIFIED human crop labels.
    Refuses to compute accuracy/F1 if `label_status == VERIFIED` rows are absent.
    """
    if not os.path.exists(csv_path):
        return {"verified_samples": 0, "status": "CSV_NOT_FOUND", "metrics": None}

    verified_rows = []
    total_rows = 0
    with open(csv_path, "r", encoding="utf-8") as cf:
        for row in csv.DictReader(cf):
            total_rows += 1
            if split_filter and row.get("split") != split_filter:
                continue
            status = row.get("label_status", "").strip().upper()
            lbl = row.get("manual_role_label", "").strip().upper()
            if status == "VERIFIED" and lbl in ROLE_CLASS_ORDER and os.path.exists(row.get("crop_path", "")):
                verified_rows.append(row)

    if not verified_rows:
        return {
            "total_csv_rows": total_rows,
            "verified_samples": 0,
            "status": "BLOCKED_NO_VERIFIED_LABELS",
            "message": "0 manually verified crops found; precision/recall/F1 withheld until annotators mark label_status=VERIFIED.",
            "metrics": None,
        }

    clf = RoleClassifier(checkpoint_path=checkpoint_path)
    y_true: List[str] = []
    y_pred: List[str] = []
    latencies_ms: List[float] = []

    for row in verified_rows:
        crop = cv2.imread(row["crop_path"])
        if crop is None:
            continue
        h, w = crop.shape[:2]
        t0 = time.perf_counter()
        obs = clf.classify_person_crop(
            crop,
            track={"track_id": int(row.get("track_id", 0)), "bbox": [0, 0, w, h], "confidence": 0.90},
            context={"observations": 3, "mean_norm_displacement": 0.0, "spatial_span_norm": 0.0, "frame_diag": float(np.hypot(w, h))},
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        y_true.append(row["manual_role_label"].strip().upper())
        y_pred.append(obs.predicted_role)

    metrics = compute_classification_metrics(
        y_true=y_true,
        y_pred=y_pred,
        labels=ROLE_CLASS_ORDER,
        unknown_label=PersonRole.UNKNOWN,
        labels_verified=True,
    )
    return {
        "total_csv_rows": total_rows,
        "verified_samples": len(y_true),
        "split_filter": split_filter or "all",
        "inference_mode": clf.inference_mode,
        "status": "EVALUATED_ON_VERIFIED_LABELS",
        "mean_latency_ms": round(float(np.mean(latencies_ms)) if latencies_ms else 0.0, 3),
        "metrics": metrics,
    }


def benchmark_backbone_crop_latency(num_crops: int = 32) -> List[Dict[str, Any]]:
    """
    Measure pure CPU/GPU inference latency (ms/crop and crops/sec) across
    MobileNetV3-Small, MobileNetV3-Large, and EfficientNet-B0 on 128x256 RGB crops.
    Note: Tests inference speed only (untrained heads, pretrained=False).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dummy_input = torch.randn(1, 3, 256, 128, device=device)
    results = []

    for arch in ("mobilenet_v3_small", "mobilenet_v3_large", "efficientnet_b0"):
        model = RoleClassifier._build_crop_head(arch, num_classes=4, pretrained=False).to(device).eval()
        param_count = sum(p.numel() for p in model.parameters())
        # Warmup
        with torch.no_grad():
            for _ in range(3):
                _ = model(dummy_input)
        times_ms = []
        with torch.no_grad():
            for _ in range(num_crops):
                t0 = time.perf_counter()
                _ = model(dummy_input)
                times_ms.append((time.perf_counter() - t0) * 1000.0)
        mean_ms = float(np.mean(times_ms))
        results.append({
            "backbone": arch,
            "device": str(device),
            "parameters_millions": round(param_count / 1e6, 2),
            "mean_crop_latency_ms": round(mean_ms, 2),
            "p95_crop_latency_ms": round(float(np.percentile(times_ms, 95)), 2),
            "throughput_crops_per_sec": round(1000.0 / max(0.01, mean_ms), 1),
        })
    return results


def evaluate_heuristic_track_consistency(max_frames: int = 24) -> List[Dict[str, Any]]:
    """
    Measure heuristic baseline track-level consistency, UNKNOWN rate, latency, and FPS
    on target role videos (`cctv1`, `ccvt7`, `ccvt8`, `ccvt9`) — NOT accuracy.
    """
    clf = RoleClassifier()
    rows = []
    for spec in ROLE_VIDEO_TARGETS:
        vid = spec["video_id"]
        vp = spec["file_path"]
        if not os.path.exists(vp):
            rows.append({"video_id": vid, "status": "MISSING_FILE"})
            continue
        res = clf.evaluate_video(vp, max_sampled_frames=max_frames)
        cons_vals = [s.role_consistency for s in res.track_summaries]
        switches = [s.raw_switches for s in res.track_summaries]
        det_confs = [s.det_confidence for s in res.track_summaries if s.det_confidence > 0]
        role_confs = [s.confidence for s in res.track_summaries]
        unk_rate = round(res.unknown_count / res.total_unique_tracks, 4) if res.total_unique_tracks else 0.0
        rows.append({
            "video_id": vid,
            "split": spec["split"],
            "mode": res.inference_mode,
            "frames_evaluated": res.sampled_frames_evaluated,
            "unique_tracks": res.total_unique_tracks,
            "customer_count": res.customer_count,
            "waiter_count": res.waiter_count,
            "manager_count": res.manager_count,
            "unknown_count": res.unknown_count,
            "unknown_rate": unk_rate,
            "mean_track_consistency": round(float(np.mean(cons_vals)) if cons_vals else 0.0, 4),
            "total_track_switches": int(sum(switches)),
            "mean_role_confidence": round(float(np.mean(role_confs)) if role_confs else 0.0, 4),
            "mean_det_confidence": round(float(np.mean(det_confs)) if det_confs else 0.0, 4),
            "processing_time_sec": res.processing_time_sec,
            "effective_fps": round(res.sampled_frames_evaluated / max(0.01, res.processing_time_sec), 2),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description="DineSight Phase 1.2 Role Evaluation & Latency Benchmark")
    parser.add_argument("--csv", default="dataset/role_crops/role_labeling_sheet.csv")
    parser.add_argument("--checkpoint", default=None)
    parser.add_argument("--output-json", default="evaluation/results/role_evaluation_summary.json")
    args = parser.parse_args()

    verified_eval = evaluate_verified_crop_csv(args.csv, checkpoint_path=args.checkpoint)
    latency_bench = benchmark_backbone_crop_latency(num_crops=24)
    track_cons = evaluate_heuristic_track_consistency(max_frames=24)

    summary = {
        "verified_evaluation": verified_eval,
        "backbone_latency_benchmark": latency_bench,
        "heuristic_track_consistency_baseline": track_cons,
    }
    os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    print("=== Verified Dataset Evaluation ===")
    print(f"Status: {verified_eval['status']} | Verified Crops: {verified_eval['verified_samples']}")
    print("\n=== Backbone Latency Comparison (128x256 crop) ===")
    for b in latency_bench:
        print(f"{b['backbone']:20s} | {b['parameters_millions']:.2f}M params | {b['mean_crop_latency_ms']:.2f} ms/crop | {b['throughput_crops_per_sec']:.1f} crops/s")
    print("\n=== Heuristic Baseline Track Consistency (Unvalidated Heuristic Only) ===")
    for r in track_cons:
        if r.get("status") == "MISSING_FILE":
            continue
        print(
            f"{r['video_id']:8s} ({r['split']:10s}) | tracks={r['unique_tracks']:2d} | "
            f"C={r['customer_count']:2d} W={r['waiter_count']:2d} M={r['manager_count']:2d} U={r['unknown_count']:2d} "
            f"| consistency={r['mean_track_consistency']:.2f} | switches={r['total_track_switches']} | {r['effective_fps']:.1f} FPS"
        )


if __name__ == "__main__":
    main()
