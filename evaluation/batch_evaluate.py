"""
DineSight AI - Phase G Multi-Video Batch Evaluation Pipeline
============================================================
Single-command sequential batch evaluator across all videos registered in a
dataset manifest (`dataset/manifests/videos.json`):
1. Validates video file presence & reads metadata (resolution, FPS, frames, duration).
2. Runs strictly sequential inference (one controlled worker safe for RTX 2050 4 GB VRAM).
3. Executes hierarchical Step 1 -> Step 2 -> Step 3/4 pipeline:
   - Step 1: SceneClassifier (RESTAURANT / NON_RESTAURANT / UNCERTAIN)
   - Step 2: OccupancyClassifier (EMPTY / NON_EMPTY / UNCERTAIN) if RESTAURANT
   - Step 3/4: YOLOv8 + ByteTrack + RoleClassifier (CUSTOMER / WAITER / MANAGER / UNKNOWN)
4. Continues remaining videos if one video is missing or corrupted.
5. Exports annotated output MP4 clips, per-video JSON files, combined CSV & JSON reports,
   and confusion matrices (strictly distinguishing provisional vs verified ground truth).
"""

import argparse
import csv
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Tuple
import cv2
import numpy as np
import torch

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(REPO_ROOT, ".ultralytics"))

from backend.app.core.intelligence.occupancy_classifier import (
    OccupancyClassifier,
    OccupancyLabel,
)
from backend.app.core.intelligence.role_classifier import (
    PersonRole,
    RoleClassifier,
    TrackRoleAggregator,
)
from backend.app.core.intelligence.scene_classifier import (
    SceneClassifier,
    SceneLabel,
)
from backend.app.core.tracker import ByteTracker
from evaluation.metrics import compute_classification_metrics


ROLE_BGR_COLORS = {
    PersonRole.CUSTOMER: (72, 199, 116),   # Emerald green
    PersonRole.WAITER: (0, 155, 255),      # Amber / orange
    PersonRole.MANAGER: (255, 200, 0),     # Cyan
    PersonRole.UNKNOWN: (160, 170, 185),   # Muted slate grey
}


def _hardware_summary() -> Dict[str, Any]:
    cuda_ok = torch.cuda.is_available()
    return {
        "cuda_available": cuda_ok,
        "device_used": f"cuda:0 ({torch.cuda.get_device_name(0)})" if cuda_ok else "CPU",
        "torch_version": torch.__version__,
    }


def _probe_video_metadata(video_path: str) -> Dict[str, Any]:
    if not os.path.exists(video_path):
        raise FileNotFoundError(f"Video file missing: {video_path}")
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Corrupted or unreadable video stream: {video_path}")
    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 0)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 0)
        ok, first_frame = cap.read()
        if not ok or first_frame is None or first_frame.size == 0:
            raise RuntimeError(f"Video opened but failed to decode initial frame: {video_path}")
        dur = round(total_frames / fps, 2) if fps > 0 and total_frames > 0 else 0.0
        return {
            "width": w,
            "height": h,
            "fps": round(fps, 2),
            "frame_count": total_frames,
            "duration_sec": dur,
        }
    finally:
        cap.release()


def _draw_annotated_hud(
    frame: np.ndarray,
    video_id: str,
    scene_label: str,
    scene_conf: float,
    occ_label: str,
    counts: Dict[str, int],
    device_label: str,
    fps_val: float,
) -> Tuple[np.ndarray, int]:
    canvas = frame.copy()
    h, w = canvas.shape[:2]
    banner_h = min(68, max(48, int(h * 0.095)))
    overlay = canvas.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (14, 18, 26), -1)
    cv2.addWeighted(overlay, 0.80, canvas, 0.20, 0, canvas)

    line1 = (
        f"DineSight Phase 1 | {video_id} | Scene: {scene_label} ({scene_conf:.2f}) "
        f"| Occupancy: {occ_label}"
    )
    line2 = (
        f"Customer: {counts.get('CUSTOMER', 0)}   Waiter: {counts.get('WAITER', 0)}   "
        f"Manager: {counts.get('MANAGER', 0)}   Unknown: {counts.get('UNKNOWN', 0)}   "
        f"| {device_label} @ {fps_val:.1f} FPS"
    )
    scale = max(0.38, min(0.60, w / 1900.0))
    cv2.putText(canvas, line1, (12, int(banner_h * 0.40)), cv2.FONT_HERSHEY_SIMPLEX, scale, (240, 245, 255), 1, cv2.LINE_AA)
    cv2.putText(canvas, line2, (12, int(banner_h * 0.80)), cv2.FONT_HERSHEY_SIMPLEX, scale * 0.92, (145, 215, 255), 1, cv2.LINE_AA)
    return canvas, banner_h


def _draw_compact_role_badge(
    img: np.ndarray,
    bbox: List[int],
    display_id: int,
    role_lbl: str,
    role_conf: float,
    min_y: int,
    placed_rects: List[Tuple[int, int, int, int]],
    draw_box: bool = True,
    draw_label: bool = True,
) -> None:
    """Draw clean role-colored box and non-overlapping compact ID pill inside frame bounds."""
    h, w = img.shape[:2]
    x1, y1, x2, y2 = [max(0, min(w - 1, bbox[0])), max(0, min(h - 1, bbox[1])), max(0, min(w - 1, bbox[2])), max(0, min(h - 1, bbox[3]))]

    is_unknown = role_lbl == PersonRole.UNKNOWN
    color = ROLE_BGR_COLORS.get(role_lbl, (150, 160, 175))
    if draw_box:
        thickness = 1 if is_unknown else 2
        cv2.rectangle(img, (x1, y1), (x2, y2), color, thickness)

    if not draw_label:
        return

    short_map = {
        PersonRole.CUSTOMER: f"#{display_id} CUST {int(round(role_conf * 100))}%",
        PersonRole.WAITER: f"#{display_id} WAIT {int(round(role_conf * 100))}%",
        PersonRole.MANAGER: f"#{display_id} MGR {int(round(role_conf * 100))}%",
        PersonRole.UNKNOWN: f"#{display_id}",
    }
    tag = short_map.get(role_lbl, f"#{display_id}")
    font = cv2.FONT_HERSHEY_SIMPLEX
    scale = max(0.26, min(0.32, w / 3600.0)) if is_unknown else max(0.30, min(0.37, w / 3200.0))
    (tw, th), _ = cv2.getTextSize(tag, font, scale, 1)

    pad_x, pad_y = 4, 2
    pw = tw + 2 * pad_x
    ph = th + 2 * pad_y

    # Clamp horizontally inside frame and vertically below HUD
    px = max(2, min(w - pw - 2, x1))
    py_top = y1 - ph - 2
    if py_top < min_y:
        py_top = max(min_y, y1 + 2)

    # Nudge vertically if overlapping an existing badge on the same frame
    for _ in range(4):
        cand = (px, py_top, px + pw, py_top + ph)
        overlap = any(
            not (cand[2] < r[0] or cand[0] > r[2] or cand[3] < r[1] or cand[1] > r[3])
            for r in placed_rects
        )
        if not overlap:
            break
        py_top = min(h - ph - 2, py_top + ph + 2)

    placed_rects.append((px, py_top, px + pw, py_top + ph))

    bg_color = (50, 56, 68) if is_unknown else color
    txt_color = (220, 226, 234) if is_unknown else (10, 14, 20)
    cv2.rectangle(img, (px, py_top), (px + pw, py_top + ph), bg_color, -1)
    cv2.putText(img, tag, (px + pad_x, py_top + ph - pad_y), font, scale, txt_color, 1, cv2.LINE_AA)


def _run_tracking_and_annotate(
    video_id: str,
    video_path: str,
    out_video_path: Optional[str],
    tracker: ByteTracker,
    role_clf: RoleClassifier,
    scene_label: str,
    scene_conf: float,
    occ_label: str,
    run_detection_roles: bool,
    max_annotated_frames: int,
    sample_stride: int,
    device_label: str,
) -> Dict[str, Any]:
    """
    Runs continuous segment tracking + role classification cleanly and optionally saves
    an annotated output MP4 showing bounding boxes, ByteTrack IDs, role labels, and HUD.
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to reopen video for tracking/annotation: {video_path}")

    tracker.reset()
    t0 = time.perf_counter()

    try:
        fps = float(cap.get(cv2.CAP_PROP_FPS) or 25.0) or 25.0
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH) or 1280)
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT) or 720)
        diag = max(1.0, float(np.hypot(w, h)))

        # Pick a contiguous busy/midpoint segment for long videos so annotated preview shows action
        stride = max(1, int(sample_stride))
        needed_raw = max(1, int(max_annotated_frames)) * stride
        if total_frames > needed_raw * 2:
            start_frame = max(0, (total_frames // 2) - (needed_raw // 2))
        else:
            start_frame = 0

        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
        raw_frames: List[tuple] = []
        raw_tracks_per_frame: List[List[Dict[str, Any]]] = []
        tableware_counts: List[int] = []
        track_hist: Dict[int, Dict[str, Any]] = {}

        idx = start_frame
        processed = 0
        while processed < max_annotated_frames:
            ok, frame = cap.read()
            if not ok or frame is None or frame.size == 0:
                break
            if (idx - start_frame) % stride == 0:
                ts = round(idx / fps, 2)
                if run_detection_roles:
                    tracks = tracker.update(frame)
                    people, tableware = tracker.separate_tracks(tracks)
                else:
                    people, tableware = [], []
                tableware_counts.append(len(tableware))

                for trk in people:
                    tid = int(trk.get("track_id", -1))
                    if tid < 0:
                        continue
                    bbox = trk.get("bbox", [0, 0, 0, 0])
                    cx, cy = trk.get("center", ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0))
                    hist = track_hist.setdefault(
                        tid,
                        {"observations": 0, "centers": [], "displacements": [], "mean_norm_displacement": 0.0, "spatial_span_norm": 0.0},
                    )
                    hist["observations"] += 1
                    if hist["centers"]:
                        px, py = hist["centers"][-1]
                        hist["displacements"].append(float(np.hypot(cx - px, cy - py)) / diag)
                        hist["mean_norm_displacement"] = float(np.mean(hist["displacements"]))
                    hist["centers"].append((float(cx), float(cy)))
                    xs = [c[0] for c in hist["centers"]]
                    ys = [c[1] for c in hist["centers"]]
                    hist["spatial_span_norm"] = float(np.hypot(max(xs) - min(xs), max(ys) - min(ys))) / diag

                raw_frames.append((idx, ts, frame, people, tableware))
                raw_tracks_per_frame.append(people)
                processed += 1
            idx += 1

        # Temporal Role Aggregation across tracked clip
        aggregator = TrackRoleAggregator(
            min_observations=role_clf.track_min_observations,
            min_confidence=role_clf.track_min_confidence,
            min_margin=role_clf.track_min_margin,
        )
        seen_tids = set()
        for f_idx, ts, frame, people, tableware in raw_frames:
            for trk in people:
                tid = int(trk.get("track_id", -1))
                if tid < 0:
                    continue
                seen_tids.add(tid)
                ctx = {**track_hist[tid], "tableware_tracks": tableware, "frame_diag": diag}
                obs = role_clf.classify_person_crop(frame, trk, ctx, f_idx, ts)
                aggregator.update(
                    tid,
                    obs.probs,
                    quality=obs.quality_score,
                    det_confidence=obs.det_confidence,
                )

        raw_to_display_id = {tid: idx_d + 1 for idx_d, tid in enumerate(sorted(seen_tids))}
        track_roles = {
            tid: aggregator.summarize(tid, raw_track_id=raw_to_display_id[tid])
            for tid in sorted(seen_tids)
        }
        role_counts = {
            PersonRole.CUSTOMER: sum(1 for s in track_roles.values() if s.final_role == PersonRole.CUSTOMER),
            PersonRole.WAITER: sum(1 for s in track_roles.values() if s.final_role == PersonRole.WAITER),
            PersonRole.MANAGER: sum(1 for s in track_roles.values() if s.final_role == PersonRole.MANAGER),
            PersonRole.UNKNOWN: sum(1 for s in track_roles.values() if s.final_role == PersonRole.UNKNOWN),
        }

        elapsed_track = max(1e-4, time.perf_counter() - t0)
        eff_fps = round(len(raw_frames) / elapsed_track, 2)

        saved_video = None
        if out_video_path and raw_frames:
            os.makedirs(os.path.dirname(out_video_path) or ".", exist_ok=True)
            out_fps = max(8.0, min(25.0, fps / stride))
            writer = cv2.VideoWriter(
                out_video_path,
                cv2.VideoWriter_fourcc(*"mp4v"),
                out_fps,
                (w, h),
            )
            try:
                role_draw_priority = {
                    PersonRole.UNKNOWN: 0,
                    PersonRole.CUSTOMER: 1,
                    PersonRole.WAITER: 2,
                    PersonRole.MANAGER: 3,
                }
                for f_idx, ts, frame, people, _tw in raw_frames:
                    annotated, banner_h = _draw_annotated_hud(
                        frame,
                        video_id=video_id,
                        scene_label=scene_label,
                        scene_conf=scene_conf,
                        occ_label=occ_label,
                        counts=role_counts,
                        device_label=device_label,
                        fps_val=eff_fps,
                    )
                    placed_rects: List[Tuple[int, int, int, int]] = []
                    # Draw UNKNOWN boxes first so bright CUSTOMER & WAITER boxes/labels sit cleanly on top
                    sorted_people = sorted(
                        people,
                        key=lambda t: role_draw_priority.get(
                            track_roles.get(int(t.get("track_id", -1))).final_role
                            if track_roles.get(int(t.get("track_id", -1)))
                            else PersonRole.UNKNOWN,
                            0,
                        ),
                    )
                    # Pass 1: Draw all bounding boxes first (UNKNOWN underneath, roles on top)
                    for trk in sorted_people:
                        tid = int(trk.get("track_id", -1))
                        bbox = [int(round(v)) for v in trk.get("bbox", [0, 0, 0, 0])]
                        summary = track_roles.get(tid)
                        disp_id = raw_to_display_id.get(tid, tid)
                        role_lbl = summary.final_role if summary else PersonRole.UNKNOWN
                        role_conf = summary.confidence if summary else float(trk.get("confidence", 0.0))
                        _draw_compact_role_badge(
                            annotated,
                            bbox=bbox,
                            display_id=disp_id,
                            role_lbl=role_lbl,
                            role_conf=role_conf,
                            min_y=banner_h + 4,
                            placed_rects=placed_rects,
                            draw_box=True,
                            draw_label=False,
                        )
                    # Pass 2: Draw all label pills on top of boxes (Customers & Waiters prioritized)
                    for trk in reversed(sorted_people):
                        tid = int(trk.get("track_id", -1))
                        bbox = [int(round(v)) for v in trk.get("bbox", [0, 0, 0, 0])]
                        summary = track_roles.get(tid)
                        disp_id = raw_to_display_id.get(tid, tid)
                        role_lbl = summary.final_role if summary else PersonRole.UNKNOWN
                        role_conf = summary.confidence if summary else float(trk.get("confidence", 0.0))
                        _draw_compact_role_badge(
                            annotated,
                            bbox=bbox,
                            display_id=disp_id,
                            role_lbl=role_lbl,
                            role_conf=role_conf,
                            min_y=banner_h + 4,
                            placed_rects=placed_rects,
                            draw_box=False,
                            draw_label=True,
                        )
                    writer.write(annotated)
                saved_video = out_video_path
            finally:
                writer.release()

        return {
            "processed_frames": len(raw_frames),
            "segment_start_frame": start_frame,
            "processing_fps": eff_fps,
            "inference_time_sec": round(elapsed_track, 3),
            "unique_person_tracks": len(track_roles),
            "customer_count": role_counts[PersonRole.CUSTOMER],
            "waiter_count": role_counts[PersonRole.WAITER],
            "manager_count": role_counts[PersonRole.MANAGER],
            "unknown_count": role_counts[PersonRole.UNKNOWN],
            "tableware_mean_count": round(float(np.mean(tableware_counts)) if tableware_counts else 0.0, 2),
            "mean_track_consistency": round(
                float(np.mean([s.role_consistency for s in track_roles.values()])) if track_roles else 0.0,
                4,
            ),
            "annotated_video_path": saved_video,
            "track_summaries": [
                {
                    "track_id": s.track_id,
                    "final_role": s.final_role,
                    "confidence": s.confidence,
                    "det_confidence": s.det_confidence,
                    "margin": s.margin,
                    "observations": s.observations,
                    "role_consistency": s.role_consistency,
                    "raw_switches": s.raw_switches,
                    "uncertainty_reason": s.uncertainty_reason,
                }
                for s in track_roles.values()
            ],
        }
    finally:
        cap.release()


def run_batch_evaluation(
    manifest_path: str = "dataset/manifests/videos.json",
    output_dir: str = "evaluation/results",
    yolo_weights: str = "data/models/yolov8n.pt",
    scene_checkpoint: Optional[str] = None,
    role_checkpoint: Optional[str] = None,
    sample_interval_sec: float = 2.0,
    imgsz: int = 640,
    conf_threshold: float = 0.20,
    max_annotated_frames: int = 60,
    annotate_stride: int = 1,
    skip_annotated_video: bool = False,
    bypass_scene_gate: bool = False,
) -> Dict[str, Any]:
    """Run full sequential Phase 1 batch evaluation across manifest videos."""
    if not os.path.exists(manifest_path):
        raise FileNotFoundError(f"Manifest file not found: {manifest_path}")

    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    os.makedirs(output_dir, exist_ok=True)
    per_video_dir = os.path.join(output_dir, "per_video")
    annot_dir = os.path.join(output_dir, "annotated_videos")
    os.makedirs(per_video_dir, exist_ok=True)
    if not skip_annotated_video:
        os.makedirs(annot_dir, exist_ok=True)

    hw = _hardware_summary()
    scene_clf = SceneClassifier(
        checkpoint_path=scene_checkpoint,
        sample_interval_sec=sample_interval_sec,
    )
    role_clf = RoleClassifier(
        checkpoint_path=role_checkpoint,
        yolo_model_path=yolo_weights,
    )
    occ_clf = OccupancyClassifier(
        model_path=yolo_weights,
        conf_threshold=conf_threshold,
        sample_interval_sec=sample_interval_sec,
        imgsz=imgsz,
        role_classifier_fn=role_clf.as_occupancy_role_fn(),
    )
    tracker = ByteTracker(
        model_path=yolo_weights,
        conf_threshold=conf_threshold,
        imgsz=imgsz,
        include_tableware=True,
    )

    batch_start = time.perf_counter()
    results: List[Dict[str, Any]] = []

    scene_true: List[str] = []
    scene_pred: List[str] = []
    occ_true: List[str] = []
    occ_pred: List[str] = []
    all_labels_verified = True

    for entry in manifest.get("videos", []):
        vid = entry["video_id"]
        vpath = entry.get("file_path", "")
        gt = entry.get("ground_truth", {})
        gt_scene = gt.get("scene_category")
        gt_occ = gt.get("occupancy_category")
        is_verified = bool(gt.get("labels_verified", False))

        v_start = time.perf_counter()
        record: Dict[str, Any] = {
            "video_id": vid,
            "file_path": vpath,
            "split": entry.get("recommended_split", "unassigned"),
            "ground_truth_scene": gt_scene,
            "ground_truth_occupancy": gt_occ,
            "labels_verified": is_verified,
            "status": "PENDING",
            "error": None,
            "hardware": hw["device_used"],
        }

        try:
            meta = _probe_video_metadata(vpath)
            record["metadata"] = meta

            # Step 1: Scene Classification
            scene_res = scene_clf.classify_video(vpath)
            record["scene_classification"] = scene_res.to_dict(include_frames=False)
            pred_scene = scene_res.label
            if gt_scene in (SceneLabel.RESTAURANT, SceneLabel.NON_RESTAURANT):
                scene_true.append(gt_scene)
                scene_pred.append(pred_scene)
                if not is_verified:
                    all_labels_verified = False

            # Step 2: Occupancy Classification
            if pred_scene == SceneLabel.RESTAURANT or bypass_scene_gate:
                occ_res = occ_clf.classify_video(
                    vpath,
                    scene_result=None if bypass_scene_gate else scene_res,
                )
                pred_occ = occ_res.label
                record["occupancy_classification"] = occ_res.to_dict(include_frames=False)
                if gt_scene == SceneLabel.RESTAURANT and gt_occ in (OccupancyLabel.EMPTY, OccupancyLabel.NON_EMPTY):
                    occ_true.append(gt_occ)
                    occ_pred.append(pred_occ)
            else:
                pred_occ = OccupancyLabel.NOT_APPLICABLE if pred_scene == SceneLabel.NON_RESTAURANT else OccupancyLabel.UNCERTAIN
                record["occupancy_classification"] = {
                    "label": pred_occ,
                    "skipped_reason": f"Scene gate stayed {pred_scene} (strict hierarchy).",
                }

            # Step 3/4: Role Tracking & Annotated MP4 Export
            run_det = (pred_occ == OccupancyLabel.NON_EMPTY) or bypass_scene_gate
            out_mp4 = None if skip_annotated_video else os.path.join(annot_dir, f"{vid}_annotated.mp4")
            track_info = _run_tracking_and_annotate(
                video_id=vid,
                video_path=vpath,
                out_video_path=out_mp4,
                tracker=tracker,
                role_clf=role_clf,
                scene_label=pred_scene,
                scene_conf=scene_res.confidence,
                occ_label=pred_occ,
                run_detection_roles=run_det,
                max_annotated_frames=max_annotated_frames,
                sample_stride=annotate_stride,
                device_label=hw["device_used"],
            )
            record["tracking_and_roles"] = track_info
            record["scene_match_provisional"] = (pred_scene == gt_scene) if gt_scene else None
            record["occupancy_match_provisional"] = (
                (pred_occ == gt_occ) if gt_occ in (OccupancyLabel.EMPTY, OccupancyLabel.NON_EMPTY) else None
            )
            record["status"] = "COMPLETED"
            record["total_processing_time_sec"] = round(time.perf_counter() - v_start, 3)

        except FileNotFoundError as exc:
            record["status"] = "MISSING_FILE"
            record["error"] = str(exc)
            record["total_processing_time_sec"] = round(time.perf_counter() - v_start, 3)
        except Exception as exc:
            record["status"] = "FAILED"
            record["error"] = str(exc)
            record["total_processing_time_sec"] = round(time.perf_counter() - v_start, 3)

        results.append(record)
        with open(os.path.join(per_video_dir, f"{vid}.json"), "w", encoding="utf-8") as vf:
            json.dump(record, vf, indent=2)

        scene_str = record.get("scene_classification", {}).get("label", "-")
        occ_str = record.get("occupancy_classification", {}).get("label", "-")
        tr = record.get("tracking_and_roles", {})
        print(
            f"{vid:24s} | {record['status']:12s} | Scene={scene_str:14s} | Occ={occ_str:14s} | "
            f"C={tr.get('customer_count', 0):2d} W={tr.get('waiter_count', 0):2d} "
            f"M={tr.get('manager_count', 0):2d} U={tr.get('unknown_count', 0):2d} | "
            f"{record['total_processing_time_sec']:.2f}s"
        )

    # Metrics summary (honestly flagged provisional vs verified)
    scene_metrics = (
        compute_classification_metrics(
            scene_true,
            scene_pred,
            labels=[SceneLabel.RESTAURANT, SceneLabel.NON_RESTAURANT, SceneLabel.UNCERTAIN],
            unknown_label=SceneLabel.UNCERTAIN,
            labels_verified=all_labels_verified and len(scene_true) > 0,
        )
        if scene_true
        else {}
    )
    occ_metrics = (
        compute_classification_metrics(
            occ_true,
            occ_pred,
            labels=[OccupancyLabel.EMPTY, OccupancyLabel.NON_EMPTY, OccupancyLabel.UNCERTAIN, OccupancyLabel.NOT_APPLICABLE],
            unknown_label=OccupancyLabel.UNCERTAIN,
            labels_verified=all_labels_verified and len(occ_true) > 0,
        )
        if occ_true
        else {}
    )

    combined = {
        "batch_version": "1.0",
        "manifest_path": manifest_path,
        "hardware": hw,
        "strict_scene_gate": not bypass_scene_gate,
        "imgsz": imgsz,
        "conf_threshold": conf_threshold,
        "total_manifest_entries": len(results),
        "completed_videos": sum(1 for r in results if r["status"] == "COMPLETED"),
        "missing_videos": sum(1 for r in results if r["status"] == "MISSING_FILE"),
        "failed_videos": sum(1 for r in results if r["status"] == "FAILED"),
        "total_batch_time_sec": round(time.perf_counter() - batch_start, 2),
        "scene_metrics": scene_metrics,
        "occupancy_metrics": occ_metrics,
        "videos": results,
    }

    with open(os.path.join(output_dir, "batch_summary.json"), "w", encoding="utf-8") as bf:
        json.dump(combined, bf, indent=2)

    csv_path = os.path.join(output_dir, "batch_summary.csv")
    csv_cols = [
        "video_id",
        "status",
        "split",
        "labels_verified",
        "ground_truth_scene",
        "pred_scene",
        "scene_confidence",
        "ground_truth_occupancy",
        "pred_occupancy",
        "unique_person_tracks",
        "customer_count",
        "waiter_count",
        "manager_count",
        "unknown_count",
        "processing_fps",
        "total_processing_time_sec",
        "annotated_video_path",
        "error",
    ]
    with open(csv_path, "w", newline="", encoding="utf-8") as cf:
        writer = csv.DictWriter(cf, fieldnames=csv_cols)
        writer.writeheader()
        for r in results:
            sc = r.get("scene_classification", {})
            oc = r.get("occupancy_classification", {})
            tr = r.get("tracking_and_roles", {})
            writer.writerow({
                "video_id": r["video_id"],
                "status": r["status"],
                "split": r["split"],
                "labels_verified": r["labels_verified"],
                "ground_truth_scene": r["ground_truth_scene"],
                "pred_scene": sc.get("label", ""),
                "scene_confidence": sc.get("confidence", ""),
                "ground_truth_occupancy": r["ground_truth_occupancy"],
                "pred_occupancy": oc.get("label", ""),
                "unique_person_tracks": tr.get("unique_person_tracks", 0),
                "customer_count": tr.get("customer_count", 0),
                "waiter_count": tr.get("waiter_count", 0),
                "manager_count": tr.get("manager_count", 0),
                "unknown_count": tr.get("unknown_count", 0),
                "processing_fps": tr.get("processing_fps", 0.0),
                "total_processing_time_sec": r["total_processing_time_sec"],
                "annotated_video_path": tr.get("annotated_video_path", ""),
                "error": r.get("error") or "",
            })

    return combined


def main():
    parser = argparse.ArgumentParser(description="DineSight AI Phase G - Multi-Video Batch Evaluator")
    parser.add_argument("--manifest", default="dataset/manifests/videos.json")
    parser.add_argument("--output", default="evaluation/results")
    parser.add_argument("--yolo-weights", default="data/models/yolov8n.pt")
    parser.add_argument("--scene-checkpoint", default=None)
    parser.add_argument("--role-checkpoint", default=None)
    parser.add_argument("--interval", type=float, default=2.0)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--conf", type=float, default=0.20)
    parser.add_argument("--max-annotated-frames", type=int, default=60)
    parser.add_argument("--annotate-stride", type=int, default=1)
    parser.add_argument("--skip-annotated-video", action="store_true")
    parser.add_argument("--bypass-scene-gate", action="store_true", help="Evaluate occupancy/roles on all clips even if Step 1 zero-shot scene returns NON_RESTAURANT")
    args = parser.parse_args()

    summary = run_batch_evaluation(
        manifest_path=args.manifest,
        output_dir=args.output,
        yolo_weights=args.yolo_weights,
        scene_checkpoint=args.scene_checkpoint,
        role_checkpoint=args.role_checkpoint,
        sample_interval_sec=args.interval,
        imgsz=args.imgsz,
        conf_threshold=args.conf,
        max_annotated_frames=args.max_annotated_frames,
        annotate_stride=args.annotate_stride,
        skip_annotated_video=args.skip_annotated_video,
        bypass_scene_gate=args.bypass_scene_gate,
    )
    print(
        f"\n[BatchSummary] Completed={summary['completed_videos']}/{summary['total_manifest_entries']} "
        f"| Missing={summary['missing_videos']} | Failed={summary['failed_videos']} "
        f"| Time={summary['total_batch_time_sec']:.2f}s | Device={summary['hardware']['device_used']}"
    )


if __name__ == "__main__":
    main()
