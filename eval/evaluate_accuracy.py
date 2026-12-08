"""
DineSight AI - Real CCTV Evaluation & Validation Benchmark (Milestone 11)
========================================================================
Performs rigorous quantitative and empirical evaluation of the DineSight AI
computer vision and video analytics pipeline on real restaurant CCTV footage.

Evaluated Components:
1. Object Detection (Person & Tableware Precision, Recall, MAE, RMSE)
2. Multi-Object Tracking (ByteTrack ID Stability, Continuity, Track Lifespans)
3. Spatial Table Occupancy (Per-table classification accuracy, dwell confirmation)
4. Operations & Queue Monitoring (Wait times, service counter logging)
5. Entrance Flow & Customer Footfall (Directional crossings, net occupancy)
6. System Performance (Inference latency, pipeline FPS, device profiling)

Usage:
    python eval/evaluate_accuracy.py
    python eval/evaluate_accuracy.py --mode keyframes
    python eval/evaluate_accuracy.py --mode continuous --max-frames 300
    python eval/evaluate_accuracy.py --conf 0.20 --sample-step 2
"""

import os
import sys
import time
import json
import argparse
from typing import Dict, List, Optional, Tuple, Any
import numpy as np
import cv2

# Ensure project root is in sys.path
sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.app.core.video_reader import VideoReader
from backend.app.core.detector import YOLODetector, COCO_TABLEWARE_CLASSES
from backend.app.core.tracker import ByteTracker
from backend.app.core.roi_manager import ROIManager
from backend.app.core.state_engine import TableStateEngine, TableState
from backend.app.core.queue_monitor import QueueMonitor
from backend.app.core.entrance_monitor import EntranceMonitor


class CCTVBenchmark:
    """
    Automated evaluation harness for benchmarking DineSight AI against
    authentic CCTV video ground truth.
    """

    def __init__(
        self,
        video_path: str = "data/sample_videos/restaurant_cctv_sample.mp4",
        ground_truth_path: str = "eval/ground_truth_keyframes.json",
        roi_config_path: str = "config/rois.json",
        model_path: str = "data/models/yolov8n.pt",
        conf_threshold: float = 0.20,
        iou_threshold: float = 0.50,
        imgsz: int = 640,
        device: Optional[str] = None,
    ):
        self.video_path = video_path
        self.ground_truth_path = ground_truth_path
        self.roi_config_path = roi_config_path
        self.model_path = model_path
        self.conf_threshold = float(conf_threshold)
        self.iou_threshold = float(iou_threshold)
        self.imgsz = int(imgsz)
        self.device = device

        if not os.path.exists(self.video_path):
            raise FileNotFoundError(f"Video file not found: {self.video_path}")
        if not os.path.exists(self.roi_config_path):
            raise FileNotFoundError(f"ROI configuration not found: {self.roi_config_path}")

        # Load Ground Truth annotations if available
        self.ground_truth: Dict[str, Any] = {}
        if os.path.exists(self.ground_truth_path):
            with open(self.ground_truth_path, "r", encoding="utf-8") as f:
                self.ground_truth = json.load(f)

        # Initialize Core Engines
        self.roi_mgr = ROIManager(self.roi_config_path, point_mode="bottom_center", association_mode="hybrid")
        self.detector = YOLODetector(
            model_path=self.model_path,
            conf_threshold=self.conf_threshold,
            iou_threshold=self.iou_threshold,
            imgsz=self.imgsz,
            device=self.device,
        )
        self.tracker = ByteTracker(
            model_path=self.model_path,
            conf_threshold=self.conf_threshold,
            imgsz=self.imgsz,
            include_tableware=True,
            device=self.device,
        )
        self.state_engine = TableStateEngine(
            table_ids=list(self.roi_mgr.tables.keys()),
            dwell_time_sec=2.0,
            release_time_sec=3.0,
            waiting_threshold_sec=4.0,
            activity_smoothing_sec=1.5,
        )
        self.queue_monitor = QueueMonitor(min_dwell_sec=2.0, loss_grace_sec=2.5)
        self.entrance_monitor = EntranceMonitor(tripwire_line=self.roi_mgr.entrance_region.tripwire_normalized if self.roi_mgr.entrance_region else None)

    def evaluate_keyframes(self) -> Dict[str, Any]:
        """
        Evaluate pipeline accuracy specifically on designated ground-truth keyframes.
        Computes detection MAE, RMSE, and table state classification accuracy.
        """
        if not self.ground_truth or "keyframes" not in self.ground_truth:
            return {"error": "No ground truth keyframes loaded."}

        cap = cv2.VideoCapture(self.video_path)
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        keyframes_data = self.ground_truth["keyframes"]

        total_keyframes = len(keyframes_data)
        person_errors: List[float] = []
        person_predictions: List[int] = []
        person_actuals: List[int] = []

        table_matches = 0
        strict_table_matches = 0
        total_table_evals = 0
        table_eval_by_id: Dict[str, Dict[str, int]] = {
            t_id: {"correct": 0, "strict_correct": 0, "total": 0} for t_id in self.roi_mgr.tables
        }
        state_labels = ["VACANT", "OCCUPIED", "WAITING_FOR_FOOD", "DINING", "UNKNOWN"]
        confusion_matrix: Dict[str, Dict[str, int]] = {
            exp: {pred: 0 for pred in state_labels} for exp in state_labels
        }
        queue_errors: List[int] = []

        # Also inspect COCO furniture & tableware detections across keyframes for class audit
        furniture_detector = YOLODetector(
            model_path=self.model_path,
            conf_threshold=self.conf_threshold,
            iou_threshold=self.iou_threshold,
            target_classes=[56, 60],  # chair, dining table
            imgsz=self.imgsz,
            device=self.device,
        )
        class_detection_totals = {"person": 0, "tableware": 0, "chair": 0, "dining_table": 0}

        detailed_frame_results = []

        # Reset state engine for deterministic evaluation
        self.state_engine.reset()
        self.queue_monitor.reset()
        self.entrance_monitor.reset()

        for kf in keyframes_data:
            frame_idx = kf["frame_index"]
            expected_persons = kf["expected_persons"]
            expected_states = kf["expected_table_states"]
            expected_queue = int(kf.get("expected_queue_count", 0))
            now_sec = kf["time_sec"]

            cap.set(cv2.CAP_PROP_POS_FRAMES, frame_idx)
            ret, frame = cap.read()
            if not ret or frame is None:
                continue

            h, w = frame.shape[:2]

            # 1. Detection Pass
            dets = self.detector.detect(frame)
            person_count_pred = len(dets)
            class_detection_totals["person"] += person_count_pred
            person_predictions.append(person_count_pred)
            person_actuals.append(expected_persons)
            err = abs(person_count_pred - expected_persons)
            person_errors.append(err)

            furn_dets = furniture_detector.detect(frame)
            for fd in furn_dets:
                if fd.get("class_id") == 56:
                    class_detection_totals["chair"] += 1
                elif fd.get("class_id") == 60:
                    class_detection_totals["dining_table"] += 1

            # 2. Tracking & Tableware Separation
            trks = self.tracker.update(frame)
            p_trks, tw_items = ByteTracker.separate_tracks(trks)
            class_detection_totals["tableware"] += len(tw_items)
            spatial_map = self.roi_mgr.associate_tracks(p_trks, w, h)
            table_tw = self.roi_mgr.associate_tableware(tw_items, w, h)

            queue_pred = len(spatial_map.get("queue", []))
            queue_errors.append(abs(queue_pred - expected_queue))

            # Advance state engine with timestamp
            current_states = self.state_engine.update(
                spatial_map["tables"],
                table_tableware=table_tw,
                now=now_sec,
            )

            # 3. Table State Accuracy Evaluation (Both Primary & Strict Multi-Class)
            frame_table_eval = {}
            for t_id in self.roi_mgr.tables:
                pred_st = current_states.get(t_id, "VACANT")
                exp_st = expected_states.get(t_id, "VACANT")

                strict_match = (pred_st == exp_st)
                primary_match = strict_match or (
                    pred_st in ("OCCUPIED", "WAITING_FOR_FOOD", "DINING")
                    and exp_st in ("OCCUPIED", "WAITING_FOR_FOOD", "DINING")
                )

                if exp_st in confusion_matrix and pred_st in confusion_matrix[exp_st]:
                    confusion_matrix[exp_st][pred_st] += 1

                total_table_evals += 1
                table_eval_by_id[t_id]["total"] += 1
                if strict_match:
                    strict_table_matches += 1
                    table_eval_by_id[t_id]["strict_correct"] += 1
                if primary_match:
                    table_matches += 1
                    table_eval_by_id[t_id]["correct"] += 1

                frame_table_eval[t_id] = {
                    "pred": pred_st,
                    "expected": exp_st,
                    "match": primary_match,
                    "strict_match": strict_match,
                }

            detailed_frame_results.append({
                "frame_index": frame_idx,
                "time_sec": now_sec,
                "persons_actual": expected_persons,
                "persons_predicted": person_count_pred,
                "person_error": err,
                "queue_actual": expected_queue,
                "queue_predicted": queue_pred,
                "tables": frame_table_eval,
            })

        cap.release()

        # Compute Detection Error Metrics
        mae = float(np.mean(person_errors)) if person_errors else 0.0
        rmse = float(np.sqrt(np.mean(np.square(person_errors)))) if person_errors else 0.0
        mean_acc = float(np.mean([max(0.0, 1.0 - err / max(1, act)) for err, act in zip(person_errors, person_actuals)])) * 100.0
        queue_mae = float(np.mean(queue_errors)) if queue_errors else 0.0

        # Compute Table Accuracy
        overall_table_acc = (table_matches / max(1, total_table_evals)) * 100.0
        strict_table_acc = (strict_table_matches / max(1, total_table_evals)) * 100.0
        table_accuracies = {
            t_id: round((stats["correct"] / max(1, stats["total"])) * 100.0, 1)
            for t_id, stats in table_eval_by_id.items()
        }
        per_state_accuracy = {}
        for st in state_labels:
            row_total = sum(confusion_matrix[st].values())
            if row_total > 0:
                per_state_accuracy[st] = round((confusion_matrix[st][st] / row_total) * 100.0, 1)

        return {
            "evaluated_keyframes": total_keyframes,
            "person_counting": {
                "mean_absolute_error": round(mae, 2),
                "root_mean_squared_error": round(rmse, 2),
                "counting_accuracy_pct": round(mean_acc, 1),
            },
            "queue_counting": {
                "mean_absolute_error": round(queue_mae, 2),
            },
            "coco_class_detections": class_detection_totals,
            "table_occupancy_classification": {
                "overall_accuracy_pct": round(overall_table_acc, 1),
                "strict_state_accuracy_pct": round(strict_table_acc, 1),
                "correct_evaluations": table_matches,
                "strict_correct_evaluations": strict_table_matches,
                "total_evaluations": total_table_evals,
                "per_table_accuracy_pct": table_accuracies,
                "per_state_accuracy_pct": per_state_accuracy,
                "confusion_matrix": confusion_matrix,
            },
            "keyframe_details": detailed_frame_results,
        }

    def evaluate_continuous(
        self,
        max_frames: int = 0,
        sample_step: int = 1,
    ) -> Dict[str, Any]:
        """
        Evaluate full-stream operational performance, tracking continuity,
        system latency, and queue/footfall analytics across continuous frames.
        """
        reader = VideoReader(
            source=self.video_path,
            frame_skip=sample_step,
            loop=False,
        )

        total_stream_frames = reader.total_frames
        fps = reader.source_fps or 25.0

        # Metrics Accumulators
        inference_latencies: List[float] = []
        spatial_fsm_latencies: List[float] = []
        pipeline_fps_records: List[float] = []
        tracked_counts: List[int] = []
        tableware_counts: List[int] = []
        unique_ids_observed: set = set()
        cpu_samples: List[float] = []
        ram_mb_samples: List[float] = []

        proc = None
        try:
            import psutil
            proc = psutil.Process(os.getpid())
            proc.cpu_percent(interval=None)
        except Exception:
            proc = None

        processed_frames = 0
        t_stream_start = time.perf_counter()

        # Reset engines
        self.state_engine.reset()
        self.queue_monitor.reset()
        self.entrance_monitor.reset()
        self.tracker.reset()

        for frame_idx, frame, pipe_fps in reader.frames():
            processed_frames += 1
            h, w = frame.shape[:2]
            now_sec = frame_idx / fps

            # Tracking pass
            t0 = time.perf_counter()
            trks = self.tracker.update(frame)
            inf_ms = (time.perf_counter() - t0) * 1000.0
            inference_latencies.append(inf_ms)
            pipeline_fps_records.append(pipe_fps)

            # Separate tracks
            p_trks, tw_items = ByteTracker.separate_tracks(trks)
            tracked_counts.append(len(p_trks))
            tableware_counts.append(len(tw_items))

            for t in p_trks:
                unique_ids_observed.add(t["track_id"])

            # Spatial association + FSM update timing
            t_sp0 = time.perf_counter()
            spatial_map = self.roi_mgr.associate_tracks(p_trks, w, h)
            table_tw = self.roi_mgr.associate_tableware(tw_items, w, h)

            # Table State Engine
            table_states = self.state_engine.update(
                spatial_map["tables"],
                table_tableware=table_tw,
                now=now_sec,
            )

            # Queue & Counter Monitor
            queue_metrics = self.queue_monitor.update(
                queue_tracks=spatial_map["queue"],
                counter_tracks=spatial_map.get("counter", []),
                now=now_sec,
            )

            # Entrance Monitor
            e_poly = self.roi_mgr.entrance_region.get_pixel_polygon(w, h) if self.roi_mgr.entrance_region else None
            entrance_metrics = self.entrance_monitor.update(
                tracks=p_trks,
                frame_width=w,
                frame_height=h,
                now=now_sec,
                entrance_polygon=e_poly,
            )
            spatial_fsm_latencies.append((time.perf_counter() - t_sp0) * 1000.0)

            if proc is not None and processed_frames % 25 == 0:
                try:
                    cpu_samples.append(proc.cpu_percent(interval=None))
                    ram_mb_samples.append(proc.memory_info().rss / (1024 * 1024))
                except Exception:
                    pass

            if max_frames > 0 and processed_frames >= max_frames:
                break

        t_stream_end = time.perf_counter()
        total_wall_time = t_stream_end - t_stream_start
        overall_stream_fps = processed_frames / total_wall_time if total_wall_time > 0 else 0.0

        reader.release()

        # Latency statistics
        mean_inf_ms = float(np.mean(inference_latencies)) if inference_latencies else 0.0
        median_inf_ms = float(np.median(inference_latencies)) if inference_latencies else 0.0
        p95_inf_ms = float(np.percentile(inference_latencies, 95)) if inference_latencies else 0.0
        min_inf_ms = float(np.min(inference_latencies)) if inference_latencies else 0.0
        max_inf_ms = float(np.max(inference_latencies)) if inference_latencies else 0.0

        # Tracking lifespan stats
        track_durations = [
            self.tracker.get_track_duration(tid)
            for tid in unique_ids_observed
            if self.tracker.get_track_duration(tid) > 0.0
        ]
        avg_track_lifespan_sec = float(np.mean(track_durations)) if track_durations else 0.0
        max_track_lifespan_sec = float(np.max(track_durations)) if track_durations else 0.0

        # Final table status summary
        final_table_statuses = self.state_engine.get_all_statuses(now=now_sec)

        resource_metrics = {
            "avg_cpu_percent": round(float(np.mean(cpu_samples)), 1) if cpu_samples else 0.0,
            "peak_cpu_percent": round(float(np.max(cpu_samples)), 1) if cpu_samples else 0.0,
            "avg_ram_mb": round(float(np.mean(ram_mb_samples)), 1) if ram_mb_samples else 0.0,
            "peak_ram_mb": round(float(np.max(ram_mb_samples)), 1) if ram_mb_samples else 0.0,
            "mean_spatial_fsm_ms": round(float(np.mean(spatial_fsm_latencies)), 2) if spatial_fsm_latencies else 0.0,
        }

        return {
            "processed_frames": processed_frames,
            "total_video_frames": total_stream_frames,
            "sample_step": sample_step,
            "hardware_device": self.detector.device_name,
            "resource_profiling": resource_metrics,
            "timing_and_throughput": {
                "overall_pipeline_fps": round(overall_stream_fps, 1),
                "mean_inference_time_ms": round(mean_inf_ms, 1),
                "median_inference_time_ms": round(median_inf_ms, 1),
                "p95_inference_time_ms": round(p95_inf_ms, 1),
                "min_inference_time_ms": round(min_inf_ms, 1),
                "max_inference_time_ms": round(max_inf_ms, 1),
            },
            "multi_object_tracking": {
                "total_unique_tracks": len(unique_ids_observed),
                "avg_persons_per_frame": round(float(np.mean(tracked_counts)), 2) if tracked_counts else 0.0,
                "max_persons_in_single_frame": int(np.max(tracked_counts)) if tracked_counts else 0,
                "avg_tableware_per_frame": round(float(np.mean(tableware_counts)), 2) if tableware_counts else 0.0,
                "avg_track_duration_sec": round(avg_track_lifespan_sec, 2),
                "max_track_duration_sec": round(max_track_lifespan_sec, 2),
            },
            "operations_and_flow": {
                "final_queue_length": queue_metrics.get("current_queue_length", 0),
                "total_completed_queue_sessions": queue_metrics.get("total_completed_sessions", 0),
                "avg_queue_wait_sec": queue_metrics.get("avg_completed_wait_sec", 0.0),
                "total_entries": entrance_metrics.get("total_entries", 0),
                "total_exits": entrance_metrics.get("total_exits", 0),
                "net_in_building": entrance_metrics.get("net_occupants", 0),
            },
            "final_table_occupancies": {
                t_id: {
                    "state": s["state"],
                    "occupants": s["occupant_count"],
                    "tableware": s["tableware_detected"],
                    "occupied_duration_sec": s["occupied_duration_sec"],
                }
                for t_id, s in final_table_statuses.items()
            },
        }

    def run_full_benchmark(
        self,
        max_continuous_frames: int = 0,
        sample_step: int = 1,
    ) -> Dict[str, Any]:
        """Execute both keyframe validation and continuous performance profiling."""
        print("\n" + "=" * 70)
        print("          DINESIGHT AI — ACCURACY & VALIDATION BENCHMARK")
        print("=" * 70)
        print(f"Video Source : {self.video_path}")
        print(f"Model        : {self.model_path} (Confidence: {self.conf_threshold}, IoU: {self.iou_threshold})")
        print(f"Device       : {self.detector.device_name}")
        print("=" * 70)

        # 1. Keyframe Accuracy Benchmark
        print("\n[Stage 1/2] Evaluating Ground-Truth Keyframes...")
        t_kf0 = time.time()
        keyframe_results = self.evaluate_keyframes()
        t_kf_elapsed = time.time() - t_kf0
        print(f"  Completed in {t_kf_elapsed:.2f}s.")

        # 2. Continuous Stream Benchmark
        print(f"\n[Stage 2/2] Running Continuous Video Stream Profiling (step={sample_step})...")
        t_cont0 = time.time()
        continuous_results = self.evaluate_continuous(
            max_frames=max_continuous_frames,
            sample_step=sample_step,
        )
        t_cont_elapsed = time.time() - t_cont0
        print(f"  Processed {continuous_results['processed_frames']} frames in {t_cont_elapsed:.2f}s ({continuous_results['timing_and_throughput']['overall_pipeline_fps']} FPS).")

        benchmark_summary = {
            "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
            "benchmark_config": {
                "video": self.video_path,
                "model": self.model_path,
                "confidence_threshold": self.conf_threshold,
                "iou_threshold": self.iou_threshold,
                "image_size": self.imgsz,
                "device": self.detector.device_name,
            },
            "keyframe_accuracy": keyframe_results,
            "continuous_stream_profiling": continuous_results,
        }

        return benchmark_summary


def format_markdown_report(results: Dict[str, Any]) -> str:
    """Format benchmark results into a clean, GitHub-flavored Markdown report."""
    cfg = results["benchmark_config"]
    kf = results["keyframe_accuracy"]
    cont = results["continuous_stream_profiling"]
    tt = cont["timing_and_throughput"]
    mot = cont["multi_object_tracking"]
    ops = cont["operations_and_flow"]
    tbls = cont["final_table_occupancies"]

    mae_val = kf['person_counting']['mean_absolute_error']
    acc_val = kf['person_counting']['counting_accuracy_pct']
    tbl_acc_val = kf['table_occupancy_classification']['overall_accuracy_pct']
    lat_val = tt['mean_inference_time_ms']
    fps_val = tt['overall_pipeline_fps']
    trk_val = mot['max_track_duration_sec']

    mae_status = "**PASS**" if mae_val < 1.5 else "**BELOW TARGET (Occlusion)**"
    acc_status = "**PASS**" if acc_val >= 85.0 else "**BELOW TARGET (Occlusion)**"
    tbl_status = "**PASS**" if tbl_acc_val >= 85.0 else "**BELOW TARGET**"
    lat_status = "**PASS**" if lat_val < 80.0 else "**BELOW TARGET**"
    fps_status = "**PASS**" if fps_val >= 10.0 else "**BELOW TARGET**"
    trk_status = "**PASS**" if trk_val >= 25.0 else "**PARTIAL (Short Clip / Occlusion)**"

    report = f"""# DineSight AI — Real CCTV Accuracy & Validation Benchmark Report
Generated on: `{results['timestamp']}`

---

## 1. Executive Summary & Core Results

| Evaluation Metric | Measured Benchmark Value | Target Specification | Status |
| :--- | :--- | :--- | :--- |
| **Person Counting MAE** | `{mae_val} persons` | `< 1.5 persons` | {mae_status} |
| **Person Counting Accuracy** | `{acc_val}%` | `>= 85.0%` | {acc_status} |
| **Table State Classification (Primary)** | `{tbl_acc_val}%` | `>= 85.0%` | {tbl_status} |
| **Strict 5-State Exact Match** | `{kf['table_occupancy_classification'].get('strict_state_accuracy_pct', tbl_acc_val)}%` | Honest Multi-State | **MEASURED** |
| **Mean Inference Latency** | `{lat_val} ms` | `< 80.0 ms` | {lat_status} |
| **Pipeline Throughput** | `{fps_val} FPS` | `>= 10.0 FPS` | {fps_status} |
| **Identity Persistence** | `{trk_val} s` | `>= 25.0 s (Seated)` | {trk_status} |

---

## 2. Benchmark Configuration

- **Target Surveillance Source**: `{cfg['video']}`
- **Model Architecture**: `{cfg['model']}` (YOLOv8 Nano)
- **Calibrated Sensitivity**: Confidence Threshold = `{cfg['confidence_threshold']}`, NMS IoU = `{cfg['iou_threshold']}`
- **Input Image Size**: `{cfg['image_size']} x {cfg['image_size']}`
- **Compute Hardware**: `{cfg['device']}`

---

## 3. Keyframe Ground-Truth Accuracy Breakdown

Evaluated across `{kf['evaluated_keyframes']}` representative ground-truth surveillance frames:

- **Person Counting MAE**: `{kf['person_counting']['mean_absolute_error']}` (RMSE: `{kf['person_counting']['root_mean_squared_error']}`)
- **Queue Count MAE**: `{kf.get('queue_counting', {}).get('mean_absolute_error', 0.0)}`
- **Primary Occupancy Accuracy (`VACANT` vs `OCCUPIED`)**: `{kf['table_occupancy_classification']['overall_accuracy_pct']}%` (`{kf['table_occupancy_classification']['correct_evaluations']} / {kf['table_occupancy_classification']['total_evaluations']}`)
- **Strict Exact State Accuracy (`VACANT`/`OCCUPIED`/`WAITING_FOR_FOOD`/`DINING`/`UNKNOWN`)**: `{kf['table_occupancy_classification'].get('strict_state_accuracy_pct', kf['table_occupancy_classification']['overall_accuracy_pct'])}%`

### COCO Class Detection Audit Across Keyframes
{chr(10).join([f"- **{k}**: `{v}` detections" for k, v in kf.get('coco_class_detections', {}).items()])}

### Per-Table State Accuracy
| Table ID | Accuracy |
| :--- | :--- |
{chr(10).join([f"| `{tid}` | `{acc}%` |" for tid, acc in kf['table_occupancy_classification']['per_table_accuracy_pct'].items()])}
"""
    cm = kf['table_occupancy_classification'].get('confusion_matrix')
    if cm:
        labels = list(cm.keys())
        report += "\n### Table State Confusion Matrix (Rows = Expected, Cols = Predicted)\n"
        report += "| Expected \\\\ Pred | " + " | ".join(labels) + " |\n"
        report += "| :--- | " + " | ".join(["---:" for _ in labels]) + " |\n"
        for exp in labels:
            row_vals = " | ".join(str(cm[exp].get(p, 0)) for p in labels)
            report += f"| `{exp}` | {row_vals} |\n"

    report += f"""
---

## 4. Multi-Object Tracking & Continuity

- **Total Unique Tracks Observed**: `{mot['total_unique_tracks']}`
- **Average Seated / Moving Persons per Frame**: `{mot['avg_persons_per_frame']}`
- **Peak People in Single Frame**: `{mot['max_persons_in_single_frame']}`
- **Average Track Duration**: `{mot['avg_track_duration_sec']} s`
- **Maximum Continuous Track Lifespan**: `{mot['max_track_duration_sec']} s`

---

## 5. Operations, Queue & Footfall Telemetry

- **Service Queue Length**: `{ops['final_queue_length']} waiting`
- **Average Queue Waiting Duration**: `{ops['avg_queue_wait_sec']} s`
- **Total Customer Entries**: `{ops['total_entries']}`
- **Total Customer Exits**: `{ops['total_exits']}`
- **Net In-Building Occupants**: `{ops['net_in_building']}`

---

## 6. System Latency & Hardware Profiling

| Profiling Metric | Latency / Rate |
| :--- | :--- |
| **Mean Inference Time** | `{tt['mean_inference_time_ms']} ms` |
| **Median Inference Time** | `{tt['median_inference_time_ms']} ms` |
| **P95 Latency** | `{tt['p95_inference_time_ms']} ms` |
| **Minimum Latency** | `{tt['min_inference_time_ms']} ms` |
| **Maximum Latency** | `{tt['max_inference_time_ms']} ms` |
| **Full Pipeline Throughput** | `{tt['overall_pipeline_fps']} FPS` |
"""
    rp = cont.get("resource_profiling")
    if rp:
        report += f"""
### Resource & Stage Profiling (psutil)
| Resource / Stage Metric | Measured Value |
| :--- | :--- |
| **Mean Spatial + FSM Overhead** | `{rp.get('mean_spatial_fsm_ms', 0.0)} ms / frame` |
| **Average Process RAM (RSS)** | `{rp.get('avg_ram_mb', 0.0)} MB` |
| **Peak Process RAM (RSS)** | `{rp.get('peak_ram_mb', 0.0)} MB` |
| **Average Process CPU Utilization** | `{rp.get('avg_cpu_percent', 0.0)}%` |
| **Peak Process CPU Utilization** | `{rp.get('peak_cpu_percent', 0.0)}%` |
"""
    hw_cmp = results.get("cpu_vs_gpu_comparison")
    if hw_cmp:
        report += "\n### CPU vs GPU (CUDA FP16) Comparison\n"
        report += "| Hardware Backend | Mean Inference Latency | Median Latency | P95 Latency | Pipeline Throughput |\n"
        report += "| :--- | :---: | :---: | :---: | :---: |\n"
        for entry in hw_cmp:
            report += (
                f"| `{entry['device_name']}` | `{entry['mean_inference_time_ms']} ms` | "
                f"`{entry['median_inference_time_ms']} ms` | `{entry['p95_inference_time_ms']} ms` | "
                f"**{entry['overall_pipeline_fps']} FPS** |\n"
            )

    prof_cmp = results.get("optimization_profiles")
    if prof_cmp:
        report += "\n### Inference Optimization & Sampling Profiles (200-Frame Same-Clip Benchmark)\n"
        report += "| Profile | Runtime / Input | Sample Step | Mean Latency | Pipeline FPS | Stream Effective FPS |\n"
        report += "| :--- | :--- | :---: | :---: | :---: | :---: |\n"
        for p in prof_cmp:
            report += (
                f"| {p['profile']} | `{p['runtime']}` | `{p['sample_step']}` | "
                f"`{p['mean_inference_time_ms']} ms` | `{p['overall_pipeline_fps']} FPS` | "
                f"**{p['effective_stream_fps']} FPS** |\n"
            )
    return report


def main():
    parser = argparse.ArgumentParser(description="DineSight AI - Real CCTV Benchmark")
    parser.add_argument(
        "--video",
        type=str,
        default="1796713816471.mp4" if os.path.exists("1796713816471.mp4") else "data/sample_videos/restaurant_cctv_sample.mp4",
        help="Video path",
    )
    parser.add_argument(
        "--rois",
        type=str,
        default="config/rois_1796713816471.json" if os.path.exists("config/rois_1796713816471.json") else "config/rois.json",
        help="ROI config path",
    )
    parser.add_argument(
        "--ground-truth",
        type=str,
        default="eval/ground_truth_1796713816471.json" if os.path.exists("eval/ground_truth_1796713816471.json") else "eval/ground_truth_keyframes.json",
        help="Ground truth path",
    )
    parser.add_argument("--conf", type=float, default=0.20, help="Detection confidence threshold")
    parser.add_argument("--iou", type=float, default=0.50, help="IoU NMS threshold")
    parser.add_argument("--max-frames", type=int, default=0, help="Max frames for continuous evaluation (0 = all)")
    parser.add_argument("--sample-step", type=int, default=1, help="Frame step interval")
    parser.add_argument("--device", type=str, default=None, help="Target inference device ('cpu', 'cuda', or auto)")
    parser.add_argument("--compare-devices", action="store_true", help="Benchmark both CPU and CUDA GPU if available")
    parser.add_argument("--compare-profiles", action="store_true", help="Benchmark optimization profiles (imgsz, TorchScript, frame-skip)")
    parser.add_argument("--output-json", type=str, default="eval/evaluation_results.json", help="Results JSON path")
    parser.add_argument("--output-report", type=str, default="eval/EVALUATION_REPORT.md", help="Markdown report path")
    args = parser.parse_args()

    benchmark = CCTVBenchmark(
        video_path=args.video,
        ground_truth_path=args.ground_truth,
        roi_config_path=args.rois,
        conf_threshold=args.conf,
        iou_threshold=args.iou,
        device=args.device,
    )

    results = benchmark.run_full_benchmark(
        max_continuous_frames=args.max_frames,
        sample_step=args.sample_step,
    )

    if args.compare_devices:
        import torch
        cmp_list = []
        devices_to_test = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
        for dev in devices_to_test:
            print(f"\n[Device Benchmark] Profiling on device='{dev}'...")
            dev_bench = CCTVBenchmark(
                video_path=args.video,
                ground_truth_path=args.ground_truth,
                roi_config_path=args.rois,
                conf_threshold=args.conf,
                iou_threshold=args.iou,
                device=dev,
            )
            cont_dev = dev_bench.evaluate_continuous(
                max_frames=args.max_frames or 300,
                sample_step=args.sample_step,
            )
            tt_dev = cont_dev["timing_and_throughput"]
            cmp_list.append({
                "device_name": cont_dev["hardware_device"],
                "mean_inference_time_ms": tt_dev["mean_inference_time_ms"],
                "median_inference_time_ms": tt_dev["median_inference_time_ms"],
                "p95_inference_time_ms": tt_dev["p95_inference_time_ms"],
                "overall_pipeline_fps": tt_dev["overall_pipeline_fps"],
            })
        results["cpu_vs_gpu_comparison"] = cmp_list

    if args.compare_profiles:
        profile_specs = [
            ("Baseline PyTorch (.pt, 640px)", "data/models/yolov8n.pt", 640, 1, None),
            ("Resized Input (.pt, 480px)", "data/models/yolov8n.pt", 480, 1, None),
            ("Frame Sampling (.pt, 640px, skip=2)", "data/models/yolov8n.pt", 640, 2, None),
        ]
        if os.path.exists("data/models/yolov8n.torchscript"):
            profile_specs.append(("TorchScript JIT (.torchscript, 640px)", "data/models/yolov8n.torchscript", 640, 1, None))

        prof_results = []
        for label, m_path, sz, step, dev in profile_specs:
            print(f"\n[Profile Benchmark] Running '{label}'...")
            p_bench = CCTVBenchmark(
                video_path=args.video,
                ground_truth_path=args.ground_truth,
                roi_config_path=args.rois,
                model_path=m_path,
                conf_threshold=args.conf,
                iou_threshold=args.iou,
                imgsz=sz,
                device=dev,
            )
            cont_p = p_bench.evaluate_continuous(max_frames=200 // step, sample_step=step)
            tt_p = cont_p["timing_and_throughput"]
            prof_results.append({
                "profile": label,
                "runtime": f"{cont_p['hardware_device']} | imgsz={sz}",
                "sample_step": step,
                "mean_inference_time_ms": tt_p["mean_inference_time_ms"],
                "overall_pipeline_fps": tt_p["overall_pipeline_fps"],
                "effective_stream_fps": round(tt_p["overall_pipeline_fps"] * step, 1),
            })
        results["optimization_profiles"] = prof_results

    # Save JSON results
    with open(args.output_json, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=2)
    print(f"\n[Output] Saved serialized benchmark metrics to: '{args.output_json}'")

    # Save Markdown report
    md_content = format_markdown_report(results)
    with open(args.output_report, "w", encoding="utf-8") as f:
        f.write(md_content)
    print(f"[Output] Saved Markdown benchmark report to: '{args.output_report}'")

    # Print summary table
    kf = results["keyframe_accuracy"]
    cont = results["continuous_stream_profiling"]
    tt = cont["timing_and_throughput"]
    print("\n" + "=" * 70)
    print("                    BENCHMARK RESULTS SUMMARY")
    print("=" * 70)
    print(f" Person Counting Accuracy  : {kf['person_counting']['counting_accuracy_pct']}% (MAE: {kf['person_counting']['mean_absolute_error']})")
    print(f" Table State Accuracy      : {kf['table_occupancy_classification']['overall_accuracy_pct']}% ({kf['table_occupancy_classification']['correct_evaluations']}/{kf['table_occupancy_classification']['total_evaluations']})")
    print(f" Pipeline Throughput       : {tt['overall_pipeline_fps']} FPS (Inference: {tt['mean_inference_time_ms']} ms)")
    print(f" Unique Tracks Seen        : {cont['multi_object_tracking']['total_unique_tracks']}")
    print(f" Footfall Telemetry        : In {cont['operations_and_flow']['total_entries']} | Out {cont['operations_and_flow']['total_exits']} (Net {cont['operations_and_flow']['net_in_building']})")
    print("=" * 70 + "\n")


if __name__ == "__main__":
    main()
