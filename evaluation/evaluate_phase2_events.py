"""
DineSight AI - Phase 2.1 Event Engine Benchmark & Evaluator (Task E & Task I)
============================================================================
Evaluates TemporalEventEngine (`temporal_rules_v1.2`) on manually verified CCTV
ground-truth segments (and strictly separated synthetic multi-class fixtures).

Matching Algorithm (Greedy One-to-One Temporal Bipartite Match):
- Considers primary classes: CUSTOMER_ENTERED, CUSTOMER_SEATED, STAFF_APPROACHED_TABLE, CUSTOMER_LEFT
- Pairs candidate predictions sorted by absolute timestamp error |t_pred - t_gt| <= tolerance_sec
  against ground truth with identical (event_type, table_id).
- Prevents a single predicted event from matching multiple ground-truth events (`matched_pred_indices`).
- Negative zero-event clips (0 expected, 0 predicted) report `negative_zero_event_pass`
  cleanly without fabricating Precision=1.0 / Recall=1.0.
"""

import argparse
from datetime import datetime, timedelta, timezone
import json
import os
import statistics
import sys
import time
from typing import Any, Dict, List, Optional

try:
    import psutil
except ImportError:
    psutil = None

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from backend.app.core.roi_manager import RegionOfInterest
from backend.app.core.supervisor.temporal_event_engine import (
    TemporalEventEngine,
    analyze_recorded_video_events,
)


PRIMARY_CLASSES = (
    "CUSTOMER_ENTERED",
    "CUSTOMER_SEATED",
    "STAFF_APPROACHED_TABLE",
    "CUSTOMER_LEFT",
)


def _match_events(
    expected: List[Dict[str, Any]],
    predicted: List[Dict[str, Any]],
    tolerance_sec: float,
    is_negative_clip: bool = False,
) -> Dict[str, Any]:
    """One-to-one greedy matching between predicted primary events and verified GT events."""
    pred_primary = [p for p in predicted if p.get("event_type") in PRIMARY_CLASSES]

    # Negative clip handling (Task E #6)
    if is_negative_clip and len(expected) == 0:
        fp = len(pred_primary)
        return {
            "is_negative_clip": True,
            "negative_zero_event_pass": fp == 0,
            "tp": 0,
            "fp": fp,
            "fn": 0,
            "precision": None,
            "recall": None,
            "f1_score": None,
            "detection_latencies_sec": [],
            "false_positives": [
                {
                    "event_type": p["event_type"],
                    "table_id": p.get("table_id"),
                    "time_sec": (p.get("metadata") or {}).get("video_time_sec"),
                }
                for p in pred_primary
            ],
            "missed_events": [],
            "matched_pairs": [],
        }

    # Build all valid candidate pairs and sort globally by smallest |time error|
    candidates = []
    for gt_idx, exp in enumerate(expected):
        e_type = exp["event_type"]
        e_tbl = exp.get("table_id")
        e_t = float(exp.get("approx_time_sec", 0.0))
        for p_idx, p in enumerate(pred_primary):
            if p.get("event_type") != e_type or p.get("table_id") != e_tbl:
                continue
            p_t = float((p.get("metadata") or {}).get("video_time_sec", 0.0))
            err = abs(p_t - e_t)
            if err <= tolerance_sec:
                candidates.append((err, gt_idx, p_idx, p_t - e_t))

    candidates.sort(key=lambda item: item[0])
    matched_gt = set()
    matched_pred = set()
    matched_pairs: List[Dict[str, Any]] = []
    abs_latencies: List[float] = []

    for err, gt_idx, p_idx, signed_diff in candidates:
        if gt_idx in matched_gt or p_idx in matched_pred:
            continue
        matched_gt.add(gt_idx)
        matched_pred.add(p_idx)
        abs_latencies.append(round(err, 3))
        matched_pairs.append({
            "event_type": expected[gt_idx]["event_type"],
            "table_id": expected[gt_idx].get("table_id"),
            "gt_time_sec": expected[gt_idx].get("approx_time_sec"),
            "pred_time_sec": (pred_primary[p_idx].get("metadata") or {}).get("video_time_sec"),
            "abs_error_sec": round(err, 3),
        })

    tp = len(matched_gt)
    fp_list = [p for idx, p in enumerate(pred_primary) if idx not in matched_pred]
    fn_list = [e for idx, e in enumerate(expected) if idx not in matched_gt]
    fp = len(fp_list)
    fn = len(fn_list)

    prec = round(tp / (tp + fp), 4) if (tp + fp) > 0 else None
    rec = round(tp / (tp + fn), 4) if (tp + fn) > 0 else None
    f1 = round((2 * prec * rec) / (prec + rec), 4) if (prec is not None and rec is not None and (prec + rec) > 0) else (0.0 if (tp + fp + fn) > 0 else None)

    return {
        "is_negative_clip": False,
        "negative_zero_event_pass": None,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": prec,
        "recall": rec,
        "f1_score": f1,
        "detection_latencies_sec": abs_latencies,
        "false_positives": [
            {
                "event_type": p["event_type"],
                "table_id": p.get("table_id"),
                "time_sec": (p.get("metadata") or {}).get("video_time_sec"),
            }
            for p in fp_list
        ],
        "missed_events": fn_list,
        "matched_pairs": matched_pairs,
    }


def _compute_per_class_metrics(
    expected_all: List[Dict[str, Any]],
    predicted_all: List[Dict[str, Any]],
    matched_pairs_all: List[Dict[str, Any]],
) -> Dict[str, Dict[str, Any]]:
    pred_primary = [p for p in predicted_all if p.get("event_type") in PRIMARY_CLASSES]
    out: Dict[str, Dict[str, Any]] = {}
    for cls in PRIMARY_CLASSES:
        gt_c = sum(1 for e in expected_all if e["event_type"] == cls)
        pred_c = sum(1 for p in pred_primary if p["event_type"] == cls)
        tp_c = sum(1 for m in matched_pairs_all if m["event_type"] == cls)
        fp_c = max(0, pred_c - tp_c)
        fn_c = max(0, gt_c - tp_c)
        if gt_c == 0 and pred_c == 0:
            out[cls] = {"gt_count": 0, "pred_count": 0, "tp": 0, "fp": 0, "fn": 0, "precision": None, "recall": None, "f1_score": None, "note": "No verified GT instances in real CCTV clips"}
            continue
        p = round(tp_c / (tp_c + fp_c), 4) if (tp_c + fp_c) > 0 else 0.0
        r = round(tp_c / (tp_c + fn_c), 4) if (tp_c + fn_c) > 0 else None
        f1 = round((2 * p * r) / (p + r), 4) if (r is not None and (p + r) > 0) else (0.0 if gt_c > 0 else None)
        out[cls] = {"gt_count": gt_c, "pred_count": pred_c, "tp": tp_c, "fp": fp_c, "fn": fn_c, "precision": p, "recall": r, "f1_score": f1}
    return out


def _run_controlled_synthetic_benchmark() -> Dict[str, Any]:
    """Evaluate all 4 primary classes + occlusion immunity on realistic multi-frame sequence."""
    class _ROI:
        def __init__(self):
            self.tables = {
                "T1": RegionOfInterest("T1", "Table 1", [[0.1, 0.1], [0.4, 0.1], [0.4, 0.4], [0.1, 0.4]], "table")
            }
            self.entrance_region = RegionOfInterest("ent", "Entrance", [[0.7, 0.7], [0.95, 0.7], [0.95, 0.95], [0.7, 0.95]], "entrance")

        def find_table_for_point(self, pt, w, h):
            return "T1" if self.tables["T1"].contains_point(pt, w, h) else None

    roi_mgr = _ROI()
    eng = TemporalEventEngine(
        camera_id="syn_cam",
        session_id="SYN_P21",
        source_fps=15.0,
        seating_confirm_sec=2.0,
        min_seating_observations=3,
        missing_grace_sec=3.0,
        departure_confirm_sec=3.0,
    )
    base = datetime(2026, 12, 21, 12, 0, 0, tzinfo=timezone.utc)
    p1 = {"track_id": 1, "class_name": "person", "bbox": [110, 80, 170, 160], "confidence": 0.9}
    s2 = {"track_id": 2, "class_name": "person", "bbox": [140, 85, 200, 165], "confidence": 0.88}

    timeline = [
        (1.0, [], {"T1": {"state": "VACANT"}}, {}, {}, [{"track_id": 1, "direction": "ENTRY"}]),
        (4.0, [p1], {"T1": {"state": "OCCUPIED"}}, {1: "CUSTOMER_CANDIDATE"}, {1: 0.9}, []),
        (5.0, [p1], {"T1": {"state": "OCCUPIED"}}, {1: "CUSTOMER_CANDIDATE"}, {1: 0.9}, []),
        (6.2, [p1], {"T1": {"state": "OCCUPIED"}}, {1: "CUSTOMER_CANDIDATE"}, {1: 0.9}, []),
        (9.0, [], {"T1": {"state": "UNKNOWN"}}, {}, {}, []),
        (11.0, [p1, s2], {"T1": {"state": "OCCUPIED"}}, {1: "CUSTOMER_CANDIDATE", 2: "STAFF_CANDIDATE"}, {1: 0.9, 2: 0.86}, []),
        (15.0, [], {"T1": {"state": "VACANT"}}, {}, {}, []),
        (18.5, [], {"T1": {"state": "VACANT"}}, {}, {}, []),
        (22.0, [], {"T1": {"state": "VACANT"}}, {}, {}, []),
    ]
    predicted = []
    lat_ms = []
    for t_sec, trks, t_st, r_map, c_map, ent in timeline:
        s0 = time.perf_counter()
        evts = eng.process_frame_state(
            video_time_sec=t_sec,
            frame_utc=base + timedelta(seconds=t_sec),
            tracks=trks,
            table_statuses=t_st,
            roi_manager=roi_mgr,
            frame_width=640,
            frame_height=480,
            role_by_track=r_map,
            role_conf_by_track=c_map,
            entrance_crossings=ent,
        )
        lat_ms.append((time.perf_counter() - s0) * 1000.0)
        predicted.extend([e.to_dict() for e in evts])

    expected = [
        {"event_type": "CUSTOMER_ENTERED", "table_id": None, "approx_time_sec": 1.0},
        {"event_type": "CUSTOMER_SEATED", "table_id": "T1", "approx_time_sec": 6.2},
        {"event_type": "STAFF_APPROACHED_TABLE", "table_id": "T1", "approx_time_sec": 11.0},
        {"event_type": "CUSTOMER_LEFT", "table_id": "T1", "approx_time_sec": 22.0},
    ]
    res = _match_events(expected, predicted, tolerance_sec=12.0, is_negative_clip=False)
    res["rule_engine_mean_latency_ms"] = round(statistics.mean(lat_ms), 4)
    return res


def run_evaluation(gt_path: str, out_path: str) -> Dict[str, Any]:
    with open(gt_path, "r", encoding="utf-8") as f:
        gt = json.load(f)

    proc = psutil.Process(os.getpid()) if psutil else None
    rss_before_mb = round(proc.memory_info().rss / (1024 * 1024), 1) if proc else None

    tol = float(gt.get("match_tolerance_sec", 18.0))
    clip_reports: List[Dict[str, Any]] = []
    tot_tp = tot_fp = tot_fn = 0
    total_frames = 0
    total_elapsed = 0.0
    total_video_minutes = 0.0
    frame_latencies_ms: List[float] = []
    all_expected: List[Dict[str, Any]] = []
    all_predicted: List[Dict[str, Any]] = []
    all_matched: List[Dict[str, Any]] = []
    all_det_latencies: List[float] = []

    for clip in gt.get("clips", []):
        vpath = clip["video_path"]
        if not os.path.exists(vpath):
            clip_reports.append({"clip_id": clip["clip_id"], "status": "MISSING_FILE"})
            continue

        t0 = time.perf_counter()
        analysis = analyze_recorded_video_events(
            video_path=vpath,
            rois_path=clip["rois_path"],
            camera_id=clip["camera_id"],
            session_id=f"EVAL21_{clip['clip_id']}",
            start_frame=int(clip.get("start_frame", 0)),
            max_frames=int(clip["max_frames"]),
            frame_stride=int(clip["frame_stride"]),
        )
        elapsed = time.perf_counter() - t0
        avg_lat = (elapsed / max(1, analysis["processed_frames"])) * 1000.0
        frame_latencies_ms.append(avg_lat)
        total_frames += analysis["processed_frames"]
        total_elapsed += elapsed
        dur_min = float(clip.get("duration_min", 0.5))
        total_video_minutes += dur_min

        is_neg = bool(clip.get("is_negative_zero_event_clip", False))
        exp_evts = clip.get("expected_events", [])
        scores = _match_events(exp_evts, analysis["events"], tol, is_negative_clip=is_neg)

        tot_tp += scores["tp"]
        tot_fp += scores["fp"]
        tot_fn += scores["fn"]
        all_expected.extend(exp_evts)
        all_predicted.extend(analysis["events"])
        all_matched.extend(scores["matched_pairs"])
        all_det_latencies.extend(scores["detection_latencies_sec"])

        clip_reports.append({
            "clip_id": clip["clip_id"],
            "video_path": vpath,
            "duration_min": dur_min,
            "processed_frames": analysis["processed_frames"],
            "processing_fps": analysis["processing_fps"],
            "mean_frame_latency_ms": round(avg_lat, 2),
            "elapsed_sec": round(elapsed, 3),
            "false_alarms_per_min": round(scores["fp"] / max(0.01, dur_min), 2),
            **scores,
            "all_predicted_events": [
                {
                    "event_type": e["event_type"],
                    "table_id": e.get("table_id"),
                    "time_sec": (e.get("metadata") or {}).get("video_time_sec"),
                    "track_ids": e.get("track_ids"),
                }
                for e in analysis["events"]
            ],
        })

    rss_after_mb = round(proc.memory_info().rss / (1024 * 1024), 1) if proc else None

    prec = round(tot_tp / (tot_tp + tot_fp), 4) if (tot_tp + tot_fp) > 0 else 0.0
    rec = round(tot_tp / (tot_tp + tot_fn), 4) if (tot_tp + tot_fn) > 0 else 0.0
    f1 = round((2 * prec * rec) / (prec + rec), 4) if (prec + rec) > 0 else 0.0

    summary = {
        "evaluated_at": datetime.now(timezone.utc).isoformat(),
        "ground_truth_source": gt_path,
        "match_tolerance_sec": tol,
        "real_cctv_overall": {
            "clips_evaluated": len(clip_reports),
            "total_video_minutes": round(total_video_minutes, 2),
            "total_frames_processed": total_frames,
            "total_elapsed_sec": round(total_elapsed, 3),
            "overall_processing_fps": round(total_frames / max(1e-4, total_elapsed), 2),
            "mean_per_frame_latency_ms": round(sum(frame_latencies_ms) / max(1, len(frame_latencies_ms)), 2),
            "mean_event_detection_error_sec": round(sum(all_det_latencies) / len(all_det_latencies), 2) if all_det_latencies else None,
            "false_alarms_per_video_minute": round(tot_fp / max(0.01, total_video_minutes), 2),
            "process_rss_before_mb": rss_before_mb,
            "process_rss_after_mb": rss_after_mb,
            "tp": tot_tp,
            "fp": tot_fp,
            "fn": tot_fn,
            "precision": prec,
            "recall": rec,
            "f1_score": f1,
        },
        "per_event_class_real_cctv": _compute_per_class_metrics(all_expected, all_predicted, all_matched),
        "real_cctv_per_clip": clip_reports,
        "synthetic_multi_class_check": _run_controlled_synthetic_benchmark(),
    }

    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)
    return summary


def main():
    parser = argparse.ArgumentParser(description="Evaluate Phase 2.1 Temporal Event Engine on verified CCTV ground truth.")
    parser.add_argument("--gt", default="evaluation/ground_truth/phase2_events_gt.json")
    parser.add_argument("--output", default="evaluation/results/phase2_1_events_eval.json")
    args = parser.parse_args()
    res = run_evaluation(args.gt, args.output)
    ov = res["real_cctv_overall"]
    syn = res["synthetic_multi_class_check"]
    print(
        f"[Phase2.1 Eval] Real CCTV Overall: TP={ov['tp']} FP={ov['fp']} FN={ov['fn']} | "
        f"P={ov['precision']} R={ov['recall']} F1={ov['f1_score']} | FA/min={ov['false_alarms_per_video_minute']} | "
        f"FPS={ov['overall_processing_fps']} Lat={ov['mean_per_frame_latency_ms']}ms RSS={ov['process_rss_after_mb']}MB"
    )
    for c, m in res["per_event_class_real_cctv"].items():
        print(f"  Class {c:24s}: GT={m['gt_count']} Pred={m['pred_count']} TP={m['tp']} FP={m['fp']} FN={m['fn']} P={m['precision']} R={m['recall']} F1={m['f1_score']}")
    print(
        f"[Phase2.1 Eval] Synthetic All-4-Classes: TP={syn['tp']} FP={syn['fp']} FN={syn['fn']} | "
        f"P={syn['precision']} R={syn['recall']} F1={syn['f1_score']} | RuleLatency={syn['rule_engine_mean_latency_ms']}ms"
    )


if __name__ == "__main__":
    main()
