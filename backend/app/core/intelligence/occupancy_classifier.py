"""
DineSight AI - Step 2: Restaurant Occupancy Classifier (EMPTY / NON_EMPTY / UNCERTAIN)
======================================================================================
Executes strictly when Step 1 classifies a video as `RESTAURANT` (or when called
directly in standalone evaluation). Counts customer-role individuals rather than
blind YOLO person counts, applies temporal smoothing to prevent single-frame
flicker, and returns `UNCERTAIN` on obstructed, dark/blurred, or role-ambiguous clips.
"""

from dataclasses import asdict, dataclass, field
import json
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import cv2
import numpy as np

from backend.app.core.intelligence.scene_classifier import (
    SceneClassifier,
    SceneLabel,
    VideoSceneClassification,
)


class OccupancyLabel:
    EMPTY = "EMPTY"
    NON_EMPTY = "NON_EMPTY"
    UNCERTAIN = "UNCERTAIN"
    NOT_APPLICABLE = "NOT_APPLICABLE"


class PersonRoleHint:
    CUSTOMER = "CUSTOMER"
    WAITER = "WAITER"
    MANAGER = "MANAGER"
    UNKNOWN = "UNKNOWN"


@dataclass
class FrameOccupancyPrediction:
    """Per-frame restaurant occupancy and role-separated headcount observation."""

    frame_index: int
    timestamp_sec: float
    frame_label: str
    visibility_ok: bool
    brightness: float
    blur_variance: float
    edge_density: float
    visibility_reason: Optional[str]
    total_people_detected: int
    customer_count: int
    waiter_count: int
    manager_count: int
    unknown_role_count: int
    tableware_count: int = 0


@dataclass
class VideoOccupancyClassification:
    """Aggregated video-level occupancy classification with temporal smoothing."""

    video_path: str
    label: str
    confidence: float
    consistency: float
    extensible_occupancy_level: str
    scene_label: Optional[str]
    sampled_frames_evaluated: int
    total_video_frames: int
    video_duration_sec: float
    visibility_pass_ratio: float
    max_customer_count: int
    mean_customer_count: float
    unique_customer_track_ids: int
    unique_staff_track_ids_excluded: int
    unique_unknown_track_ids: int
    mean_tableware_count: float
    role_inference_mode: str
    uncertain_reason: Optional[str] = None
    processing_time_sec: float = 0.0
    frame_predictions: List[FrameOccupancyPrediction] = field(default_factory=list)

    def to_dict(self, include_frames: bool = True) -> Dict[str, Any]:
        payload = asdict(self)
        if not include_frames:
            payload.pop("frame_predictions", None)
        return payload


class OccupancyClassifier:
    """
    Step 2 Occupancy Classifier: classifies restaurant footage into `EMPTY`,
    `NON_EMPTY`, or `UNCERTAIN` using tracked individuals, role separation,
    visibility safety checks, and temporal hysteresis smoothing.
    """

    def __init__(
        self,
        model_path: str = "data/models/yolov8n.pt",
        conf_threshold: float = 0.18,
        sample_interval_sec: float = 2.0,
        max_sampled_frames: int = 20,
        min_valid_frames: int = 3,
        confirm_consecutive_frames: int = 2,
        min_visibility_ratio: float = 0.60,
        min_brightness: float = 22.0,
        max_brightness: float = 245.0,
        min_blur_variance: float = 12.0,
        min_edge_density: float = 0.004,
        include_tableware: bool = True,
        device: Optional[str] = None,
        imgsz: int = 640,
        custom_track_fn: Optional[Callable[[np.ndarray], List[Dict[str, Any]]]] = None,
        role_classifier_fn: Optional[
            Callable[[np.ndarray, Dict[str, Any], Dict[str, Any]], Tuple[str, float]]
        ] = None,
    ):
        """
        Initialize OccupancyClassifier.

        Args:
            model_path: Path to YOLOv8 weights (reuses existing data/models/yolov8n.pt).
            conf_threshold: Person/tableware detection threshold.
            sample_interval_sec: Seconds between evaluated samples.
            max_sampled_frames: Max frames evaluated per video.
            min_valid_frames: Minimum decoded frames required before judging occupancy.
            confirm_consecutive_frames: Required consecutive NON_EMPTY frames to filter spikes.
            min_visibility_ratio: Fraction of frames that must pass visibility/occlusion checks.
            min_brightness / max_brightness: Underexposure / glare bounds (0-255 grayscale mean).
            min_blur_variance: Minimum Laplacian variance before flagging heavy blur/obstruction.
            min_edge_density: Minimum Canny edge pixel ratio to flag lens cover / solid block.
            include_tableware: Also track COCO tableware classes for extensible occupancy signals.
            device: 'cpu', 'cuda', or None (auto-select).
            imgsz: Inference size for YOLO + ByteTrack.
            custom_track_fn: Optional mockable tracker returning ByteTrack-format dicts.
            role_classifier_fn: Optional Step 4 role classifier returning `(ROLE, confidence)`.
                                When omitted, uses a conservative pre-Step-4 heuristic that treats
                                persistent seated/dwelling tracks as provisional CUSTOMER and brief
                                or fast-moving ambiguous detections as UNKNOWN.
        """
        self.model_path = model_path
        self.conf_threshold = float(conf_threshold)
        self.sample_interval_sec = max(0.25, float(sample_interval_sec))
        self.max_sampled_frames = max(1, int(max_sampled_frames))
        self.min_valid_frames = max(1, int(min_valid_frames))
        self.confirm_consecutive_frames = max(1, int(confirm_consecutive_frames))
        self.min_visibility_ratio = float(min_visibility_ratio)
        self.min_brightness = float(min_brightness)
        self.max_brightness = float(max_brightness)
        self.min_blur_variance = float(min_blur_variance)
        self.min_edge_density = float(min_edge_density)
        self.include_tableware = bool(include_tableware)
        self.device = device
        self.imgsz = int(imgsz)
        self._custom_track_fn = custom_track_fn
        self._role_classifier_fn = role_classifier_fn

        self.role_inference_mode = (
            "step4_role_classifier"
            if role_classifier_fn is not None
            else "provisional_pre_role_model"
        )
        self._tracker = None
        if self._custom_track_fn is None:
            from backend.app.core.tracker import ByteTracker

            self._tracker = ByteTracker(
                model_path=self.model_path,
                conf_threshold=self.conf_threshold,
                device=self.device,
                imgsz=self.imgsz,
                include_tableware=self.include_tableware,
            )

    def assess_visibility(self, frame_bgr: np.ndarray) -> Dict[str, Any]:
        """
        Verify frame usability (detect pitch-black scenes, extreme glare, heavy blur,
        or lens obstruction covering most of the camera view).
        """
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        small = cv2.resize(gray, (320, 180), interpolation=cv2.INTER_AREA)

        brightness = float(np.mean(small))
        blur_var = float(cv2.Laplacian(small, cv2.CV_64F).var())
        edges = cv2.Canny(small, 50, 150)
        edge_density = float(np.mean(edges > 0))

        reason = None
        ok = True
        if brightness < self.min_brightness:
            ok = False
            reason = f"Frame too dark / underexposed (brightness={brightness:.1f} < {self.min_brightness})."
        elif brightness > self.max_brightness:
            ok = False
            reason = f"Frame overexposed / washed out (brightness={brightness:.1f} > {self.max_brightness})."
        elif blur_var < self.min_blur_variance and edge_density < self.min_edge_density:
            ok = False
            reason = (
                f"View heavily blurred or obstructed (blur_var={blur_var:.1f}, "
                f"edge_density={edge_density:.4f})."
            )

        return {
            "visibility_ok": ok,
            "brightness": round(brightness, 2),
            "blur_variance": round(blur_var, 2),
            "edge_density": round(edge_density, 5),
            "reason": reason,
        }

    @staticmethod
    def _provisional_role_heuristic(
        track: Dict[str, Any],
        history: Dict[str, Any],
        tableware_tracks: List[Dict[str, Any]],
        frame_shape: Tuple[int, ...],
    ) -> Tuple[str, float]:
        """
        Conservative pre-Step-4 baseline heuristic (used only when no Step 4 role classifier
        is connected). Requires temporal track persistence and low travel displacement before
        provisionally treating a track as CUSTOMER; otherwise returns UNKNOWN rather than
        counting every person detection blindly.
        """
        conf = float(track.get("confidence", 0.0))
        observations = int(history.get("observations", 1))
        mean_disp = float(history.get("mean_norm_displacement", 0.0))

        # Insufficient persistence or low detector confidence -> abstain as UNKNOWN
        if observations < 2 or conf < 0.35:
            return PersonRoleHint.UNKNOWN, round(max(0.30, conf * 0.8), 3)

        # Fast sustained traversal without dwelling could be passing staff or pedestrian
        if mean_disp > 0.09:
            return PersonRoleHint.UNKNOWN, 0.45

        # Stationary / dwelling individual across multiple sampled frames
        return PersonRoleHint.CUSTOMER, round(min(0.88, 0.60 + 0.25 * conf), 3)

    def _separate_tracks(self, tracks: List[Dict[str, Any]]) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        from backend.app.core.detector import COCO_TABLEWARE_CLASSES

        person_tracks: List[Dict[str, Any]] = []
        tableware_tracks: List[Dict[str, Any]] = []
        for trk in tracks:
            cls_id = int(trk.get("class_id", 0))
            if cls_id == 0:
                person_tracks.append(trk)
            elif cls_id in COCO_TABLEWARE_CLASSES:
                tableware_tracks.append(trk)
        return person_tracks, tableware_tracks

    def _extract_sampled_frames(self, video_path: str) -> Tuple[List[Tuple[int, int, float, np.ndarray]], int, float]:
        """
        Sample frames in short continuous temporal bursts so ByteTrack preserves smooth
        person IDs across consecutive frames even on long (10-30 min) CCTV recordings.
        Returns list of `(burst_id, frame_index, timestamp_sec, frame_bgr)`.
        """
        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: '{video_path}'")

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video stream: '{video_path}'")

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps <= 0.0:
                fps = 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            duration_sec = (total_frames / fps) if total_frames > 0 else 0.0

            candidate_items: List[Tuple[int, int]] = []
            if total_frames > 0:
                duration_sec = total_frames / max(fps, 1.0)
                if duration_sec < 8.0:
                    step = max(1, int(round(self.sample_interval_sec * fps)))
                    dense_candidates = list(range(0, total_frames, step))
                else:
                    burst_step = max(1, int(round(min(self.sample_interval_sec, 0.35) * fps)))
                    dense_candidates = list(range(0, total_frames, burst_step))

                if len(dense_candidates) <= self.max_sampled_frames:
                    candidate_items = [(0, idx) for idx in dense_candidates]
                else:
                    # 3 continuous tracking bursts (start, mid, end) at <=0.35s intervals
                    burst_step = max(1, int(round(min(self.sample_interval_sec, 0.35) * fps)))
                    num_bursts = 3
                    frames_per_burst = max(3, self.max_sampled_frames // num_bursts)
                    burst_span = frames_per_burst * burst_step
                    max_start = max(0, total_frames - burst_span)
                    anchors = [0, max_start // 2, max(0, int(0.82 * total_frames) - burst_span)]
                    seen_idx = set()
                    for b_id, anchor in enumerate(anchors):
                        anchor = max(0, min(anchor, max(0, total_frames - 1)))
                        for k in range(frames_per_burst):
                            idx = anchor + k * burst_step
                            if idx < total_frames and idx not in seen_idx:
                                candidate_items.append((b_id, idx))
                                seen_idx.add(idx)
            else:
                candidate_items = [(0, idx) for idx in range(0, self.max_sampled_frames * 25, 25)]

            samples: List[Tuple[int, int, float, np.ndarray]] = []
            for b_id, idx in candidate_items:
                if total_frames > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    continue
                samples.append((b_id, idx, round(idx / fps, 2), frame))

            return samples, total_frames, round(duration_sec, 2)
        finally:
            cap.release()

    @staticmethod
    def _max_consecutive_match(labels: List[str], target: str) -> int:
        best = 0
        run = 0
        for lbl in labels:
            if lbl == target:
                run += 1
                best = max(best, run)
            else:
                run = 0
        return best

    def classify_video(
        self,
        video_path: str,
        scene_result: Optional[VideoSceneClassification] = None,
        run_scene_gate: bool = False,
        allow_uncertain_scene: bool = True,
    ) -> VideoOccupancyClassification:
        """
        Classify restaurant occupancy across sampled frames with temporal smoothing.

        Args:
            video_path: Input video path.
            scene_result: Optional Step 1 result. Skips occupancy with NOT_APPLICABLE if NON_RESTAURANT.
            run_scene_gate: If True and `scene_result` is None, runs SceneClassifier first.
            allow_uncertain_scene: If False and upstream scene is UNCERTAIN, abstains as UNCERTAIN.
        """
        t0 = time.perf_counter()

        if run_scene_gate and scene_result is None:
            scene_result = SceneClassifier(sample_interval_sec=self.sample_interval_sec).classify_video(video_path)

        scene_lbl = scene_result.label if scene_result is not None else None
        if scene_lbl == SceneLabel.NON_RESTAURANT:
            return VideoOccupancyClassification(
                video_path=video_path,
                label=OccupancyLabel.NOT_APPLICABLE,
                confidence=scene_result.confidence if scene_result else 1.0,
                consistency=1.0,
                extensible_occupancy_level="NOT_APPLICABLE",
                scene_label=scene_lbl,
                sampled_frames_evaluated=0,
                total_video_frames=scene_result.total_video_frames if scene_result else 0,
                video_duration_sec=scene_result.video_duration_sec if scene_result else 0.0,
                visibility_pass_ratio=0.0,
                max_customer_count=0,
                mean_customer_count=0.0,
                unique_customer_track_ids=0,
                unique_staff_track_ids_excluded=0,
                unique_unknown_track_ids=0,
                mean_tableware_count=0.0,
                role_inference_mode=self.role_inference_mode,
                uncertain_reason="Skipped: Step 1 scene classifier marked video as NON_RESTAURANT.",
                processing_time_sec=round(time.perf_counter() - t0, 3),
                frame_predictions=[],
            )

        if scene_lbl == SceneLabel.UNCERTAIN and not allow_uncertain_scene:
            return VideoOccupancyClassification(
                video_path=video_path,
                label=OccupancyLabel.UNCERTAIN,
                confidence=0.0,
                consistency=0.0,
                extensible_occupancy_level=OccupancyLabel.UNCERTAIN,
                scene_label=scene_lbl,
                sampled_frames_evaluated=0,
                total_video_frames=scene_result.total_video_frames if scene_result else 0,
                video_duration_sec=scene_result.video_duration_sec if scene_result else 0.0,
                visibility_pass_ratio=0.0,
                max_customer_count=0,
                mean_customer_count=0.0,
                unique_customer_track_ids=0,
                unique_staff_track_ids_excluded=0,
                unique_unknown_track_ids=0,
                mean_tableware_count=0.0,
                role_inference_mode=self.role_inference_mode,
                uncertain_reason="Abstained: Step 1 scene classification returned UNCERTAIN.",
                processing_time_sec=round(time.perf_counter() - t0, 3),
                frame_predictions=[],
            )

        samples, total_frames, duration_sec = self._extract_sampled_frames(video_path)
        if len(samples) < self.min_valid_frames:
            return VideoOccupancyClassification(
                video_path=video_path,
                label=OccupancyLabel.UNCERTAIN,
                confidence=0.0,
                consistency=0.0,
                extensible_occupancy_level=OccupancyLabel.UNCERTAIN,
                scene_label=scene_lbl,
                sampled_frames_evaluated=len(samples),
                total_video_frames=total_frames,
                video_duration_sec=duration_sec,
                visibility_pass_ratio=0.0,
                max_customer_count=0,
                mean_customer_count=0.0,
                unique_customer_track_ids=0,
                unique_staff_track_ids_excluded=0,
                unique_unknown_track_ids=0,
                mean_tableware_count=0.0,
                role_inference_mode=self.role_inference_mode,
                uncertain_reason=f"Insufficient valid decoded frames ({len(samples)} < {self.min_valid_frames}).",
                processing_time_sec=round(time.perf_counter() - t0, 3),
                frame_predictions=[],
            )

        if self._tracker is not None:
            self._tracker.reset()

        # Pass 1: track all sampled frames first so track persistence/displacement histories
        # reflect multi-frame context rather than judging frame 0 permanently as a 1-frame sighting.
        raw_observations: List[Tuple[int, int, float, np.ndarray, Dict[str, Any], List[Dict[str, Any]], List[Dict[str, Any]]]] = []
        track_history: Dict[Tuple[int, int], Dict[str, Any]] = {}
        last_burst: Optional[int] = None

        for burst_id, idx, ts, frame in samples:
            if burst_id != last_burst:
                if self._tracker is not None:
                    self._tracker.reset()
                last_burst = burst_id

            vis = self.assess_visibility(frame)
            h, w = frame.shape[:2]
            diag = max(1.0, float(np.hypot(w, h)))

            if not vis["visibility_ok"]:
                raw_observations.append((burst_id, idx, ts, frame, vis, [], []))
                continue

            tracks = (
                self._custom_track_fn(frame)
                if self._custom_track_fn is not None
                else self._tracker.update(frame)
            )
            person_tracks, tableware_tracks = self._separate_tracks(tracks)

            for trk in person_tracks:
                tid = int(trk.get("track_id", -1))
                if tid < 0:
                    continue
                tkey = (burst_id, tid)
                bbox = trk.get("bbox", [0, 0, 0, 0])
                cx, cy = trk.get("center", ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0))
                hist = track_history.setdefault(
                    tkey,
                    {
                        "observations": 0,
                        "last_center": (float(cx), float(cy)),
                        "displacements": [],
                        "mean_norm_displacement": 0.0,
                    },
                )
                hist["observations"] += 1
                if hist["observations"] > 1:
                    prev_cx, prev_cy = hist["last_center"]
                    step_dist = float(np.hypot(cx - prev_cx, cy - prev_cy)) / diag
                    hist["displacements"].append(step_dist)
                    hist["mean_norm_displacement"] = float(np.mean(hist["displacements"]))
                hist["last_center"] = (float(cx), float(cy))

            raw_observations.append((burst_id, idx, ts, frame, vis, person_tracks, tableware_tracks))

        # Pass 2: assign roles and evaluate frame-by-frame occupancy
        frame_preds: List[FrameOccupancyPrediction] = []
        customer_ids = set()
        staff_ids = set()
        unknown_ids = set()

        for burst_id, idx, ts, frame, vis, person_tracks, tableware_tracks in raw_observations:
            if not vis["visibility_ok"]:
                frame_preds.append(
                    FrameOccupancyPrediction(
                        frame_index=idx,
                        timestamp_sec=ts,
                        frame_label=OccupancyLabel.UNCERTAIN,
                        visibility_ok=False,
                        brightness=vis["brightness"],
                        blur_variance=vis["blur_variance"],
                        edge_density=vis["edge_density"],
                        visibility_reason=vis["reason"],
                        total_people_detected=0,
                        customer_count=0,
                        waiter_count=0,
                        manager_count=0,
                        unknown_role_count=0,
                        tableware_count=0,
                    )
                )
                continue

            cust_c = 0
            wait_c = 0
            mgr_c = 0
            unk_c = 0

            for trk in person_tracks:
                tid = int(trk.get("track_id", -1))
                tkey = (burst_id, tid)
                hist = (
                    track_history.get(tkey, {"observations": 1, "mean_norm_displacement": 0.0})
                    if tid >= 0
                    else {"observations": 1, "mean_norm_displacement": 0.0}
                )
                if self._role_classifier_fn is not None:
                    role, _ = self._role_classifier_fn(frame, trk, hist)
                else:
                    role, _ = self._provisional_role_heuristic(trk, hist, tableware_tracks, frame.shape)

                if role == PersonRoleHint.CUSTOMER:
                    cust_c += 1
                    customer_ids.add(tkey)
                elif role == PersonRoleHint.WAITER:
                    wait_c += 1
                    staff_ids.add(tkey)
                elif role == PersonRoleHint.MANAGER:
                    mgr_c += 1
                    staff_ids.add(tkey)
                else:
                    unk_c += 1
                    unknown_ids.add(tkey)

            if cust_c >= 1:
                f_label = OccupancyLabel.NON_EMPTY
            elif unk_c > 0 and wait_c == 0 and mgr_c == 0:
                f_label = OccupancyLabel.UNCERTAIN
            else:
                # 0 customers & either 0 people or confirmed staff only -> dining area is EMPTY
                f_label = OccupancyLabel.EMPTY

            frame_preds.append(
                FrameOccupancyPrediction(
                    frame_index=idx,
                    timestamp_sec=ts,
                    frame_label=f_label,
                    visibility_ok=True,
                    brightness=vis["brightness"],
                    blur_variance=vis["blur_variance"],
                    edge_density=vis["edge_density"],
                    visibility_reason=None,
                    total_people_detected=len(person_tracks),
                    customer_count=cust_c,
                    waiter_count=wait_c,
                    manager_count=mgr_c,
                    unknown_role_count=unk_c,
                    tableware_count=len(tableware_tracks),
                )
            )

        # Temporal smoothing & final video verdict
        n = len(frame_preds)
        vis_ok_count = sum(1 for fp in frame_preds if fp.visibility_ok)
        vis_ratio = vis_ok_count / n

        raw_labels = [fp.frame_label for fp in frame_preds]
        non_empty_votes = sum(1 for x in raw_labels if x == OccupancyLabel.NON_EMPTY)
        empty_votes = sum(1 for x in raw_labels if x == OccupancyLabel.EMPTY)
        unc_votes = sum(1 for x in raw_labels if x == OccupancyLabel.UNCERTAIN)
        max_consec_non_empty = self._max_consecutive_match(raw_labels, OccupancyLabel.NON_EMPTY)
        required_consec = min(self.confirm_consecutive_frames, max(1, vis_ok_count))

        uncertain_reason: Optional[str] = None
        if vis_ratio < self.min_visibility_ratio:
            final_label = OccupancyLabel.UNCERTAIN
            confidence = round(1.0 - vis_ratio, 4)
            uncertain_reason = (
                f"Insufficient frame visibility ({vis_ratio:.2f} < {self.min_visibility_ratio:.2f})."
            )
        elif max_consec_non_empty >= required_consec and non_empty_votes >= 2:
            final_label = OccupancyLabel.NON_EMPTY
            confidence = round(non_empty_votes / max(1, vis_ok_count), 4)
        elif unc_votes / n > 0.50:
            final_label = OccupancyLabel.UNCERTAIN
            confidence = round(unc_votes / n, 4)
            uncertain_reason = (
                f"Majority of usable frames ({unc_votes}/{n}) had obscured views or unconfirmed UNKNOWN roles."
            )
        elif empty_votes >= max(2, int(np.ceil(0.60 * vis_ok_count))):
            final_label = OccupancyLabel.EMPTY
            confidence = round(empty_votes / max(1, vis_ok_count), 4)
            if non_empty_votes > 0:
                uncertain_reason = (
                    f"Filtered {non_empty_votes} transient customer frame(s) below temporal hysteresis threshold "
                    f"(consec={max_consec_non_empty} < {required_consec})."
                )
        else:
            final_label = OccupancyLabel.UNCERTAIN
            confidence = round(max(empty_votes, non_empty_votes, unc_votes) / n, 4)
            uncertain_reason = "Temporal smoothing remained below EMPTY/NON_EMPTY consensus threshold."

        top_votes = max(non_empty_votes, empty_votes, unc_votes)
        consistency = round(top_votes / n, 4)
        max_cust = max((fp.customer_count for fp in frame_preds), default=0)
        mean_cust = round(float(np.mean([fp.customer_count for fp in frame_preds])), 2)
        mean_tw = round(float(np.mean([fp.tableware_count for fp in frame_preds])), 2)

        ext_level = (
            "OCCUPIED_NON_EMPTY"
            if final_label == OccupancyLabel.NON_EMPTY
            else final_label
        )

        return VideoOccupancyClassification(
            video_path=video_path,
            label=final_label,
            confidence=confidence,
            consistency=consistency,
            extensible_occupancy_level=ext_level,
            scene_label=scene_lbl,
            sampled_frames_evaluated=n,
            total_video_frames=total_frames,
            video_duration_sec=duration_sec,
            visibility_pass_ratio=round(vis_ratio, 4),
            max_customer_count=max_cust,
            mean_customer_count=mean_cust,
            unique_customer_track_ids=len(customer_ids),
            unique_staff_track_ids_excluded=len(staff_ids),
            unique_unknown_track_ids=len(unknown_ids),
            mean_tableware_count=mean_tw,
            role_inference_mode=self.role_inference_mode,
            uncertain_reason=uncertain_reason,
            processing_time_sec=round(time.perf_counter() - t0, 3),
            frame_predictions=frame_preds,
        )


def main():
    import argparse

    parser = argparse.ArgumentParser(description="DineSight AI Phase 1 Step 2 - Occupancy Classifier CLI")
    parser.add_argument("--video", type=str, default=None, help="Single MP4 file path to evaluate")
    parser.add_argument("--manifest", type=str, default=None, help="Evaluate available videos in manifest JSON")
    parser.add_argument("--interval", type=float, default=2.0, help="Frame sampling interval in seconds")
    parser.add_argument("--max-frames", type=int, default=20, help="Max sampled frames per video")
    parser.add_argument("--gate-scene", action="store_true", help="Run Step 1 SceneClassifier gate before Step 2")
    parser.add_argument("--output-json", type=str, default=None, help="Optional JSON output file")
    args = parser.parse_args()

    clf = OccupancyClassifier(
        sample_interval_sec=args.interval,
        max_sampled_frames=args.max_frames,
    )

    targets = []
    if args.video:
        targets.append(("single_video", args.video))
    elif args.manifest and os.path.exists(args.manifest):
        with open(args.manifest, "r", encoding="utf-8") as f:
            manifest = json.load(f)
        for item in manifest.get("videos", []):
            if os.path.exists(item["file_path"]):
                targets.append((item["video_id"], item["file_path"]))

    if not targets:
        print("[OccupancyClassifier] No valid --video or --manifest targets found.")
        return

    outputs = []
    for vid, vp in targets:
        res = clf.classify_video(vp, run_scene_gate=args.gate_scene)
        outputs.append({"video_id": vid, **res.to_dict(include_frames=False)})
        print(
            f"{vid:24s} | {res.label:14s} | conf={res.confidence:.3f} | "
            f"cust_max={res.max_customer_count} | cust_ids={res.unique_customer_track_ids} | "
            f"staff_excl={res.unique_staff_track_ids_excluded} | unk_ids={res.unique_unknown_track_ids} | "
            f"vis={res.visibility_pass_ratio:.2f} | time={res.processing_time_sec:.2f}s"
            + (f" | note={res.uncertain_reason}" if res.uncertain_reason else "")
        )

    if args.output_json:
        os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(outputs, f, indent=2)


if __name__ == "__main__":
    main()
