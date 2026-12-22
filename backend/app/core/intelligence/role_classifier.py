"""
DineSight AI - Step 4: Customer, Waiter, Manager & Unknown Role Classifier
===========================================================================
Two-stage architecture on top of YOLOv8 + ByteTrack:
1. Detect people (and optional trays/tableware) via existing ByteTracker.
2. Extract clipped person crops from frames.
3. Score per-frame role probabilities (`CUSTOMER`, `WAITER`, `MANAGER`, `UNKNOWN`)
   using either a trained fine-tuned crop checkpoint or a conservative
   multi-cue pre-training baseline (requiring >=2 consistent cues for staff
   and strictly forbidding heuristic MANAGER guesses).
4. Aggregate frame probabilities temporally per ephemeral `track_id` before
   emitting a track role verdict, falling back to `UNKNOWN` when evidence
   or class-margin confidence is insufficient.
"""

from dataclasses import asdict, dataclass, field
import json
import os
import time
from typing import Any, Callable, Dict, List, Optional, Tuple
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tv_models


class PersonRole:
    CUSTOMER = "CUSTOMER"
    WAITER = "WAITER"
    MANAGER = "MANAGER"
    UNKNOWN = "UNKNOWN"


ROLE_CLASS_ORDER = (
    PersonRole.CUSTOMER,
    PersonRole.WAITER,
    PersonRole.MANAGER,
    PersonRole.UNKNOWN,
)


@dataclass
class FrameRoleObservation:
    """Role probability observation for a tracked person crop in a single frame."""

    frame_index: int
    timestamp_sec: float
    track_id: int
    bbox: List[int]
    predicted_role: str
    confidence: float  # Strictly role confidence (separate from YOLO det_confidence)
    probs: Dict[str, float]
    det_confidence: float = 0.0
    quality_score: float = 1.0
    cues_used: List[str] = field(default_factory=list)


@dataclass
class TrackRoleSummary:
    """Temporally aggregated role summary across frames for one ephemeral ByteTrack ID."""

    track_id: int
    final_role: str
    confidence: float  # Aggregated role confidence
    margin: float
    observations: int
    mean_probs: Dict[str, float]
    det_confidence: float = 0.0
    role_consistency: float = 1.0
    raw_switches: int = 0
    uncertainty_reason: Optional[str] = None


@dataclass
class VideoRoleEvaluation:
    """Video-level person role summary built from temporally aggregated track verdicts."""

    video_path: str
    sampled_frames_evaluated: int
    total_video_frames: int
    video_duration_sec: float
    inference_mode: str
    total_unique_tracks: int
    customer_count: int
    waiter_count: int
    manager_count: int
    unknown_count: int
    tableware_mean_count: float
    processing_time_sec: float = 0.0
    track_summaries: List[TrackRoleSummary] = field(default_factory=list)

    def to_dict(self, include_tracks: bool = True) -> Dict[str, Any]:
        payload = asdict(self)
        if not include_tracks:
            payload.pop("track_summaries", None)
        return payload


class TrackRoleAggregator:
    """
    Temporal per-track role smoothing accumulator.
    Combines crop-quality weighting, top-2 margin gating, and switching hysteresis
    across multiple observations of the same ByteTrack ID while keeping role
    confidence strictly separate from YOLO detection confidence.
    """

    def __init__(
        self,
        min_observations: int = 2,
        min_confidence: float = 0.58,
        min_margin: float = 0.12,
        switch_hysteresis_frames: int = 2,
    ):
        self.min_observations = max(1, int(min_observations))
        self.min_confidence = float(min_confidence)
        self.min_margin = float(min_margin)
        self.switch_hysteresis_frames = max(1, int(switch_hysteresis_frames))
        self._history: Dict[Any, List[Tuple[Dict[str, float], float, float]]] = {}

    def reset(self) -> None:
        self._history.clear()

    def update(
        self,
        track_key: Any,
        probs: Dict[str, float],
        quality: float = 1.0,
        det_confidence: float = 0.0,
    ) -> None:
        normalized = {
            PersonRole.CUSTOMER: float(probs.get(PersonRole.CUSTOMER, 0.0)),
            PersonRole.WAITER: float(probs.get(PersonRole.WAITER, 0.0)),
            PersonRole.MANAGER: float(probs.get(PersonRole.MANAGER, 0.0)),
            PersonRole.UNKNOWN: float(probs.get(PersonRole.UNKNOWN, 0.0)),
        }
        w = max(0.20, min(1.0, float(quality)))
        self._history.setdefault(track_key, []).append((normalized, w, float(det_confidence)))

    def summarize(self, track_key: Any, raw_track_id: int = 0) -> TrackRoleSummary:
        entries = self._history.get(track_key, [])
        if not entries:
            return TrackRoleSummary(
                track_id=raw_track_id,
                final_role=PersonRole.UNKNOWN,
                confidence=0.0,
                margin=0.0,
                observations=0,
                mean_probs={r: 0.0 for r in ROLE_CLASS_ORDER},
                det_confidence=0.0,
                role_consistency=0.0,
                raw_switches=0,
                uncertainty_reason="No crop observations recorded for track.",
            )

        n = len(entries)
        weights = np.array([e[1] for e in entries], dtype=np.float64)
        det_confs = [e[2] for e in entries if e[2] > 0.0]
        mean_det_conf = round(float(np.mean(det_confs)), 4) if det_confs else 0.0

        mean_probs = {
            r: round(float(np.average([e[0][r] for e in entries], weights=weights)), 4)
            for r in ROLE_CLASS_ORDER
        }
        total = sum(mean_probs.values())
        if total > 0:
            mean_probs = {k: round(v / total, 4) for k, v in mean_probs.items()}

        # Track frame-by-frame raw argmax consistency and hysteresis switches
        frame_top_roles = [max(e[0].items(), key=lambda kv: kv[1])[0] for e in entries]
        raw_switches = sum(1 for i in range(1, len(frame_top_roles)) if frame_top_roles[i] != frame_top_roles[i - 1])

        non_unk_sorted = sorted(
            ((k, mean_probs[k]) for k in (PersonRole.CUSTOMER, PersonRole.WAITER, PersonRole.MANAGER)),
            key=lambda kv: kv[1],
            reverse=True,
        )
        top_role, top_p = non_unk_sorted[0]
        second_p = non_unk_sorted[1][1]
        margin = round(float(top_p - second_p), 4)
        unk_p = mean_probs[PersonRole.UNKNOWN]

        reason: Optional[str] = None
        if n < self.min_observations:
            final_role = PersonRole.UNKNOWN
            conf = round(max(unk_p, 1.0 - top_p), 4)
            reason = f"Insufficient temporal frames ({n} < {self.min_observations})."
        elif unk_p >= top_p:
            final_role = PersonRole.UNKNOWN
            conf = unk_p
            reason = f"Highest aggregated mass remained UNKNOWN ({unk_p:.2f} >= {top_p:.2f})."
        elif top_p < self.min_confidence:
            final_role = PersonRole.UNKNOWN
            conf = top_p
            reason = f"Aggregated confidence below threshold ({top_p:.2f} < {self.min_confidence:.2f})."
        elif margin < self.min_margin:
            final_role = PersonRole.UNKNOWN
            conf = top_p
            reason = f"Ambiguous top-2 role margin ({margin:.2f} < {self.min_margin:.2f})."
        else:
            # Hysteresis check: avoid committing to a role that flickered heavily without sustained support
            agree_count = sum(1 for r in frame_top_roles if r == top_role)
            if n >= self.switch_hysteresis_frames and agree_count < min(n, self.switch_hysteresis_frames) and raw_switches > (n // 2):
                final_role = PersonRole.UNKNOWN
                conf = round(max(unk_p, 1.0 - top_p), 4)
                reason = f"Unstable track switching detected (switches={raw_switches}/{n})."
            else:
                final_role = top_role
                conf = top_p

        consistency = round(sum(1 for r in frame_top_roles if r == final_role) / n, 4)

        return TrackRoleSummary(
            track_id=raw_track_id,
            final_role=final_role,
            confidence=conf,
            margin=margin,
            observations=n,
            mean_probs=mean_probs,
            det_confidence=mean_det_conf,
            role_consistency=consistency,
            raw_switches=raw_switches,
            uncertainty_reason=reason,
        )


class RoleClassifier:
    """
    Step 4 Person Role Classifier (`CUSTOMER`, `WAITER`, `MANAGER`, `UNKNOWN`).
    Supports both a custom fine-tuned person-crop classifier checkpoint (Phase F)
    and a transparent, conservative multi-cue pre-training baseline.
    """

    IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(
        self,
        checkpoint_path: Optional[str] = None,
        backbone: str = "efficientnet_b0",
        yolo_model_path: str = "data/models/yolov8n.pt",
        device: Optional[str] = None,
        min_crop_size: int = 20,
        frame_min_confidence: float = 0.56,
        track_min_observations: int = 2,
        track_min_confidence: float = 0.58,
        track_min_margin: float = 0.12,
        custom_crop_predict_fn: Optional[
            Callable[[np.ndarray, Dict[str, Any], Dict[str, Any]], Dict[str, float]]
        ] = None,
    ):
        self.checkpoint_path = checkpoint_path
        self.backbone_name = backbone.lower()
        self.yolo_model_path = yolo_model_path
        self.min_crop_size = max(8, int(min_crop_size))
        self.frame_min_confidence = float(frame_min_confidence)
        self.track_min_observations = max(1, int(track_min_observations))
        self.track_min_confidence = float(track_min_confidence)
        self.track_min_margin = float(track_min_margin)
        self._custom_crop_predict_fn = custom_crop_predict_fn

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model: Optional[nn.Module] = None
        self.ckpt_classes: List[str] = list(ROLE_CLASS_ORDER)
        self.inference_mode = "custom_callable" if custom_crop_predict_fn else "multi_cue_pretraining_baseline"

        if self._custom_crop_predict_fn is None and self.checkpoint_path and os.path.exists(self.checkpoint_path):
            self._load_checkpoint(self.checkpoint_path)

    @staticmethod
    def _build_crop_head(arch: str, num_classes: int = 4, pretrained: bool = False) -> nn.Module:
        """Build MobileNetV3-Small/Large, EfficientNet-B0, or ResNet-50 crop head."""
        arch_l = arch.lower()
        if arch_l == "mobilenet_v3_small":
            weights = tv_models.MobileNet_V3_Small_Weights.IMAGENET1K_V1 if pretrained else None
            m = tv_models.mobilenet_v3_small(weights=weights)
            in_features = m.classifier[-1].in_features
            m.classifier[-1] = nn.Linear(in_features, num_classes)
            return m
        if arch_l == "mobilenet_v3_large":
            weights = tv_models.MobileNet_V3_Large_Weights.IMAGENET1K_V2 if pretrained else None
            m = tv_models.mobilenet_v3_large(weights=weights)
            in_features = m.classifier[-1].in_features
            m.classifier[-1] = nn.Linear(in_features, num_classes)
            return m
        if arch_l == "resnet50":
            weights = tv_models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            m = tv_models.resnet50(weights=weights)
            m.fc = nn.Linear(m.fc.in_features, num_classes)
            return m
        weights = tv_models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        m = tv_models.efficientnet_b0(weights=weights)
        in_features = m.classifier[-1].in_features
        m.classifier[-1] = nn.Linear(in_features, num_classes)
        return m

    def _load_checkpoint(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device, weights_only=False)
        arch = ckpt.get("backbone", self.backbone_name) if isinstance(ckpt, dict) else self.backbone_name
        classes = ckpt.get("classes", list(ROLE_CLASS_ORDER)) if isinstance(ckpt, dict) else list(ROLE_CLASS_ORDER)
        num_classes = len(classes)
        model = self._build_crop_head(arch, num_classes=num_classes, pretrained=False)
        state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
        model.load_state_dict(state_dict)
        model.to(self.device).eval()
        self.model = model
        self.backbone_name = arch
        self.ckpt_classes = [str(c).upper() for c in classes]
        self.inference_mode = "fine_tuned_checkpoint"

    @staticmethod
    def extract_person_crop(
        frame_bgr: np.ndarray,
        bbox: List[float],
        pad_ratio: float = 0.05,
    ) -> Tuple[Optional[np.ndarray], Dict[str, Any]]:
        """
        Safely crop a detected person bounding box `[x1, y1, x2, y2]` from frame_bgr.
        Returns `(crop_bgr_or_None, quality_meta)`.
        """
        if frame_bgr is None or frame_bgr.size == 0 or len(bbox) < 4:
            return None, {"valid": False, "reason": "Empty frame or malformed bbox."}

        h, w = frame_bgr.shape[:2]
        x1, y1, x2, y2 = [float(v) for v in bbox[:4]]
        bw = max(0.0, x2 - x1)
        bh = max(0.0, y2 - y1)
        if bw <= 1.0 or bh <= 1.0:
            return None, {"valid": False, "reason": "Degenerate bounding box."}

        pad_x = bw * pad_ratio
        pad_y = bh * pad_ratio
        cx1 = max(0, int(round(x1 - pad_x)))
        cy1 = max(0, int(round(y1 - pad_y)))
        cx2 = min(w, int(round(x2 + pad_x)))
        cy2 = min(h, int(round(y2 + pad_y)))

        crop = frame_bgr[cy1:cy2, cx1:cx2]
        ch, cw = crop.shape[:2]
        return crop, {
            "valid": ch >= 8 and cw >= 8,
            "crop_width": int(cw),
            "crop_height": int(ch),
            "aspect_h_over_w": round(bh / max(1.0, bw), 3),
        }

    def _preprocess_crop(self, crop_bgr: np.ndarray) -> torch.Tensor:
        rgb = cv2.cvtColor(crop_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (128, 256), interpolation=cv2.INTER_AREA)
        arr = resized.astype(np.float32) / 255.0
        arr = (arr - self.IMAGENET_MEAN) / self.IMAGENET_STD
        tensor = torch.from_numpy(np.transpose(arr, (2, 0, 1))).unsqueeze(0)
        return tensor.to(self.device)

    @staticmethod
    def _has_near_tableware(person_bbox: List[float], tableware_tracks: List[Dict[str, Any]], diag: float) -> bool:
        if not tableware_tracks or len(person_bbox) < 4:
            return False
        px = (person_bbox[0] + person_bbox[2]) / 2.0
        py = (person_bbox[1] + person_bbox[3]) / 2.0
        thresh = 0.14 * diag
        for tw in tableware_tracks:
            tb = tw.get("bbox", [0, 0, 0, 0])
            tx = (tb[0] + tb[2]) / 2.0
            ty = (tb[1] + tb[3]) / 2.0
            if np.hypot(px - tx, py - ty) <= thresh:
                return True
        return False

    @staticmethod
    def _measure_uniform_contrast(crop_bgr: np.ndarray) -> Tuple[float, float]:
        """
        Measure CIE Lab vertical contrast between upper torso (18%-48% height) and
        lower garment/apron region (52%-84% height). Two-tone staff uniforms
        (e.g. dark/burgundy/white top + contrasting trousers or apron) show strong
        luminance & chroma separation relative to single-tone attire.
        """
        ch, cw = crop_bgr.shape[:2]
        if ch < 36 or cw < 24:
            return 0.0, 0.0
        up = crop_bgr[int(ch * 0.18) : int(ch * 0.48), int(cw * 0.22) : int(cw * 0.78)]
        lo = crop_bgr[int(ch * 0.52) : int(ch * 0.84), int(cw * 0.22) : int(cw * 0.78)]
        if up.size == 0 or lo.size == 0:
            return 0.0, 0.0
        up_lab = cv2.cvtColor(up, cv2.COLOR_BGR2LAB).mean(axis=(0, 1))
        lo_lab = cv2.cvtColor(lo, cv2.COLOR_BGR2LAB).mean(axis=(0, 1))
        lab_diff = float(np.linalg.norm(up_lab - lo_lab))
        dl = abs(float(up_lab[0]) - float(lo_lab[0]))
        return lab_diff, dl

    def _baseline_multicue_probs(
        self,
        crop_bgr: np.ndarray,
        track: Dict[str, Any],
        context: Dict[str, Any],
    ) -> Tuple[Dict[str, float], List[str]]:
        """
        Pre-training conservative multi-cue heuristic baseline:
        - Requires MULTIPLE consistent cues rather than a single shortcut (standing near
          a table does NOT make someone a waiter; dark clothes/suit alone does NOT make someone
          a manager).
        - Never guesses MANAGER heuristically (always defers MANAGER to fine-tuned checkpoint).
        - Outputs strong UNKNOWN probability whenever confidence or cue agreement is weak.
        """
        det_conf = float(track.get("confidence", 0.0))
        observations = int(context.get("observations", 1))
        mean_disp = float(context.get("mean_norm_displacement", 0.0))
        spatial_span = float(context.get("spatial_span_norm", mean_disp))
        tableware_tracks = context.get("tableware_tracks", [])
        frame_diag = float(context.get("frame_diag", 1400.0))
        bbox = track.get("bbox", [0, 0, 0, 0])
        bw = max(1.0, float(bbox[2] - bbox[0]))
        bh = max(1.0, float(bbox[3] - bbox[1]))
        aspect = bh / bw  # taller standing aspect (~2.1+) vs compacted seated (~1.1-1.9)

        cues: List[str] = []
        near_tw = self._has_near_tableware(bbox, tableware_tracks, frame_diag)

        # Low detector quality / truncated tiny crop -> strongly UNKNOWN
        ch, cw = crop_bgr.shape[:2]
        if (det_conf < 0.26) or (det_conf < 0.32 and observations < 3) or min(ch, cw) < self.min_crop_size or observations < 2:
            cues.append("low_conf_or_tiny_crop")
            return {
                PersonRole.CUSTOMER: 0.20,
                PersonRole.WAITER: 0.10,
                PersonRole.MANAGER: 0.0,
                PersonRole.UNKNOWN: 0.70,
            }, cues

        waiter_cues = 0
        customer_cues = 0

        # Cue 1: Stride-invariant kinematic mobility vs stationary seated/compact dwell
        if spatial_span >= 0.050 or mean_disp >= 0.030:
            waiter_cues += 1
            cues.append("active_floor_traversal")
        elif observations >= 3 and spatial_span <= 0.048 and mean_disp <= 0.025 and aspect < 2.30:
            customer_cues += 1
            cues.append("stationary_dwell")

        # Cue 2: Upright standing aspect vs compact/seated dining posture
        if aspect >= 2.05 and spatial_span >= 0.050:
            waiter_cues += 1
            cues.append("upright_mobile_posture")
        elif aspect >= 2.30 and spatial_span < 0.050:
            waiter_cues += 1
            cues.append("upright_full_body")
        elif aspect <= 2.25 and spatial_span <= 0.048:
            customer_cues += 1
            cues.append("seated_aspect_profile")

        # Cue 3: Sustained seated dining consistency or tableware interaction
        if observations >= 6 and spatial_span <= 0.048 and aspect <= 2.25:
            customer_cues += 1
            cues.append("sustained_seated_dine")
        elif near_tw and spatial_span <= 0.048 and aspect < 2.30:
            customer_cues += 1
            cues.append("stationary_near_tableware")
        elif near_tw and spatial_span >= 0.050:
            waiter_cues += 1
            cues.append("mobile_with_tableware")

        # Cue 4: Visual two-tone uniform/apron separation paired strictly with upright posture & solid detection
        lab_diff, dl = self._measure_uniform_contrast(crop_bgr)
        if aspect >= 2.25 and det_conf >= 0.45 and observations >= 4 and lab_diff >= 32.0 and dl >= 18.0:
            waiter_cues += 1
            cues.append("two_tone_uniform_contrast")

        # Decision mapping: strictly avoid forcing single-cue predictions
        if waiter_cues >= 2 and customer_cues == 0:
            conf_w = 0.76 if waiter_cues >= 3 else 0.70
            probs = {
                PersonRole.CUSTOMER: 0.12,
                PersonRole.WAITER: conf_w,
                PersonRole.MANAGER: 0.0,
                PersonRole.UNKNOWN: round(1.0 - 0.12 - conf_w, 2),
            }
        elif customer_cues >= 2 and waiter_cues == 0:
            conf_c = 0.78 if customer_cues >= 3 else 0.70
            probs = {
                PersonRole.CUSTOMER: conf_c,
                PersonRole.WAITER: 0.08,
                PersonRole.MANAGER: 0.0,
                PersonRole.UNKNOWN: round(1.0 - conf_c - 0.08, 2),
            }
        elif customer_cues == 1 and waiter_cues == 0 and aspect <= 2.05:
            probs = {
                PersonRole.CUSTOMER: 0.60,
                PersonRole.WAITER: 0.12,
                PersonRole.MANAGER: 0.0,
                PersonRole.UNKNOWN: 0.28,
            }
        else:
            cues.append("insufficient_or_mixed_role_cues")
            probs = {
                PersonRole.CUSTOMER: 0.28,
                PersonRole.WAITER: 0.22,
                PersonRole.MANAGER: 0.0,
                PersonRole.UNKNOWN: 0.50,
            }

        return probs, cues

    def classify_person_crop(
        self,
        frame_bgr: np.ndarray,
        track: Dict[str, Any],
        context: Optional[Dict[str, Any]] = None,
        frame_index: int = 0,
        timestamp_sec: float = 0.0,
    ) -> FrameRoleObservation:
        """Classify a single detected person track observation into role probabilities."""
        ctx = context or {}
        tid = int(track.get("track_id", -1))
        det_conf = round(float(track.get("confidence", 0.0)), 4)
        bbox = [int(round(v)) for v in track.get("bbox", [0, 0, 0, 0])]
        crop, crop_meta = self.extract_person_crop(frame_bgr, bbox)

        if crop is None or not crop_meta.get("valid", False):
            return FrameRoleObservation(
                frame_index=frame_index,
                timestamp_sec=timestamp_sec,
                track_id=tid,
                bbox=bbox,
                predicted_role=PersonRole.UNKNOWN,
                confidence=1.0,
                probs={r: (1.0 if r == PersonRole.UNKNOWN else 0.0) for r in ROLE_CLASS_ORDER},
                det_confidence=det_conf,
                quality_score=0.2,
                cues_used=[crop_meta.get("reason", "invalid_crop")],
            )

        min_dim = min(crop_meta.get("crop_width", 0), crop_meta.get("crop_height", 0))
        quality_score = round(max(0.25, min(1.0, min_dim / 48.0)), 3)

        cues: List[str] = []
        if self._custom_crop_predict_fn is not None:
            raw_probs = self._custom_crop_predict_fn(crop, track, ctx)
            probs = {r: float(raw_probs.get(r, 0.0)) for r in ROLE_CLASS_ORDER}
            cues = ["custom_crop_predict_fn"]
        elif self.model is not None and self.inference_mode == "fine_tuned_checkpoint":
            tensor = self._preprocess_crop(crop)
            with torch.no_grad():
                logits = self.model(tensor)
                sm = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()
            probs = {r: 0.0 for r in ROLE_CLASS_ORDER}
            for idx_cls, cls_name in enumerate(self.ckpt_classes):
                if cls_name in probs:
                    probs[cls_name] = round(float(sm[idx_cls]), 4)
            cues = [f"checkpoint:{self.backbone_name}"]
        else:
            probs, cues = self._baseline_multicue_probs(crop, track, ctx)

        # Normalize & apply per-frame UNKNOWN guard
        s = sum(probs.values())
        if s > 0:
            probs = {k: round(v / s, 4) for k, v in probs.items()}

        best_non_unk = max(
            ((k, probs[k]) for k in (PersonRole.CUSTOMER, PersonRole.WAITER, PersonRole.MANAGER)),
            key=lambda kv: kv[1],
        )
        if probs[PersonRole.UNKNOWN] >= best_non_unk[1] or best_non_unk[1] < self.frame_min_confidence:
            pred_role = PersonRole.UNKNOWN
            pred_conf = round(max(probs[PersonRole.UNKNOWN], best_non_unk[1]), 4)
        else:
            pred_role = best_non_unk[0]
            pred_conf = round(best_non_unk[1], 4)

        return FrameRoleObservation(
            frame_index=frame_index,
            timestamp_sec=timestamp_sec,
            track_id=tid,
            bbox=bbox,
            predicted_role=pred_role,
            confidence=pred_conf,
            probs=probs,
            det_confidence=det_conf,
            quality_score=quality_score,
            cues_used=cues,
        )

    def as_occupancy_role_fn(self) -> Callable[[np.ndarray, Dict[str, Any], Dict[str, Any]], Tuple[str, float]]:
        """Adapter matching `OccupancyClassifier(role_classifier_fn=...)` signature."""
        def _fn(frame_bgr: np.ndarray, track: Dict[str, Any], hist: Dict[str, Any]) -> Tuple[str, float]:
            h, w = frame_bgr.shape[:2]
            ctx = {**hist, "frame_diag": float(np.hypot(w, h))}
            obs = self.classify_person_crop(frame_bgr, track, ctx)
            return obs.predicted_role, obs.confidence

        return _fn

    def evaluate_video(
        self,
        video_path: str,
        model_path: Optional[str] = None,
        sample_interval_sec: float = 0.5,
        max_sampled_frames: int = 24,
        conf_threshold: float = 0.25,
    ) -> VideoRoleEvaluation:
        """
        End-to-end Step 3/4 evaluation on a video using YOLOv8 + ByteTrack + RoleClassifier
        and temporal per-track role aggregation across sampled tracking bursts.
        """
        from backend.app.core.tracker import ByteTracker

        if not os.path.exists(video_path):
            raise FileNotFoundError(f"Video file not found: '{video_path}'")

        t0 = time.perf_counter()
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise RuntimeError(f"Could not open video stream: '{video_path}'")

        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 0.0)
            if fps <= 0.0:
                fps = 25.0
            total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            duration_sec = round((total_frames / fps) if total_frames > 0 else 0.0, 2)

            burst_step = max(1, int(round(min(sample_interval_sec, 0.5) * fps)))
            dense_candidates = list(range(0, max(1, total_frames), burst_step))
            if total_frames > 0 and len(dense_candidates) <= max_sampled_frames:
                candidate_items = [(0, idx) for idx in dense_candidates]
            elif total_frames > 0:
                num_bursts = 3
                per_burst = max(3, max_sampled_frames // num_bursts)
                span = per_burst * burst_step
                max_start = max(0, total_frames - span)
                anchors = [0, max_start // 2, max(0, int(0.82 * total_frames) - span)]
                candidate_items = []
                seen = set()
                for b_id, anc in enumerate(anchors):
                    for k in range(per_burst):
                        idx = anc + k * burst_step
                        if idx < total_frames and idx not in seen:
                            candidate_items.append((b_id, idx))
                            seen.add(idx)
            else:
                candidate_items = [(0, i) for i in range(0, max_sampled_frames * 25, 25)]

            samples: List[Tuple[int, int, float, np.ndarray]] = []
            for b_id, idx in candidate_items:
                if total_frames > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if ok and frame is not None and frame.size > 0:
                    samples.append((b_id, idx, round(idx / fps, 2), frame))
        finally:
            cap.release()

        tracker = ByteTracker(
            model_path=model_path or self.yolo_model_path,
            conf_threshold=conf_threshold,
            include_tableware=True,
        )

        # Pass 1: track all samples across bursts to collect motion/trajectory histories
        raw_frames: List[Tuple[int, int, float, np.ndarray, List[Dict[str, Any]], List[Dict[str, Any]]]] = []
        track_hist: Dict[Tuple[int, int], Dict[str, Any]] = {}
        last_burst: Optional[int] = None
        tw_counts: List[int] = []

        for b_id, idx, ts, frame in samples:
            if b_id != last_burst:
                tracker.reset()
                last_burst = b_id
            h, w = frame.shape[:2]
            diag = max(1.0, float(np.hypot(w, h)))
            tracks = tracker.update(frame)
            people, tableware = tracker.separate_tracks(tracks)
            tw_counts.append(len(tableware))

            for trk in people:
                tid = int(trk.get("track_id", -1))
                if tid < 0:
                    continue
                tkey = (b_id, tid)
                bbox = trk.get("bbox", [0, 0, 0, 0])
                cx, cy = trk.get("center", ((bbox[0] + bbox[2]) / 2.0, (bbox[1] + bbox[3]) / 2.0))
                hist = track_hist.setdefault(
                    tkey,
                    {
                        "observations": 0,
                        "centers": [],
                        "displacements": [],
                        "mean_norm_displacement": 0.0,
                        "spatial_span_norm": 0.0,
                    },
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

            raw_frames.append((b_id, idx, ts, frame, people, tableware))

        # Pass 2: crop classify + temporal TrackRoleAggregator
        aggregator = TrackRoleAggregator(
            min_observations=self.track_min_observations,
            min_confidence=self.track_min_confidence,
            min_margin=self.track_min_margin,
        )
        key_to_raw_tid: Dict[Tuple[int, int], int] = {}

        for b_id, idx, ts, frame, people, tableware in raw_frames:
            h, w = frame.shape[:2]
            diag = max(1.0, float(np.hypot(w, h)))
            for trk in people:
                tid = int(trk.get("track_id", -1))
                if tid < 0:
                    continue
                tkey = (b_id, tid)
                key_to_raw_tid[tkey] = tid
                ctx = {
                    **track_hist[tkey],
                    "tableware_tracks": tableware,
                    "frame_diag": diag,
                }
                obs = self.classify_person_crop(frame, trk, ctx, idx, ts)
                aggregator.update(
                    tkey,
                    obs.probs,
                    quality=obs.quality_score,
                    det_confidence=obs.det_confidence,
                )

        summaries = [
            aggregator.summarize(tkey, raw_track_id=key_to_raw_tid[tkey])
            for tkey in sorted(key_to_raw_tid.keys())
        ]
        c_cnt = sum(1 for s in summaries if s.final_role == PersonRole.CUSTOMER)
        w_cnt = sum(1 for s in summaries if s.final_role == PersonRole.WAITER)
        m_cnt = sum(1 for s in summaries if s.final_role == PersonRole.MANAGER)
        u_cnt = sum(1 for s in summaries if s.final_role == PersonRole.UNKNOWN)

        return VideoRoleEvaluation(
            video_path=video_path,
            sampled_frames_evaluated=len(samples),
            total_video_frames=total_frames,
            video_duration_sec=duration_sec,
            inference_mode=self.inference_mode,
            total_unique_tracks=len(summaries),
            customer_count=c_cnt,
            waiter_count=w_cnt,
            manager_count=m_cnt,
            unknown_count=u_cnt,
            tableware_mean_count=round(float(np.mean(tw_counts)) if tw_counts else 0.0, 2),
            processing_time_sec=round(time.perf_counter() - t0, 3),
            track_summaries=summaries,
        )


def main():
    import argparse

    parser = argparse.ArgumentParser(description="DineSight AI Phase 1 Step 4 - Role Classifier CLI")
    parser.add_argument("--video", type=str, default=None, help="Single MP4 file path")
    parser.add_argument("--manifest", type=str, default=None, help="Evaluate available videos in manifest JSON")
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional trained crop role checkpoint (.pt)")
    parser.add_argument("--max-frames", type=int, default=24, help="Max sampled frames per video")
    parser.add_argument("--output-json", type=str, default=None, help="Optional output JSON path")
    args = parser.parse_args()

    clf = RoleClassifier(checkpoint_path=args.checkpoint)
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
        print("[RoleClassifier] No valid --video or --manifest targets found.")
        return

    outputs = []
    for vid, vp in targets:
        res = clf.evaluate_video(vp, max_sampled_frames=args.max_frames)
        outputs.append({"video_id": vid, **res.to_dict(include_tracks=False)})
        print(
            f"{vid:24s} | tracks={res.total_unique_tracks:2d} | "
            f"C={res.customer_count:2d} W={res.waiter_count:2d} M={res.manager_count:2d} U={res.unknown_count:2d} | "
            f"tw_mean={res.tableware_mean_count:.2f} | mode={res.inference_mode} | time={res.processing_time_sec:.2f}s"
        )

    if args.output_json:
        os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(outputs, f, indent=2)


if __name__ == "__main__":
    main()
