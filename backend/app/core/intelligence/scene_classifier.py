"""
DineSight AI - Step 1: Restaurant vs. Non-Restaurant Scene Classifier
====================================================================
Extracts representative frames via OpenCV with near-duplicate suppression,
runs an image-classification backbone (custom binary checkpoint or pretrained
EfficientNet-B0 / ResNet-50 ImageNet semantic grouping), and aggregates frame
verdicts into a video-level `RESTAURANT`, `NON_RESTAURANT`, or `UNCERTAIN`
prediction with confidence and cross-frame consistency scores.
"""

from dataclasses import asdict, dataclass, field
import json
import os
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple
import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as tv_models


class SceneLabel:
    RESTAURANT = "RESTAURANT"
    NON_RESTAURANT = "NON_RESTAURANT"
    UNCERTAIN = "UNCERTAIN"


# Semantic ImageNet-1K keyword groups used only when running zero-training
# pretrained ImageNet baseline (replaced by a 2-class head after Phase F training).
RESTAURANT_IMAGENET_KEYWORDS = (
    "restaurant",
    "dining table",
    "bakery",
    "espresso maker",
    "espresso",
    "coffee mug",
    "coffeepot",
    "plate rack",
    "plate",
    "wine bottle",
    "red wine",
    "menu",
    "pizza",
    "cup",
    "beer glass",
    "goblet",
    "soup bowl",
    "water bottle",
    "tray",
    "patio",
    "tablecloth",
    "rotisserie",
    "ice cream",
    "menu",
)

NON_RESTAURANT_IMAGENET_KEYWORDS = (
    "desktop computer",
    "laptop",
    "monitor",
    "screen",
    "grocery store",
    "shopping cart",
    "shopping basket",
    "printer",
    "photocopier",
    "hospital",
    "waiting room",
    "street sign",
    "traffic light",
    "crosswalk",
    "parking meter",
    "unicycle",
    "garbage truck",
    "moving van",
)

COCO_DINING_CONTEXT_CLASSES = [39, 40, 41, 42, 43, 44, 45, 56, 60]


@dataclass
class FrameScenePrediction:
    """Scene classification prediction for a single sampled video frame."""

    frame_index: int
    timestamp_sec: float
    label: str
    confidence: float
    p_restaurant: float
    p_non_restaurant: float
    raw_signal: float = 0.0
    top_clues: List[Tuple[str, float]] = field(default_factory=list)


@dataclass
class VideoSceneClassification:
    """Aggregated video-level scene classification result."""

    video_path: str
    label: str
    confidence: float
    consistency: float
    p_restaurant_mean: float
    p_non_restaurant_mean: float
    sampled_frames_evaluated: int
    duplicates_skipped: int
    total_video_frames: int
    video_duration_sec: float
    backbone: str
    inference_mode: str
    uncertain_reason: Optional[str] = None
    processing_time_sec: float = 0.0
    frame_predictions: List[FrameScenePrediction] = field(default_factory=list)

    def to_dict(self, include_frames: bool = True) -> Dict[str, Any]:
        payload = asdict(self)
        if not include_frames:
            payload.pop("frame_predictions", None)
        return payload


class SceneClassifier:
    """
    Step 1 Scene Classifier: distinguishes `RESTAURANT`, `NON_RESTAURANT`, and
    `UNCERTAIN` across sampled non-duplicate frames of an input video.
    """

    IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)

    def __init__(
        self,
        backbone: str = "efficientnet_b0",
        checkpoint_path: Optional[str] = None,
        device: Optional[str] = None,
        sample_interval_sec: float = 2.0,
        max_sampled_frames: int = 16,
        min_valid_frames: int = 3,
        duplicate_l1_threshold: float = 0.015,
        frame_min_confidence: float = 0.56,
        video_min_confidence: float = 0.60,
        video_min_consistency: float = 0.65,
        min_semantic_signal: float = 0.025,
        enable_yolo_context: bool = True,
        yolo_model_path: str = "data/models/yolov8n.pt",
        custom_predict_fn: Optional[Callable[[np.ndarray], Tuple[float, float, List[Tuple[str, float]]]]] = None,
    ):
        """
        Initialize the SceneClassifier.

        Args:
            backbone: 'efficientnet_b0' (fast, default) or 'resnet50'.
            checkpoint_path: Optional path to fine-tuned 2-class checkpoint (.pt).
            device: 'cpu', 'cuda', or None (auto-select).
            sample_interval_sec: Target interval between sampled candidate frames.
            max_sampled_frames: Maximum kept non-duplicate frames evaluated per video.
            min_valid_frames: Minimum frames required before deciding (else UNCERTAIN).
            duplicate_l1_threshold: Normalized L1 grayscale threshold for skipping static duplicates.
            frame_min_confidence: Minimum per-frame class probability before frame becomes UNCERTAIN.
            video_min_confidence: Minimum mean probability for a definitive video verdict.
            video_min_consistency: Minimum cross-frame agreement ratio (0..1).
            min_semantic_signal: Minimum summed ImageNet keyword evidence for zero-shot mode.
            custom_predict_fn: Optional callable(frame_bgr) -> (p_rest, p_non_rest, clues) for testing/mocking.
        """
        self.backbone_name = backbone.lower()
        self.checkpoint_path = checkpoint_path
        self.sample_interval_sec = max(0.25, float(sample_interval_sec))
        self.max_sampled_frames = max(1, int(max_sampled_frames))
        self.min_valid_frames = max(1, int(min_valid_frames))
        self.duplicate_l1_threshold = max(0.0, float(duplicate_l1_threshold))
        self.frame_min_confidence = float(frame_min_confidence)
        self.video_min_confidence = float(video_min_confidence)
        self.video_min_consistency = float(video_min_consistency)
        self.min_semantic_signal = float(min_semantic_signal)
        self.enable_yolo_context = bool(enable_yolo_context)
        self.yolo_model_path = yolo_model_path
        self._yolo_ctx_model: Any = None
        self._custom_predict_fn = custom_predict_fn

        if device is None:
            self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        else:
            self.device = torch.device(device)

        self.model: Optional[nn.Module] = None
        self.inference_mode = "custom_callable" if custom_predict_fn else "imagenet_semantic_baseline"
        self.categories: List[str] = []
        self._rest_indices: List[int] = []
        self._non_rest_indices: List[int] = []

        if self._custom_predict_fn is None:
            self._load_backbone()

    def _load_backbone(self) -> None:
        """Load either a fine-tuned 2-class checkpoint or pretrained ImageNet classifier."""
        if self.checkpoint_path and os.path.exists(self.checkpoint_path):
            ckpt = torch.load(self.checkpoint_path, map_location=self.device, weights_only=False)
            arch = ckpt.get("backbone", self.backbone_name) if isinstance(ckpt, dict) else self.backbone_name
            model = self._build_model_head(arch, num_classes=2, pretrained=False)
            state_dict = ckpt["model_state_dict"] if isinstance(ckpt, dict) and "model_state_dict" in ckpt else ckpt
            model.load_state_dict(state_dict)
            model.to(self.device).eval()
            self.model = model
            self.backbone_name = arch
            self.inference_mode = "fine_tuned_checkpoint"
            return

        weights = (
            tv_models.ResNet50_Weights.IMAGENET1K_V2
            if self.backbone_name == "resnet50"
            else tv_models.EfficientNet_B0_Weights.IMAGENET1K_V1
        )
        self.categories = list(weights.meta.get("categories", []))
        rest_set = {k.lower() for k in RESTAURANT_IMAGENET_KEYWORDS}
        non_rest_set = {k.lower() for k in NON_RESTAURANT_IMAGENET_KEYWORDS}
        self._rest_indices = [
            i for i, name in enumerate(self.categories)
            if name.lower().strip() in rest_set
        ]
        self._non_rest_indices = [
            i for i, name in enumerate(self.categories)
            if name.lower().strip() in non_rest_set
        ]

        try:
            if self.backbone_name == "resnet50":
                model = tv_models.resnet50(weights=weights)
            else:
                model = tv_models.efficientnet_b0(weights=weights)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to load pretrained {self.backbone_name} weights ({exc}). "
                "Ensure torchvision weights are cached locally or internet access is available."
            ) from exc

        model.to(self.device).eval()
        self.model = model
        self.inference_mode = "imagenet_semantic_baseline"

    @staticmethod
    def _build_model_head(arch: str, num_classes: int = 2, pretrained: bool = False) -> nn.Module:
        """Create ResNet-50 or EfficientNet-B0 with a custom classification head."""
        if arch == "resnet50":
            weights = tv_models.ResNet50_Weights.IMAGENET1K_V2 if pretrained else None
            m = tv_models.resnet50(weights=weights)
            m.fc = nn.Linear(m.fc.in_features, num_classes)
            return m
        weights = tv_models.EfficientNet_B0_Weights.IMAGENET1K_V1 if pretrained else None
        m = tv_models.efficientnet_b0(weights=weights)
        in_features = m.classifier[-1].in_features
        m.classifier[-1] = nn.Linear(in_features, num_classes)
        return m

    def _preprocess_frame(self, frame_bgr: np.ndarray) -> torch.Tensor:
        """Resize BGR image to 224x224 RGB tensor normalized for ImageNet backbones."""
        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA)
        arr = resized.astype(np.float32) / 255.0
        arr = (arr - self.IMAGENET_MEAN) / self.IMAGENET_STD
        tensor = torch.from_numpy(np.transpose(arr, (2, 0, 1))).unsqueeze(0)
        return tensor.to(self.device)

    def _extract_yolo_dining_evidence(self, frame_bgr: np.ndarray) -> Dict[str, Any]:
        """Extract COCO dining furniture/tableware evidence using YOLOv8n without training leakage."""
        if not self.enable_yolo_context or not self.yolo_model_path or not os.path.exists(self.yolo_model_path):
            return {"signal": 0.0, "chairs": 0, "tables": 0, "tableware": 0}
        try:
            if self._yolo_ctx_model is None:
                os.environ.setdefault(
                    "YOLO_CONFIG_DIR",
                    os.path.abspath(os.path.join(os.path.dirname(__file__), "..", "..", "..", "..", ".ultralytics")),
                )
                from ultralytics import YOLO
                self._yolo_ctx_model = YOLO(self.yolo_model_path)

            res = self._yolo_ctx_model.predict(
                source=frame_bgr,
                conf=0.15,
                classes=COCO_DINING_CONTEXT_CLASSES,
                imgsz=640,
                device="cuda" if self.device.type == "cuda" else "cpu",
                verbose=False,
            )
            chairs = tables = tableware = 0
            if res and len(res) > 0 and res[0].boxes is not None:
                for cls_id in res[0].boxes.cls.cpu().numpy().astype(int):
                    if cls_id == 56:
                        chairs += 1
                    elif cls_id == 60:
                        tables += 1
                    elif cls_id in (39, 40, 41, 42, 43, 44, 45):
                        tableware += 1

            # Require dining context cluster (>=1 dining table OR >=2 chairs OR chair+tableware)
            if tables >= 1 or chairs >= 2 or (chairs >= 1 and tableware >= 1):
                sig = min(0.65, 0.22 * tables + 0.08 * chairs + 0.06 * tableware)
            else:
                sig = 0.0
            return {"signal": round(sig, 4), "chairs": chairs, "tables": tables, "tableware": tableware}
        except Exception:
            return {"signal": 0.0, "chairs": 0, "tables": 0, "tableware": 0}

    @staticmethod
    def _is_near_duplicate(
        frame_bgr: np.ndarray,
        prev_thumb: Optional[np.ndarray],
        l1_threshold: float,
    ) -> Tuple[bool, np.ndarray]:
        """Compare resized 64x64 grayscale thumbnails to suppress static duplicates."""
        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        thumb = cv2.resize(gray, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        if prev_thumb is None or l1_threshold <= 0.0:
            return False, thumb
        diff = float(np.mean(np.abs(thumb - prev_thumb)))
        return diff < l1_threshold, thumb

    def extract_representative_frames(self, video_path: str) -> Tuple[List[Tuple[int, float, np.ndarray]], int, int, float]:
        """
        Sample frames cleanly across the full video duration while avoiding redundant
        near-duplicate consecutive samples. If a video is completely static, preserves up
        to `min_valid_frames` temporal checkpoints so static CCTV scenes remain evaluable.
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

            if total_frames > 0:
                step_frames = max(1, int(round(self.sample_interval_sec * fps)))
                candidate_indices = list(range(0, total_frames, step_frames))
                # Subsample evenly across the full clip if longer than max_sampled_frames * 2
                if len(candidate_indices) > self.max_sampled_frames * 2:
                    lin = np.linspace(0, total_frames - 1, num=self.max_sampled_frames * 2, dtype=int)
                    candidate_indices = sorted(set(int(x) for x in lin))
            else:
                candidate_indices = list(range(0, self.max_sampled_frames * 30, 30))

            kept: List[Tuple[int, float, np.ndarray]] = []
            fallback_static: List[Tuple[int, float, np.ndarray]] = []
            prev_thumb: Optional[np.ndarray] = None
            duplicates_skipped = 0

            for idx in candidate_indices:
                if total_frames > 0:
                    cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, frame = cap.read()
                if not ok or frame is None or frame.size == 0:
                    continue

                ts = round(idx / fps, 2)
                is_dup, thumb = self._is_near_duplicate(frame, prev_thumb, self.duplicate_l1_threshold)
                if len(fallback_static) < self.min_valid_frames:
                    fallback_static.append((idx, ts, frame))

                if is_dup:
                    duplicates_skipped += 1
                    continue

                prev_thumb = thumb
                kept.append((idx, ts, frame))
                if len(kept) >= self.max_sampled_frames:
                    break

            # Static CCTV fallback (e.g. empty still dining room): still keep evenly spaced frames
            if len(kept) < self.min_valid_frames and fallback_static:
                existing_idx = {k[0] for k in kept}
                for item in fallback_static:
                    if item[0] not in existing_idx:
                        kept.append(item)
                        existing_idx.add(item[0])
                        if len(kept) >= self.min_valid_frames:
                            break
                kept.sort(key=lambda x: x[0])

            return kept, duplicates_skipped, total_frames, round(duration_sec, 2)
        finally:
            cap.release()

    def classify_frame(self, frame_bgr: np.ndarray, frame_index: int = 0, timestamp_sec: float = 0.0) -> FrameScenePrediction:
        """Classify a single BGR image into RESTAURANT, NON_RESTAURANT, or UNCERTAIN."""
        if self._custom_predict_fn is not None:
            p_rest, p_non, clues = self._custom_predict_fn(frame_bgr)
            raw_signal = float(p_rest + p_non)
        else:
            tensor = self._preprocess_frame(frame_bgr)
            with torch.no_grad():
                logits = self.model(tensor)
                probs = torch.softmax(logits, dim=1)[0].detach().cpu().numpy()

            if self.inference_mode == "fine_tuned_checkpoint":
                p_rest = float(probs[0])
                p_non = float(probs[1])
                raw_signal = 1.0
                clues = [("fine_tuned_rest", round(p_rest, 3)), ("fine_tuned_non", round(p_non, 3))]
            else:
                rest_mass = float(np.sum(probs[self._rest_indices])) if self._rest_indices else 0.0
                non_mass = float(np.sum(probs[self._non_rest_indices])) if self._non_rest_indices else 0.0

                top_ids = np.argsort(probs)[::-1][:5]
                clues = [(self.categories[int(i)], round(float(probs[int(i)]), 3)) for i in top_ids]

                # Fuse COCO dining-furniture & tableware object evidence from YOLOv8n when available
                yolo_evidence = self._extract_yolo_dining_evidence(frame_bgr)
                if yolo_evidence["signal"] > 0.0:
                    rest_mass += yolo_evidence["signal"]
                    if yolo_evidence["chairs"] or yolo_evidence["tables"]:
                        clues.insert(0, (f"yolo_chairs({yolo_evidence['chairs']})_tables({yolo_evidence['tables']})", round(yolo_evidence["signal"], 3)))

                raw_signal = rest_mass + non_mass
                eps = 1e-6
                p_rest = rest_mass / (raw_signal + eps) if raw_signal > 0 else 0.5
                p_non = non_mass / (raw_signal + eps) if raw_signal > 0 else 0.5

        max_prob = max(p_rest, p_non)
        if (
            (self.inference_mode == "imagenet_semantic_baseline" and raw_signal < self.min_semantic_signal)
            or max_prob < self.frame_min_confidence
        ):
            label = SceneLabel.UNCERTAIN
        elif p_rest >= p_non:
            label = SceneLabel.RESTAURANT
        else:
            label = SceneLabel.NON_RESTAURANT

        return FrameScenePrediction(
            frame_index=int(frame_index),
            timestamp_sec=float(timestamp_sec),
            label=label,
            confidence=round(float(max_prob), 4),
            p_restaurant=round(float(p_rest), 4),
            p_non_restaurant=round(float(p_non), 4),
            raw_signal=round(float(raw_signal), 4),
            top_clues=clues,
        )

    def classify_video(self, video_path: str) -> VideoSceneClassification:
        """
        Classify an entire video by aggregating representative non-duplicate frames
        into a calibrated `RESTAURANT`, `NON_RESTAURANT`, or `UNCERTAIN` decision.
        """
        t0 = time.perf_counter()
        samples, dups_skipped, total_frames, duration_sec = self.extract_representative_frames(video_path)

        if len(samples) < self.min_valid_frames:
            return VideoSceneClassification(
                video_path=video_path,
                label=SceneLabel.UNCERTAIN,
                confidence=0.0,
                consistency=0.0,
                p_restaurant_mean=0.0,
                p_non_restaurant_mean=0.0,
                sampled_frames_evaluated=len(samples),
                duplicates_skipped=dups_skipped,
                total_video_frames=total_frames,
                video_duration_sec=duration_sec,
                backbone=self.backbone_name,
                inference_mode=self.inference_mode,
                uncertain_reason=f"Insufficient valid decoded frames ({len(samples)} < {self.min_valid_frames}).",
                processing_time_sec=round(time.perf_counter() - t0, 3),
                frame_predictions=[],
            )

        frame_preds = [self.classify_frame(fr, idx, ts) for idx, ts, fr in samples]
        mean_rest = float(np.mean([fp.p_restaurant for fp in frame_preds]))
        mean_non = float(np.mean([fp.p_non_restaurant for fp in frame_preds]))
        mean_signal = float(np.mean([fp.raw_signal for fp in frame_preds]))

        n = len(frame_preds)
        rest_votes = sum(1 for fp in frame_preds if fp.label == SceneLabel.RESTAURANT)
        non_votes = sum(1 for fp in frame_preds if fp.label == SceneLabel.NON_RESTAURANT)
        unc_votes = sum(1 for fp in frame_preds if fp.label == SceneLabel.UNCERTAIN)

        top_votes = max(rest_votes, non_votes)
        consistency = top_votes / n
        decisive_conf = max(mean_rest, mean_non)
        uncertain_ratio = unc_votes / n

        uncertain_reason: Optional[str] = None
        if self.inference_mode == "imagenet_semantic_baseline" and mean_signal < self.min_semantic_signal:
            final_label = SceneLabel.UNCERTAIN
            uncertain_reason = (
                f"Weak semantic visual signal ({mean_signal:.3f} < {self.min_semantic_signal:.3f})."
            )
        elif uncertain_ratio > 0.5:
            final_label = SceneLabel.UNCERTAIN
            uncertain_reason = f"Majority of sampled frames ({unc_votes}/{n}) were UNCERTAIN."
        elif consistency < self.video_min_consistency:
            final_label = SceneLabel.UNCERTAIN
            uncertain_reason = (
                f"Conflicting frame votes (consistency {consistency:.2f} < {self.video_min_consistency:.2f})."
            )
        elif decisive_conf < self.video_min_confidence:
            final_label = SceneLabel.UNCERTAIN
            uncertain_reason = (
                f"Low aggregated video confidence ({decisive_conf:.2f} < {self.video_min_confidence:.2f})."
            )
        else:
            final_label = SceneLabel.RESTAURANT if mean_rest >= mean_non else SceneLabel.NON_RESTAURANT

        return VideoSceneClassification(
            video_path=video_path,
            label=final_label,
            confidence=round(float(decisive_conf), 4),
            consistency=round(float(consistency), 4),
            p_restaurant_mean=round(float(mean_rest), 4),
            p_non_restaurant_mean=round(float(mean_non), 4),
            sampled_frames_evaluated=n,
            duplicates_skipped=dups_skipped,
            total_video_frames=total_frames,
            video_duration_sec=duration_sec,
            backbone=self.backbone_name,
            inference_mode=self.inference_mode,
            uncertain_reason=uncertain_reason,
            processing_time_sec=round(time.perf_counter() - t0, 3),
            frame_predictions=frame_preds,
        )

    @staticmethod
    def classify_with_vlm_optional(frame_bgr: np.ndarray) -> Dict[str, Any]:
        """
        Optional lightweight VLM zero-shot baseline comparison hook (CLIP via open_clip).
        Never required as a runtime dependency; returns explicit unavailable note if uninstalled.
        """
        try:
            import open_clip  # noqa: F401
        except ImportError:
            return {
                "available": False,
                "reason": "Optional package `open_clip` not installed; using torchvision ResNet/EfficientNet backbone cleanly offline/without external API fees.",
            }
        return {"available": True, "note": "open_clip installed and ready for zero-shot comparison."}


def main():
    import argparse
    parser = argparse.ArgumentParser(description="DineSight AI Phase 1 Step 1 - Scene Classifier CLI")
    parser.add_argument("--video", type=str, default=None, help="Single MP4 file path to classify")
    parser.add_argument("--manifest", type=str, default=None, help="Run across available videos in dataset/manifests/videos.json")
    parser.add_argument("--backbone", type=str, default="efficientnet_b0", choices=["efficientnet_b0", "resnet50"])
    parser.add_argument("--checkpoint", type=str, default=None, help="Optional fine-tuned 2-class checkpoint")
    parser.add_argument("--interval", type=float, default=2.0, help="Frame sampling interval in seconds")
    parser.add_argument("--output-json", type=str, default=None, help="Optional path to save classification JSON")
    args = parser.parse_args()

    clf = SceneClassifier(
        backbone=args.backbone,
        checkpoint_path=args.checkpoint,
        sample_interval_sec=args.interval,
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
        print("[SceneClassifier] No valid --video or --manifest targets found.")
        return

    outputs = []
    for vid, vp in targets:
        res = clf.classify_video(vp)
        outputs.append({"video_id": vid, **res.to_dict(include_frames=False)})
        print(
            f"{vid:24s} | {res.label:14s} | conf={res.confidence:.3f} | "
            f"cons={res.consistency:.2f} | frames={res.sampled_frames_evaluated} "
            f"(dups_skipped={res.duplicates_skipped}) | time={res.processing_time_sec:.2f}s"
            + (f" | note={res.uncertain_reason}" if res.uncertain_reason else "")
        )

    if args.output_json:
        os.makedirs(os.path.dirname(args.output_json) or ".", exist_ok=True)
        with open(args.output_json, "w", encoding="utf-8") as f:
            json.dump(outputs, f, indent=2)


if __name__ == "__main__":
    main()
