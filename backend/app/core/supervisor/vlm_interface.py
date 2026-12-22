"""
DineSight AI - Phase 2.2: Switchable Asynchronous Local VLM Interface (FR-15, FR-16)
===================================================================================
Supports real local HuggingFace VLM inference (`HuggingFaceTB/SmolVLM-256M-Instruct`)
plus dependency-injected stubs for testing:
- Analyzes selected event clips / keyframes asynchronously via ThreadPoolExecutor
- Disabled and local-only by default (`cloud_enabled=False`)
- Enforces hourly call budget and strict failure isolation (`status="error_isolated"`)
- Outputs model-generated scene, body-language, customer-behaviour & incident hypotheses
  without ever overwriting deterministic rule fields or evidence.
"""

from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import dataclass
import os
import threading
import time
from typing import Any, Callable, Dict, List, Optional
import cv2


DEFAULT_LOCAL_VLM_MODEL = os.getenv("DINESIGHT_VLM_MODEL", "HuggingFaceTB/SmolVLM-256M-Instruct")


class LocalSmolVLMEngine:
    """Thread-safe lazy loader for local SmolVLM-256M-Instruct inference."""

    _lock = threading.Lock()
    _processor = None
    _model = None
    _loaded_model_id: Optional[str] = None

    @classmethod
    def get_pipeline(cls, model_id: str = DEFAULT_LOCAL_VLM_MODEL):
        with cls._lock:
            if cls._model is not None and cls._loaded_model_id == model_id:
                return cls._processor, cls._model

            import torch
            from transformers import AutoModelForImageTextToText, AutoProcessor

            # Prefer cached local snapshot so backend runs work cleanly without external internet
            try:
                processor = AutoProcessor.from_pretrained(model_id, local_files_only=True)
                model = AutoModelForImageTextToText.from_pretrained(
                    model_id,
                    torch_dtype=torch.float32,
                    local_files_only=True,
                )
            except Exception:
                processor = AutoProcessor.from_pretrained(model_id)
                model = AutoModelForImageTextToText.from_pretrained(
                    model_id,
                    torch_dtype=torch.float32,
                )

            model.eval()
            cls._processor = processor
            cls._model = model
            cls._loaded_model_id = model_id
            return cls._processor, cls._model

    @classmethod
    def infer_keyframes(
        cls,
        clip_path: str,
        event_type: str,
        zone_label: Optional[str] = None,
        keyframes: Optional[List[Any]] = None,
        model_id: str = DEFAULT_LOCAL_VLM_MODEL,
        max_new_tokens: int = 80,
    ) -> Dict[str, Any]:
        """Run local VLM over up to 2 sampled clip keyframes for fast CPU scene & behaviour insight."""
        import torch
        from PIL import Image

        frames = list(keyframes or [])[:2]
        if not frames and clip_path and os.path.exists(clip_path):
            frames = VLMDescriptionAdapter.sample_keyframes(clip_path, max_frames=2)
        if not frames:
            raise RuntimeError("No valid video keyframes available for VLM inspection.")

        pil_images = [Image.fromarray(cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)) for fr in frames]
        processor, model = cls.get_pipeline(model_id)

        content = [{"type": "image"} for _ in pil_images]
        prompt_text = (
            "You are a restaurant operations supervisor assistant. Observe these sequential CCTV frames "
            f"(context: {event_type}" + (f" at {zone_label}" if zone_label else "") + "). "
            "Briefly describe in 2-3 factual sentences: (1) visible restaurant activity and dining setup, "
            "(2) people's body language and posture (seated dining, staff serving, or raised arms/physical conflict), "
            "and (3) any unusual event, crowding, or safety concern."
        )
        content.append({"type": "text", "text": prompt_text})

        messages = [{"role": "user", "content": content}]
        text_prompt = processor.apply_chat_template(messages, add_generation_prompt=True)
        try:
            inputs = processor(
                text=text_prompt,
                images=pil_images,
                do_image_splitting=False,
                return_tensors="pt",
            )
        except TypeError:
            inputs = processor(text=text_prompt, images=pil_images, return_tensors="pt")

        with torch.no_grad():
            generated_ids = model.generate(
                **inputs,
                max_new_tokens=max_new_tokens,
                do_sample=False,
                repetition_penalty=1.18,
            )

        prompt_len = inputs["input_ids"].shape[1]
        out_tokens = generated_ids[:, prompt_len:]
        decoded = processor.batch_decode(out_tokens, skip_special_tokens=True)[0].strip()
        return {
            "description": decoded,
            "confidence": 0.72,
        }


@dataclass
class VLMClipDescription:
    enabled: bool
    status: str  # disabled | budget_exhausted | completed | error_isolated | unavailable
    model_name: str
    model_version: str
    model_generated: bool
    description: Optional[str]
    confidence: Optional[float]
    latency_ms: float
    error: Optional[str] = None


class VLMDescriptionAdapter:
    """Budgeted, failure-isolated, async-capable local VLM adapter."""

    def __init__(
        self,
        enabled: bool = False,
        hourly_cap: int = 20,
        local_only: bool = True,
        cloud_enabled: bool = False,
        use_local_smolvlm: bool = False,
        model_name: str = "SmolVLM-256M-Instruct",
        model_version: str = "hf-local-v1",
        inference_fn: Optional[Callable[..., Any]] = None,
    ):
        self.enabled = bool(enabled)
        self.hourly_cap = max(1, int(hourly_cap))
        self.local_only = bool(local_only)
        self.cloud_enabled = bool(cloud_enabled) if not self.local_only else False
        self.use_local_smolvlm = bool(use_local_smolvlm)
        self.model_name = model_name
        self.model_version = model_version
        if inference_fn is not None:
            self._inference_fn = inference_fn
        elif self.use_local_smolvlm:
            self._inference_fn = LocalSmolVLMEngine.infer_keyframes
        else:
            self._inference_fn = None
        self._call_timestamps: List[float] = []
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="dinesight-vlm")

    def _remaining_budget(self) -> int:
        cutoff = time.time() - 3600.0
        self._call_timestamps = [t for t in self._call_timestamps if t >= cutoff]
        return max(0, self.hourly_cap - len(self._call_timestamps))

    @staticmethod
    def sample_keyframes(clip_path: str, max_frames: int = 3) -> List[Any]:
        """Extract evenly spaced reduced-resolution keyframes from an event clip."""
        frames: List[Any] = []
        cap = cv2.VideoCapture(clip_path)
        if not cap.isOpened():
            return frames
        try:
            total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0)
            if total <= 0:
                return frames
            picks = sorted({min(total - 1, int(round(i * (total - 1) / max(1, max_frames - 1)))) for i in range(max_frames)})
            for idx in picks:
                cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
                ok, fr = cap.read()
                if ok and fr is not None and fr.size > 0:
                    frames.append(cv2.resize(fr, (448, 252)))
        finally:
            cap.release()
        return frames

    def describe_clip(
        self,
        clip_path: str,
        event_type: str,
        zone_label: Optional[str] = None,
        keyframes: Optional[List[Any]] = None,
    ) -> VLMClipDescription:
        """Analyze one selected event clip synchronously with full exception isolation."""
        if not self.enabled:
            return VLMClipDescription(
                enabled=False,
                status="disabled",
                model_name=self.model_name,
                model_version=self.model_version,
                model_generated=True,
                description=None,
                confidence=None,
                latency_ms=0.0,
            )

        if self._remaining_budget() <= 0:
            return VLMClipDescription(
                enabled=True,
                status="budget_exhausted",
                model_name=self.model_name,
                model_version=self.model_version,
                model_generated=True,
                description=None,
                confidence=None,
                latency_ms=0.0,
            )

        t0 = time.perf_counter()
        if self._inference_fn is not None:
            try:
                self._call_timestamps.append(time.time())
                sampled = keyframes if keyframes is not None else self.sample_keyframes(clip_path)
                out = self._inference_fn(
                    clip_path=clip_path,
                    event_type=event_type,
                    zone_label=zone_label,
                    keyframes=sampled,
                )
                if isinstance(out, dict):
                    raw_text = str(out.get("description", ""))
                    conf_val = out.get("confidence")
                    conf_float = round(float(conf_val), 3) if conf_val is not None else None
                else:
                    raw_text = str(out)
                    conf_float = 0.70
                return VLMClipDescription(
                    enabled=True,
                    status="completed",
                    model_name=self.model_name,
                    model_version=self.model_version,
                    model_generated=True,
                    description=f"[Model-generated VLM insight - verify visually] {raw_text}",
                    confidence=conf_float,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                )
            except Exception as exc:
                return VLMClipDescription(
                    enabled=True,
                    status="error_isolated",
                    model_name=self.model_name,
                    model_version=self.model_version,
                    model_generated=True,
                    description=None,
                    confidence=None,
                    latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
                    error=str(exc),
                )

        return VLMClipDescription(
            enabled=True,
            status="unavailable",
            model_name=self.model_name,
            model_version=self.model_version,
            model_generated=True,
            description=None,
            confidence=None,
            latency_ms=round((time.perf_counter() - t0) * 1000.0, 2),
        )

    def analyze_clip_async(
        self,
        clip_path: str,
        event_type: str,
        zone_label: Optional[str] = None,
        keyframes: Optional[List[Any]] = None,
        on_complete: Optional[Callable[[VLMClipDescription], None]] = None,
    ) -> Future:
        """Queue asynchronous clip description without blocking pipeline execution."""
        def _job() -> VLMClipDescription:
            res = self.describe_clip(
                clip_path=clip_path,
                event_type=event_type,
                zone_label=zone_label,
                keyframes=keyframes,
            )
            if on_complete is not None:
                try:
                    on_complete(res)
                except Exception:
                    pass
            return res

        return self._executor.submit(_job)
