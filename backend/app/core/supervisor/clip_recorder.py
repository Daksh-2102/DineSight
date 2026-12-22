"""
DineSight AI - Phase 2 / Module 1: Event-Triggered Clip Recorder
================================================================
Maintains a rolling frame ring buffer, saves browser-playable MP4 clips with configurable
pre/post duration, suppresses duplicate clips for repeated detections within a window,
extracts thumbnails, computes SHA-256 checksums, and guards disk space (FR-14, FR-59, FR-60).
"""

from collections import deque
from datetime import datetime, timedelta
import hashlib
import os
import shutil
import subprocess
import threading
import uuid
from typing import Any, Deque, Dict, List, Optional, Tuple
import cv2
import numpy as np


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


class EventClipRecorder:
    """Rolling frame buffer + deduplicated event-triggered MP4 clip writer."""

    def __init__(
        self,
        clips_dir: str = "data/clips",
        pre_seconds: float = 3.0,
        post_seconds: float = 2.0,
        buffer_fps: float = 6.0,
        dedup_window_sec: float = 8.0,
        min_free_disk_mb: int = 256,
        use_ffmpeg_h264: bool = True,
    ):
        self.clips_dir = clips_dir
        self.thumbs_dir = os.path.join(clips_dir, "thumbs")
        self.pre_seconds = max(0.5, float(pre_seconds))
        self.post_seconds = max(0.0, float(post_seconds))
        self.buffer_fps = max(1.0, float(buffer_fps))
        self.dedup_window_sec = max(0.0, float(dedup_window_sec))
        self.min_free_disk_mb = max(32, int(min_free_disk_mb))
        self.use_ffmpeg_h264 = bool(use_ffmpeg_h264)

        max_len = max(10, int(round((self.pre_seconds + self.post_seconds + 2.0) * self.buffer_fps)))
        self._buffer: Deque[Tuple[float, np.ndarray]] = deque(maxlen=max_len)
        self._recent_clips: Dict[Tuple[str, str], Tuple[float, Dict[str, Any]]] = {}
        self._lock = threading.Lock()
        self.storage_low_paused: bool = False

    def check_disk_ok(self) -> bool:
        """Stop clip recording gracefully if free space drops below threshold (FR-60)."""
        os.makedirs(self.clips_dir, exist_ok=True)
        try:
            usage = shutil.disk_usage(self.clips_dir)
            free_mb = usage.free / (1024 * 1024)
            self.storage_low_paused = free_mb < self.min_free_disk_mb
            return not self.storage_low_paused
        except Exception:
            return True

    def push_frame(self, frame: np.ndarray, video_time_sec: float) -> None:
        if frame is None or frame.size == 0:
            return
        with self._lock:
            self._buffer.append((float(video_time_sec), frame.copy()))

    def _find_duplicate_clip(
        self,
        camera_id: str,
        dedup_scope: Optional[str],
        ref_time_sec: float,
    ) -> Optional[Dict[str, Any]]:
        if not dedup_scope or self.dedup_window_sec <= 0.0:
            return None
        key = (camera_id, dedup_scope)
        prev = self._recent_clips.get(key)
        if prev is not None and abs(ref_time_sec - prev[0]) < self.dedup_window_sec:
            meta = dict(prev[1])
            meta["reused_existing"] = True
            return meta
        return None

    def _transcode_h264_if_available(self, raw_mp4: str) -> str:
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            try:
                import imageio_ffmpeg
                ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
            except Exception:
                ffmpeg_bin = None
        if not (self.use_ffmpeg_h264 and ffmpeg_bin):
            return raw_mp4
        h264_tmp = raw_mp4.replace(".mp4", "_h264.mp4")
        try:
            res = subprocess.run(
                [
                    ffmpeg_bin,
                    "-y",
                    "-i",
                    raw_mp4,
                    "-c:v",
                    "libx264",
                    "-preset",
                    "ultrafast",
                    "-pix_fmt",
                    "yuv420p",
                    "-movflags",
                    "+faststart",
                    h264_tmp,
                ],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=20,
                check=False,
            )
            if res.returncode == 0 and os.path.exists(h264_tmp) and os.path.getsize(h264_tmp) > 0:
                os.replace(h264_tmp, raw_mp4)
            elif os.path.exists(h264_tmp):
                os.remove(h264_tmp)
        except Exception:
            if os.path.exists(h264_tmp):
                try:
                    os.remove(h264_tmp)
                except OSError:
                    pass
        return raw_mp4

    def save_clip_from_buffer(
        self,
        camera_id: str,
        session_id: str,
        event_ts: datetime,
        retention_class: str = "routine",
        extra_frames: Optional[List[np.ndarray]] = None,
        dedup_scope: Optional[str] = None,
        ref_time_sec: Optional[float] = None,
    ) -> Optional[Dict[str, Any]]:
        """
        Write buffered frames (+ optional extra frames) to an MP4 clip with checksum and thumbnails.
        Suppresses duplicate clips when called repeatedly within `dedup_window_sec`.
        """
        if not self.check_disk_ok():
            return None

        time_ref = float(ref_time_sec) if ref_time_sec is not None else event_ts.timestamp()
        dup = self._find_duplicate_clip(camera_id, dedup_scope, time_ref)
        if dup is not None:
            return dup

        with self._lock:
            frames = [f for _t, f in self._buffer]
        if extra_frames:
            frames.extend([f for f in extra_frames if f is not None and f.size > 0])
        if not frames:
            return None

        os.makedirs(self.clips_dir, exist_ok=True)
        os.makedirs(self.thumbs_dir, exist_ok=True)

        clip_id = f"clip_{uuid.uuid4().hex[:14]}"
        safe_cam = "".join(c if c.isalnum() or c in "-_" else "_" for c in camera_id)[:24]
        out_path = os.path.join(self.clips_dir, f"{safe_cam}_{clip_id}.mp4")

        h, w = frames[0].shape[:2]
        writer = cv2.VideoWriter(
            out_path,
            cv2.VideoWriter_fourcc(*"mp4v"),
            self.buffer_fps,
            (w, h),
        )
        try:
            for fr in frames:
                if fr.shape[:2] != (h, w):
                    fr = cv2.resize(fr, (w, h))
                writer.write(fr)
        finally:
            writer.release()

        if not os.path.exists(out_path) or os.path.getsize(out_path) == 0:
            return None

        self._transcode_h264_if_available(out_path)
        checksum = _file_sha256(out_path)
        size_bytes = os.path.getsize(out_path)

        thumb_indices = sorted({0, len(frames) // 2, len(frames) - 1})
        thumbs: List[str] = []
        for idx in thumb_indices:
            t_path = os.path.join(self.thumbs_dir, f"{clip_id}_t{idx}.jpg")
            cv2.imwrite(t_path, frames[idx], [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            thumbs.append(t_path.replace("\\", "/"))

        dur = round(len(frames) / self.buffer_fps, 2)
        meta = {
            "clip_id": clip_id,
            "camera_id": camera_id,
            "session_id": session_id,
            "start_ts": event_ts - timedelta(seconds=min(self.pre_seconds, dur)),
            "end_ts": event_ts,
            "duration_sec": dur,
            "file_path": out_path.replace("\\", "/"),
            "sha256_checksum": checksum,
            "file_size_bytes": size_bytes,
            "retention_class": retention_class,
            "thumbnails": thumbs,
            "reused_existing": False,
        }
        if dedup_scope and self.dedup_window_sec > 0.0:
            self._recent_clips[(camera_id, dedup_scope)] = (time_ref, meta)
        return meta

    def save_clip_from_video_window(
        self,
        video_path: str,
        camera_id: str,
        session_id: str,
        center_time_sec: float,
        event_ts: datetime,
        retention_class: str = "routine",
        dedup_scope: Optional[str] = None,
    ) -> Optional[Dict[str, Any]]:
        """Extract [center - pre, center + post] directly from a recorded MP4 with dedup guard."""
        if not os.path.exists(video_path) or not self.check_disk_ok():
            return None

        dup = self._find_duplicate_clip(camera_id, dedup_scope, center_time_sec)
        if dup is not None:
            return dup

        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            return None
        try:
            fps = float(cap.get(cv2.CAP_PROP_FPS) or 6.0) or 6.0
            start_sec = max(0.0, center_time_sec - self.pre_seconds)
            end_sec = center_time_sec + self.post_seconds
            start_frame = int(start_sec * fps)
            max_frames = max(4, int(round((end_sec - start_sec) * fps)))
            cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)
            frames: List[np.ndarray] = []
            for _ in range(min(max_frames, 90)):
                ok, fr = cap.read()
                if not ok or fr is None or fr.size == 0:
                    break
                frames.append(fr)
        finally:
            cap.release()

        if not frames:
            return None

        with self._lock:
            self._buffer.clear()
            for fr in frames:
                self._buffer.append((center_time_sec, fr))
            self.buffer_fps = max(1.0, fps if fps <= 30.0 else 15.0)
        return self.save_clip_from_buffer(
            camera_id=camera_id,
            session_id=session_id,
            event_ts=event_ts,
            retention_class=retention_class,
            dedup_scope=dedup_scope,
            ref_time_sec=center_time_sec,
        )
