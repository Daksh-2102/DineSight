"""
DineSight AI - Phase 1 Step 1 Scene Classifier Unit Tests
=========================================================
Tests representative frame sampling, near-duplicate suppression,
checkpoint loading, video-level confidence/consistency aggregation,
UNCERTAIN abstention logic, and corrupted/missing video handling.
"""

import os
import tempfile
import unittest
import cv2
import numpy as np
import torch

from backend.app.core.intelligence.scene_classifier import (
    SceneClassifier,
    SceneLabel,
)


def _create_synthetic_video(path: str, num_frames: int = 30, fps: float = 10.0, static: bool = False) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (320, 240))
    for i in range(num_frames):
        frame = np.zeros((240, 320, 3), dtype=np.uint8)
        if static:
            cv2.rectangle(frame, (40, 40), (200, 180), (180, 120, 90), -1)
        else:
            x = (i * 15) % 240
            cv2.rectangle(frame, (x, 40), (x + 60, 180), (60 + (i * 7) % 180, 130, 210), -1)
        writer.write(frame)
    writer.release()


class TestSceneClassifier(unittest.TestCase):
    def test_01_missing_and_corrupted_video_handling(self):
        """Missing files and corrupt MP4s fail clearly without crashing."""
        clf = SceneClassifier(custom_predict_fn=lambda fr: (0.9, 0.1, []))
        with self.assertRaises(FileNotFoundError):
            clf.classify_video("nonexistent_restaurant_clip.mp4")

        fd, bad_path = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)
        try:
            with open(bad_path, "wb") as f:
                f.write(b"not_a_real_video_header_12345")
            with self.assertRaises(RuntimeError):
                clf.classify_video(bad_path)
        finally:
            if os.path.exists(bad_path):
                os.remove(bad_path)

    def test_02_duplicate_suppression_and_static_fallback(self):
        """Verify duplicate suppression skips static copies while preserving min_valid_frames."""
        fd, vid_path = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)
        try:
            _create_synthetic_video(vid_path, num_frames=40, fps=10.0, static=True)
            clf = SceneClassifier(
                sample_interval_sec=0.5,
                max_sampled_frames=8,
                min_valid_frames=3,
                duplicate_l1_threshold=0.01,
                custom_predict_fn=lambda fr: (0.88, 0.12, [("restaurant", 0.88)]),
            )
            res = clf.classify_video(vid_path)
            self.assertGreater(res.duplicates_skipped, 0)
            self.assertEqual(res.sampled_frames_evaluated, 3)
            self.assertEqual(res.label, SceneLabel.RESTAURANT)
            self.assertAlmostEqual(res.consistency, 1.0, places=2)
        finally:
            if os.path.exists(vid_path):
                os.remove(vid_path)

    def test_03_restaurant_and_non_restaurant_aggregation(self):
        """Verify diverse frames aggregate cleanly to RESTAURANT or NON_RESTAURANT."""
        fd, vid_path = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)
        try:
            _create_synthetic_video(vid_path, num_frames=50, fps=10.0, static=False)
            clf_rest = SceneClassifier(
                sample_interval_sec=0.5,
                max_sampled_frames=8,
                custom_predict_fn=lambda fr: (0.85, 0.15, [("dining_table", 0.85)]),
            )
            res_rest = clf_rest.classify_video(vid_path)
            self.assertEqual(res_rest.label, SceneLabel.RESTAURANT)
            self.assertGreaterEqual(res_rest.confidence, 0.80)
            self.assertEqual(res_rest.duplicates_skipped, 0)

            clf_non = SceneClassifier(
                sample_interval_sec=0.5,
                max_sampled_frames=8,
                custom_predict_fn=lambda fr: (0.12, 0.88, [("desk", 0.88)]),
            )
            res_non = clf_non.classify_video(vid_path)
            self.assertEqual(res_non.label, SceneLabel.NON_RESTAURANT)
            self.assertGreaterEqual(res_non.confidence, 0.85)
        finally:
            if os.path.exists(vid_path):
                os.remove(vid_path)

    def test_04_uncertain_on_conflict_or_low_confidence(self):
        """Conflicting votes or near-0.50 confidence trigger explicit UNCERTAIN abstention."""
        fd, vid_path = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)
        try:
            _create_synthetic_video(vid_path, num_frames=60, fps=10.0, static=False)

            # Alternating conflicting votes -> consistency ~0.5 < 0.65 -> UNCERTAIN
            counter = {"i": 0}
            def flip_fn(_fr):
                counter["i"] += 1
                return (0.90, 0.10, []) if counter["i"] % 2 == 0 else (0.10, 0.90, [])

            clf_conflict = SceneClassifier(
                sample_interval_sec=0.5,
                max_sampled_frames=8,
                custom_predict_fn=flip_fn,
            )
            res_conflict = clf_conflict.classify_video(vid_path)
            self.assertEqual(res_conflict.label, SceneLabel.UNCERTAIN)
            self.assertIn("Conflicting frame votes", res_conflict.uncertain_reason)

            # Low confidence near 0.52 -> UNCERTAIN
            clf_low = SceneClassifier(
                sample_interval_sec=0.5,
                max_sampled_frames=8,
                custom_predict_fn=lambda _fr: (0.52, 0.48, []),
            )
            res_low = clf_low.classify_video(vid_path)
            self.assertEqual(res_low.label, SceneLabel.UNCERTAIN)
        finally:
            if os.path.exists(vid_path):
                os.remove(vid_path)

    def test_05_fine_tuned_checkpoint_roundtrip(self):
        """Verify saving and loading a custom 2-class checkpoint works offline."""
        fd_ckpt, ckpt_path = tempfile.mkstemp(suffix=".pt")
        os.close(fd_ckpt)
        fd_vid, vid_path = tempfile.mkstemp(suffix=".mp4")
        os.close(fd_vid)
        try:
            model = SceneClassifier._build_model_head("efficientnet_b0", num_classes=2, pretrained=False)
            torch.save({"backbone": "efficientnet_b0", "model_state_dict": model.state_dict()}, ckpt_path)
            _create_synthetic_video(vid_path, num_frames=40, fps=10.0, static=False)

            clf = SceneClassifier(
                checkpoint_path=ckpt_path,
                sample_interval_sec=0.5,
                max_sampled_frames=5,
                device="cpu",
            )
            self.assertEqual(clf.inference_mode, "fine_tuned_checkpoint")
            res = clf.classify_video(vid_path)
            self.assertIn(res.label, (SceneLabel.RESTAURANT, SceneLabel.NON_RESTAURANT, SceneLabel.UNCERTAIN))
            self.assertEqual(res.sampled_frames_evaluated, 5)
        finally:
            for p in (ckpt_path, vid_path):
                if os.path.exists(p):
                    os.remove(p)

    def test_06_optional_vlm_hook_graceful(self):
        """VLM hook returns clean dictionary regardless of whether open_clip is installed."""
        info = SceneClassifier.classify_with_vlm_optional(np.zeros((64, 64, 3), dtype=np.uint8))
        self.assertIsInstance(info, dict)
        self.assertIn("available", info)


if __name__ == "__main__":
    unittest.main(verbosity=2)
