"""
DineSight AI - Phase 1 Step 2 Occupancy Classifier Unit Tests
=============================================================
Tests restaurant scene gating, waiter/manager exclusion from customer counts,
temporal hysteresis smoothing against 1-frame transients, dark/obstructed
frame UNCERTAIN handling, UNKNOWN role abstention, and error handling.
"""

import os
import tempfile
import unittest
import cv2
import numpy as np

from backend.app.core.intelligence.occupancy_classifier import (
    OccupancyClassifier,
    OccupancyLabel,
    PersonRoleHint,
)
from backend.app.core.intelligence.scene_classifier import (
    SceneLabel,
    VideoSceneClassification,
)


def _create_textured_video(
    path: str,
    num_frames: int = 30,
    fps: float = 10.0,
    dark: bool = False,
) -> None:
    fourcc = cv2.VideoWriter_fourcc(*"mp4v")
    writer = cv2.VideoWriter(path, fourcc, fps, (320, 240))
    rng = np.random.default_rng(42)
    for i in range(num_frames):
        if dark:
            frame = np.full((240, 320, 3), 5, dtype=np.uint8)
        else:
            # Rich indoor texture so brightness & edge/blur checks pass cleanly
            frame = rng.integers(80, 180, size=(240, 320, 3), dtype=np.uint8)
            x = (i * 10) % 240
            cv2.rectangle(frame, (x, 60), (x + 50, 190), (220, 210, 190), 2)
        writer.write(frame)
    writer.release()


def _fake_scene(label: str) -> VideoSceneClassification:
    return VideoSceneClassification(
        video_path="synthetic.mp4",
        label=label,
        confidence=0.95,
        consistency=1.0,
        p_restaurant_mean=0.95 if label == SceneLabel.RESTAURANT else 0.05,
        p_non_restaurant_mean=0.05 if label == SceneLabel.RESTAURANT else 0.95,
        sampled_frames_evaluated=5,
        duplicates_skipped=0,
        total_video_frames=30,
        video_duration_sec=3.0,
        backbone="efficientnet_b0",
        inference_mode="custom_callable",
    )


class TestOccupancyClassifier(unittest.TestCase):
    def test_01_scene_gate_skips_non_restaurant_and_uncertain(self):
        """Step 2 returns NOT_APPLICABLE on NON_RESTAURANT and UNCERTAIN when gated."""
        clf = OccupancyClassifier(custom_track_fn=lambda _fr: [])

        res_non = clf.classify_video("unused.mp4", scene_result=_fake_scene(SceneLabel.NON_RESTAURANT))
        self.assertEqual(res_non.label, OccupancyLabel.NOT_APPLICABLE)

        res_unc = clf.classify_video(
            "unused.mp4",
            scene_result=_fake_scene(SceneLabel.UNCERTAIN),
            allow_uncertain_scene=False,
        )
        self.assertEqual(res_unc.label, OccupancyLabel.UNCERTAIN)

    def test_02_empty_and_staff_only_remain_empty(self):
        """Dining area with 0 people or only WAITER/MANAGER roles stays EMPTY."""
        fd, vid_path = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)
        try:
            _create_textured_video(vid_path, num_frames=30, fps=10.0)

            # Case A: Zero people detected
            clf_empty = OccupancyClassifier(
                sample_interval_sec=0.5,
                max_sampled_frames=6,
                custom_track_fn=lambda _fr: [],
            )
            res_empty = clf_empty.classify_video(vid_path, scene_result=_fake_scene(SceneLabel.RESTAURANT))
            self.assertEqual(res_empty.label, OccupancyLabel.EMPTY)
            self.assertEqual(res_empty.max_customer_count, 0)

            # Case B: 1 waiter + 1 manager cleaning empty room -> still EMPTY
            def staff_tracks(_fr):
                return [
                    {"track_id": 10, "class_id": 0, "confidence": 0.90, "bbox": [30, 40, 90, 200], "center": (60, 120)},
                    {"track_id": 11, "class_id": 0, "confidence": 0.88, "bbox": [150, 40, 210, 200], "center": (180, 120)},
                ]

            def staff_roles(_fr, trk, _hist):
                return (PersonRoleHint.WAITER, 0.92) if trk["track_id"] == 10 else (PersonRoleHint.MANAGER, 0.89)

            clf_staff = OccupancyClassifier(
                sample_interval_sec=0.5,
                max_sampled_frames=6,
                custom_track_fn=staff_tracks,
                role_classifier_fn=staff_roles,
            )
            res_staff = clf_staff.classify_video(vid_path, scene_result=_fake_scene(SceneLabel.RESTAURANT))
            self.assertEqual(res_staff.label, OccupancyLabel.EMPTY)
            self.assertEqual(res_staff.max_customer_count, 0)
            self.assertEqual(res_staff.unique_staff_track_ids_excluded, 2)
        finally:
            if os.path.exists(vid_path):
                os.remove(vid_path)

    def test_03_sustained_customers_vs_one_frame_transient(self):
        """Sustained customer tracks confirm NON_EMPTY; single-frame spike stays EMPTY."""
        fd, vid_path = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)
        try:
            _create_textured_video(vid_path, num_frames=40, fps=10.0)

            # Sustained stationary track across frames -> provisional CUSTOMER -> NON_EMPTY
            clf_cust = OccupancyClassifier(
                sample_interval_sec=0.5,
                max_sampled_frames=8,
                custom_track_fn=lambda _fr: [
                    {"track_id": 1, "class_id": 0, "confidence": 0.85, "bbox": [80, 70, 150, 190], "center": (115, 130)}
                ],
            )
            res_cust = clf_cust.classify_video(vid_path, scene_result=_fake_scene(SceneLabel.RESTAURANT))
            self.assertEqual(res_cust.label, OccupancyLabel.NON_EMPTY)
            self.assertEqual(res_cust.max_customer_count, 1)
            self.assertEqual(res_cust.extensible_occupancy_level, "OCCUPIED_NON_EMPTY")

            # Isolated 1-frame transient customer spike (frame #2 only out of 8) -> filtered to EMPTY
            calls = {"i": 0}
            def spike_tracks(_fr):
                calls["i"] += 1
                if calls["i"] == 2:
                    return [{"track_id": 5, "class_id": 0, "confidence": 0.82, "bbox": [50, 60, 110, 180], "center": (80, 120)}]
                return []

            clf_spike = OccupancyClassifier(
                sample_interval_sec=0.5,
                max_sampled_frames=8,
                confirm_consecutive_frames=2,
                custom_track_fn=spike_tracks,
                role_classifier_fn=lambda _f, _t, _h: (PersonRoleHint.CUSTOMER, 0.85),
            )
            res_spike = clf_spike.classify_video(vid_path, scene_result=_fake_scene(SceneLabel.RESTAURANT))
            self.assertEqual(res_spike.label, OccupancyLabel.EMPTY)
            self.assertIn("Filtered 1 transient", res_spike.uncertain_reason or "")
        finally:
            if os.path.exists(vid_path):
                os.remove(vid_path)

    def test_04_dark_obstructed_and_unknown_role_return_uncertain(self):
        """Obstructed/dark frames or all-UNKNOWN detections trigger explicit UNCERTAIN."""
        fd_dark, dark_path = tempfile.mkstemp(suffix=".mp4")
        os.close(fd_dark)
        fd_clear, clear_path = tempfile.mkstemp(suffix=".mp4")
        os.close(fd_clear)
        try:
            _create_textured_video(dark_path, num_frames=25, fps=10.0, dark=True)
            _create_textured_video(clear_path, num_frames=25, fps=10.0, dark=False)

            clf_dark = OccupancyClassifier(
                sample_interval_sec=0.5,
                max_sampled_frames=5,
                custom_track_fn=lambda _fr: [],
            )
            res_dark = clf_dark.classify_video(dark_path, scene_result=_fake_scene(SceneLabel.RESTAURANT))
            self.assertEqual(res_dark.label, OccupancyLabel.UNCERTAIN)
            self.assertIn("visibility", (res_dark.uncertain_reason or "").lower())

            clf_unk = OccupancyClassifier(
                sample_interval_sec=0.5,
                max_sampled_frames=5,
                custom_track_fn=lambda _fr: [
                    {"track_id": 9, "class_id": 0, "confidence": 0.42, "bbox": [40, 50, 100, 170], "center": (70, 110)}
                ],
                role_classifier_fn=lambda _f, _t, _h: (PersonRoleHint.UNKNOWN, 0.40),
            )
            res_unk = clf_unk.classify_video(clear_path, scene_result=_fake_scene(SceneLabel.RESTAURANT))
            self.assertEqual(res_unk.label, OccupancyLabel.UNCERTAIN)
            self.assertIn("UNKNOWN", res_unk.uncertain_reason or "")
        finally:
            for p in (dark_path, clear_path):
                if os.path.exists(p):
                    os.remove(p)

    def test_05_missing_and_corrupted_video_errors(self):
        """Missing files raise FileNotFoundError and corrupt headers raise RuntimeError."""
        clf = OccupancyClassifier(custom_track_fn=lambda _fr: [])
        with self.assertRaises(FileNotFoundError):
            clf.classify_video("missing_restaurant_clip.mp4")

        fd, bad_path = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)
        try:
            with open(bad_path, "wb") as f:
                f.write(b"invalid_mp4_payload")
            with self.assertRaises(RuntimeError):
                clf.classify_video(bad_path)
        finally:
            if os.path.exists(bad_path):
                os.remove(bad_path)


if __name__ == "__main__":
    unittest.main(verbosity=2)
