"""
DineSight AI - Phase 1 Step 4 Role Classifier & Dataset Tests
=============================================================
Tests person crop extraction, anti-shortcut multi-cue conservatism,
TrackRoleAggregator temporal smoothing and UNKNOWN abstention, 4-class
crop checkpoint round-trip, OccupancyClassifier role integration, and error handling.
"""

import os
import tempfile
import unittest
import numpy as np
import torch

from backend.app.core.intelligence.occupancy_classifier import (
    OccupancyClassifier,
    OccupancyLabel,
)
from backend.app.core.intelligence.role_classifier import (
    ROLE_CLASS_ORDER,
    PersonRole,
    RoleClassifier,
    TrackRoleAggregator,
)
from evaluation.evaluate_roles import evaluate_verified_crop_csv


class TestRoleClassifier(unittest.TestCase):
    def test_01_crop_extraction_and_tiny_sliver_unknown(self):
        """Crop extraction safely clips to frame bounds and abstains on degenerate/tiny crops."""
        frame = np.full((240, 320, 3), 120, dtype=np.uint8)
        crop, meta = RoleClassifier.extract_person_crop(frame, [-10, 20, 60, 180])
        self.assertTrue(meta["valid"])
        self.assertIsNotNone(crop)
        self.assertGreater(crop.shape[0], 100)

        clf = RoleClassifier()
        tiny_obs = clf.classify_person_crop(
            frame,
            {"track_id": 1, "bbox": [5, 5, 14, 16], "confidence": 0.90},
            {"observations": 5},
        )
        self.assertEqual(tiny_obs.predicted_role, PersonRole.UNKNOWN)

        bad_obs = clf.classify_person_crop(
            frame,
            {"track_id": 2, "bbox": [50, 50, 50, 90], "confidence": 0.90},
        )
        self.assertEqual(bad_obs.predicted_role, PersonRole.UNKNOWN)

    def test_02_anti_shortcut_policy_and_no_manager_guess(self):
        """Standing near tableware alone or brief 1-frame track does not predict WAITER or MANAGER."""
        frame = np.full((360, 640, 3), 140, dtype=np.uint8)
        clf = RoleClassifier()

        # Standing still near tableware in a single observation -> UNKNOWN (not WAITER, not MANAGER)
        obs = clf.classify_person_crop(
            frame,
            {"track_id": 7, "bbox": [100, 50, 180, 260], "confidence": 0.85},
            {
                "observations": 1,
                "mean_norm_displacement": 0.0,
                "spatial_span_norm": 0.0,
                "tableware_tracks": [{"bbox": [190, 200, 220, 230]}],
                "frame_diag": 734.0,
            },
        )
        self.assertEqual(obs.predicted_role, PersonRole.UNKNOWN)
        self.assertEqual(obs.probs[PersonRole.MANAGER], 0.0)

        # Stationary seated multi-frame track -> leans CUSTOMER rather than false WAITER
        seated_obs = clf.classify_person_crop(
            frame,
            {"track_id": 8, "bbox": [200, 140, 310, 300], "confidence": 0.88},
            {
                "observations": 4,
                "mean_norm_displacement": 0.01,
                "spatial_span_norm": 0.02,
                "tableware_tracks": [{"bbox": [240, 230, 270, 260]}],
                "frame_diag": 734.0,
            },
        )
        self.assertEqual(seated_obs.predicted_role, PersonRole.CUSTOMER)

    def test_03_track_role_aggregator_smoothing_and_abstention(self):
        """TrackRoleAggregator enforces min_observations, min_confidence, and min_margin."""
        agg = TrackRoleAggregator(min_observations=2, min_confidence=0.58, min_margin=0.12)

        # Single observation -> UNKNOWN
        agg.update(1, {PersonRole.WAITER: 0.90, PersonRole.CUSTOMER: 0.05, PersonRole.UNKNOWN: 0.05})
        s1 = agg.summarize(1, raw_track_id=1)
        self.assertEqual(s1.final_role, PersonRole.UNKNOWN)

        # Multi-frame confident waiter
        agg.update(2, {PersonRole.WAITER: 0.80, PersonRole.CUSTOMER: 0.12, PersonRole.UNKNOWN: 0.08})
        agg.update(2, {PersonRole.WAITER: 0.76, PersonRole.CUSTOMER: 0.14, PersonRole.UNKNOWN: 0.10})
        s2 = agg.summarize(2, raw_track_id=2)
        self.assertEqual(s2.final_role, PersonRole.WAITER)
        self.assertGreaterEqual(s2.confidence, 0.75)

        # Ambiguous tie between customer and waiter -> UNKNOWN
        agg.update(3, {PersonRole.WAITER: 0.48, PersonRole.CUSTOMER: 0.46, PersonRole.UNKNOWN: 0.06})
        agg.update(3, {PersonRole.WAITER: 0.45, PersonRole.CUSTOMER: 0.47, PersonRole.UNKNOWN: 0.08})
        s3 = agg.summarize(3, raw_track_id=3)
        self.assertEqual(s3.final_role, PersonRole.UNKNOWN)
        self.assertIn("Confidence", (s3.uncertainty_reason or "").title())

    def test_04_checkpoint_roundtrip_and_occupancy_integration(self):
        """4-class crop checkpoint loads offline and RoleClassifier integrates with OccupancyClassifier."""
        fd, ckpt_path = tempfile.mkstemp(suffix=".pt")
        os.close(fd)
        try:
            model = RoleClassifier._build_crop_head("efficientnet_b0", num_classes=4, pretrained=False)
            torch.save(
                {
                    "backbone": "efficientnet_b0",
                    "classes": list(ROLE_CLASS_ORDER),
                    "model_state_dict": model.state_dict(),
                },
                ckpt_path,
            )
            clf = RoleClassifier(checkpoint_path=ckpt_path, device="cpu")
            self.assertEqual(clf.inference_mode, "fine_tuned_checkpoint")

            frame = np.full((240, 320, 3), 128, dtype=np.uint8)
            obs = clf.classify_person_crop(frame, {"track_id": 1, "bbox": [40, 30, 120, 210], "confidence": 0.9})
            self.assertIn(obs.predicted_role, ROLE_CLASS_ORDER)

            # Verify adapter cleanly plugs into OccupancyClassifier
            occ = OccupancyClassifier(
                role_classifier_fn=clf.as_occupancy_role_fn(),
                custom_track_fn=lambda _fr: [],
            )
            self.assertEqual(occ.role_inference_mode, "step4_role_classifier")
        finally:
            if os.path.exists(ckpt_path):
                os.remove(ckpt_path)

    def test_05_missing_and_corrupt_video_errors(self):
        """evaluate_video raises clear FileNotFoundError and RuntimeError."""
        clf = RoleClassifier()
        with self.assertRaises(FileNotFoundError):
            clf.evaluate_video("nonexistent_role_clip.mp4")

        fd, bad_path = tempfile.mkstemp(suffix=".mp4")
        os.close(fd)
        try:
            with open(bad_path, "wb") as f:
                f.write(b"not_an_mp4")
            with self.assertRaises(RuntimeError):
                clf.evaluate_video(bad_path)
        finally:
            if os.path.exists(bad_path):
                os.remove(bad_path)

    def test_06_phase_e_dataset_yaml_exists_and_valid(self):
        """Verify Phase E YOLO dataset schema YAML matches 7 Phase 1 classes."""
        yaml_path = os.path.join("dataset", "annotations", "dinesight_phase1.yaml")
        self.assertTrue(os.path.exists(yaml_path))
        with open(yaml_path, "r", encoding="utf-8") as f:
            txt = f.read()
        for cls_name in ("customer", "waiter", "manager", "dining_table", "chair", "tray", "food"):
            self.assertIn(cls_name, txt)

    def test_07_mobilenetv3_checkpoints_and_separate_det_confidence(self):
        """Verify MobileNetV3-Small/Large backbones load and det_confidence stays separate from role confidence."""
        frame = np.full((240, 320, 3), 128, dtype=np.uint8)
        for arch in ("mobilenet_v3_small", "mobilenet_v3_large"):
            fd, ckpt_path = tempfile.mkstemp(suffix=".pt")
            os.close(fd)
            try:
                model = RoleClassifier._build_crop_head(arch, num_classes=4, pretrained=False)
                torch.save({"backbone": arch, "classes": list(ROLE_CLASS_ORDER), "model_state_dict": model.state_dict()}, ckpt_path)
                clf = RoleClassifier(checkpoint_path=ckpt_path, device="cpu")
                self.assertEqual(clf.backbone_name, arch)
                obs = clf.classify_person_crop(frame, {"track_id": 4, "bbox": [30, 20, 120, 220], "confidence": 0.42})
                self.assertAlmostEqual(obs.det_confidence, 0.42, places=3)
                self.assertNotAlmostEqual(obs.confidence, 0.42, places=3)
            finally:
                if os.path.exists(ckpt_path):
                    os.remove(ckpt_path)

    def test_08_quality_weighted_aggregator_resists_occluded_noise(self):
        """Low-quality occluded frames cannot easily overturn high-quality clear track observations."""
        agg = TrackRoleAggregator(min_observations=2, min_confidence=0.58, min_margin=0.12)
        agg.update(10, {PersonRole.CUSTOMER: 0.85, PersonRole.WAITER: 0.05, PersonRole.UNKNOWN: 0.10}, quality=1.0, det_confidence=0.91)
        agg.update(10, {PersonRole.CUSTOMER: 0.82, PersonRole.WAITER: 0.08, PersonRole.UNKNOWN: 0.10}, quality=1.0, det_confidence=0.89)
        # Brief low-quality occluded frame leaning UNKNOWN
        agg.update(10, {PersonRole.CUSTOMER: 0.20, PersonRole.WAITER: 0.10, PersonRole.UNKNOWN: 0.70}, quality=0.25, det_confidence=0.35)
        summary = agg.summarize(10, raw_track_id=10)
        self.assertEqual(summary.final_role, PersonRole.CUSTOMER)
        self.assertAlmostEqual(summary.det_confidence, 0.7167, places=2)
        self.assertEqual(summary.raw_switches, 1)
        self.assertGreater(summary.role_consistency, 0.60)

    def test_09_evaluate_roles_unverified_guard_and_verified_metrics(self):
        """Unverified CSV blocks metric claims; synthetic verified CSV computes Per-Class F1 & Matrix."""
        import csv
        import cv2

        unverified = evaluate_verified_crop_csv("dataset/role_crops/role_labeling_sheet.csv")
        self.assertEqual(unverified["verified_samples"], 0)
        self.assertEqual(unverified["status"], "BLOCKED_NO_VERIFIED_LABELS")

        with tempfile.TemporaryDirectory() as tmp:
            img_p = os.path.join(tmp, "sample_crop.jpg")
            cv2.imwrite(img_p, np.full((180, 90, 3), 120, dtype=np.uint8))
            csv_p = os.path.join(tmp, "verified.csv")
            with open(csv_p, "w", newline="", encoding="utf-8") as f:
                w = csv.DictWriter(
                    f,
                    fieldnames=["crop_id", "video_id", "split", "track_id", "crop_path", "manual_role_label", "label_status"],
                )
                w.writeheader()
                w.writerow({"crop_id": "c1", "video_id": "ccvt9", "split": "validation", "track_id": 1, "crop_path": img_p, "manual_role_label": "CUSTOMER", "label_status": "VERIFIED"})
                w.writerow({"crop_id": "c2", "video_id": "ccvt9", "split": "validation", "track_id": 2, "crop_path": img_p, "manual_role_label": "WAITER", "label_status": "VERIFIED"})

            res = evaluate_verified_crop_csv(csv_p)
            self.assertEqual(res["verified_samples"], 2)
            self.assertEqual(res["status"], "EVALUATED_ON_VERIFIED_LABELS")
            self.assertIn("per_class", res["metrics"])
            self.assertIn("MANAGER", res["metrics"]["per_class"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
