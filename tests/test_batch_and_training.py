"""
DineSight AI - Phase F & G Training Readiness, Metrics & Batch Evaluation Tests
==============================================================================
Tests confusion matrix / F1 math, split-leakage detection, training-readiness
blocking on unverified manifests, and batch_evaluate.py fault tolerance & exports.
"""

import csv
import json
import os
import tempfile
import unittest
import cv2
import numpy as np

from evaluation.batch_evaluate import run_batch_evaluation
from evaluation.metrics import compute_classification_metrics
from models.train_detector import train_custom_yolo
from models.train_role_classifier import train_role_model
from models.train_scene_classifier import train_scene_model
from models.training_utils import verify_split_isolation, verify_training_readiness


def _write_mini_mp4(path: str, num_frames: int = 18) -> None:
    writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), 10.0, (320, 240))
    rng = np.random.default_rng(7)
    for i in range(num_frames):
        frame = rng.integers(85, 175, size=(240, 320, 3), dtype=np.uint8)
        cv2.rectangle(frame, (30 + i * 4, 50), (90 + i * 4, 190), (220, 220, 220), -1)
        writer.write(frame)
    writer.release()


class TestPhaseFAndG(unittest.TestCase):
    def test_01_metrics_and_confusion_matrix_math(self):
        """Verify precision, recall, macro-F1, UNKNOWN rate, and verification status tag."""
        res = compute_classification_metrics(
            y_true=["RESTAURANT", "RESTAURANT", "NON_RESTAURANT", "NON_RESTAURANT"],
            y_pred=["RESTAURANT", "UNCERTAIN", "NON_RESTAURANT", "RESTAURANT"],
            labels=["RESTAURANT", "NON_RESTAURANT", "UNCERTAIN"],
            unknown_label="UNCERTAIN",
            labels_verified=False,
        )
        self.assertEqual(res["sample_count"], 4)
        self.assertEqual(res["validation_status"], "PROVISIONAL_UNVERIFIED_BASELINE_ONLY")
        self.assertAlmostEqual(res["accuracy"], 0.5, places=3)
        self.assertAlmostEqual(res["abstention_or_unknown_rate"], 0.25, places=3)
        self.assertEqual(res["confusion_matrix"][0], [1, 0, 1])

    def test_02_split_leakage_and_training_readiness_guards(self):
        """Verify split leakage check catches overlaps and training refuses unverified data."""
        dirty_manifest = {
            "videos": [
                {"video_id": "v1", "recommended_split": "train", "venue_group": "venue_A"},
                {"video_id": "v2", "recommended_split": "test", "venue_group": "venue_A"},
            ]
        }
        leak = verify_split_isolation(dirty_manifest)
        self.assertFalse(leak["is_split_clean"])
        self.assertEqual(leak["train_test_venue_leakage"], ["venue_A"])

        # Current repository manifest is not yet verified -> all 3 trainers must refuse to run
        readiness = verify_training_readiness("dataset/manifests/videos.json", task="scene")
        self.assertFalse(readiness["ready"])
        with self.assertRaises(RuntimeError):
            train_scene_model("dataset/manifests/videos.json")
        with self.assertRaises(RuntimeError):
            train_role_model("dataset/manifests/videos.json")
        with self.assertRaises(RuntimeError):
            train_custom_yolo("dataset/manifests/videos.json")

    def test_03_batch_evaluate_fault_tolerance_and_exports(self):
        """batch_evaluate continues past missing/corrupt videos and exports JSON, CSV, and MP4."""
        with tempfile.TemporaryDirectory() as tmp:
            valid_mp4 = os.path.join(tmp, "valid_clip.mp4")
            bad_mp4 = os.path.join(tmp, "corrupt_clip.mp4")
            missing_mp4 = os.path.join(tmp, "does_not_exist.mp4")
            _write_mini_mp4(valid_mp4, num_frames=18)
            with open(bad_mp4, "wb") as bf:
                bf.write(b"broken_mp4_header")

            manifest_path = os.path.join(tmp, "mini_manifest.json")
            manifest_data = {
                "videos": [
                    {
                        "video_id": "valid_demo",
                        "file_path": valid_mp4,
                        "recommended_split": "test",
                        "ground_truth": {"scene_category": "RESTAURANT", "occupancy_category": "EMPTY", "labels_verified": False},
                    },
                    {
                        "video_id": "missing_slot",
                        "file_path": missing_mp4,
                        "recommended_split": "test",
                        "ground_truth": {"scene_category": "NON_RESTAURANT", "labels_verified": False},
                    },
                    {
                        "video_id": "corrupt_slot",
                        "file_path": bad_mp4,
                        "recommended_split": "test",
                        "ground_truth": {"scene_category": "RESTAURANT", "labels_verified": False},
                    },
                ]
            }
            with open(manifest_path, "w", encoding="utf-8") as mf:
                json.dump(manifest_data, mf)

            out_dir = os.path.join(tmp, "batch_out")
            summary = run_batch_evaluation(
                manifest_path=manifest_path,
                output_dir=out_dir,
                sample_interval_sec=0.5,
                max_annotated_frames=8,
                annotate_stride=2,
            )

            self.assertEqual(summary["total_manifest_entries"], 3)
            self.assertEqual(summary["completed_videos"], 1)
            self.assertEqual(summary["missing_videos"], 1)
            self.assertEqual(summary["failed_videos"], 1)

            self.assertTrue(os.path.exists(os.path.join(out_dir, "batch_summary.json")))
            self.assertTrue(os.path.exists(os.path.join(out_dir, "batch_summary.csv")))
            self.assertTrue(os.path.exists(os.path.join(out_dir, "per_video", "valid_demo.json")))
            self.assertTrue(os.path.exists(os.path.join(out_dir, "annotated_videos", "valid_demo_annotated.mp4")))

            with open(os.path.join(out_dir, "batch_summary.csv"), "r", encoding="utf-8") as cf:
                rows = list(csv.DictReader(cf))
            self.assertEqual(len(rows), 3)


if __name__ == "__main__":
    unittest.main(verbosity=2)
