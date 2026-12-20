"""
DineSight AI - Phase F Custom YOLOv8 Transfer-Learning Script
=============================================================
Fine-tunes a custom 7-class restaurant object/role YOLO detector starting from
pretrained `data/models/yolov8n.pt` (preserving original weights intact) using
RTX 2050 (4 GB VRAM) safe defaults (`batch=4`, `imgsz=640`, `workers=2`).
"""

import argparse
import os
import sys

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

os.environ.setdefault("YOLO_CONFIG_DIR", os.path.join(REPO_ROOT, ".ultralytics"))

from models.training_utils import verify_training_readiness


def train_custom_yolo(
    manifest_path: str = "dataset/manifests/videos.json",
    data_yaml: str = "dataset/annotations/dinesight_phase1.yaml",
    base_weights: str = "data/models/yolov8n.pt",
    project_dir: str = "models/detection",
    run_name: str = "dinesight_phase1_v1",
    epochs: int = 30,
    imgsz: int = 640,
    batch: int = 4,
    allow_unverified: bool = False,
):
    readiness = verify_training_readiness(manifest_path, task="detection")
    if not readiness["ready"] and not allow_unverified:
        raise RuntimeError(
            "Custom YOLO fine-tuning blocked until labels are verified in CVAT/Roboflow:\n- "
            + "\n- ".join(readiness["reasons"])
        )

    from ultralytics import YOLO

    if not os.path.exists(base_weights):
        raise FileNotFoundError(f"Base weights missing: {base_weights}")
    if not os.path.exists(data_yaml):
        raise FileNotFoundError(f"Dataset YAML missing: {data_yaml}")

    model = YOLO(base_weights)
    results = model.train(
        data=os.path.abspath(data_yaml),
        epochs=int(epochs),
        imgsz=int(imgsz),
        batch=int(batch),
        workers=2,
        project=os.path.abspath(project_dir),
        name=run_name,
        exist_ok=True,
    )
    return results


def main():
    parser = argparse.ArgumentParser(description="Fine-tune DineSight 7-class YOLO detector (RTX 2050 safe)")
    parser.add_argument("--manifest", default="dataset/manifests/videos.json")
    parser.add_argument("--data", default="dataset/annotations/dinesight_phase1.yaml")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=4)
    args = parser.parse_args()
    train_custom_yolo(
        manifest_path=args.manifest,
        data_yaml=args.data,
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
    )


if __name__ == "__main__":
    main()
