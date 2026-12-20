"""
DineSight AI - Phase F Custom Scene Classifier Fine-Tuning Script
=================================================================
Transfer-learns a 2-class EfficientNet-B0 / ResNet-50 head (`RESTAURANT` vs
`NON_RESTAURANT`) from split-isolated video frames (`dataset/frames/{split}/images`).
Strictly enforces readiness verification so custom training cannot proceed on
missing non-restaurant clips or unverified provisional labels.
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Tuple
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from backend.app.core.intelligence.scene_classifier import SceneClassifier
from evaluation.metrics import compute_classification_metrics
from models.training_utils import verify_training_readiness


SCENE_TRAIN_CLASSES = ("RESTAURANT", "NON_RESTAURANT")


def _load_split_tensors(
    manifest_path: str,
    frames_root: str,
    split: str,
) -> Tuple[torch.Tensor, torch.Tensor]:
    with open(manifest_path, "r", encoding="utf-8") as f:
        manifest = json.load(f)

    label_by_vid = {}
    for entry in manifest.get("videos", []):
        if entry.get("recommended_split") == split:
            sc = entry.get("ground_truth", {}).get("scene_category")
            if sc in SCENE_TRAIN_CLASSES:
                label_by_vid[entry["video_id"]] = 0 if sc == "RESTAURANT" else 1

    img_dir = os.path.join(frames_root, split, "images")
    xs: List[np.ndarray] = []
    ys: List[int] = []
    if os.path.isdir(img_dir):
        for fname in sorted(os.listdir(img_dir)):
            if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
                continue
            vid_id = fname.rsplit("_f", 1)[0]
            if vid_id not in label_by_vid:
                continue
            img = cv2.imread(os.path.join(img_dir, fname))
            if img is None:
                continue
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (224, 224), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            norm = (resized - SceneClassifier.IMAGENET_MEAN) / SceneClassifier.IMAGENET_STD
            xs.append(np.transpose(norm, (2, 0, 1)))
            ys.append(label_by_vid[vid_id])

    if not xs:
        raise RuntimeError(f"No labeled frames found for split='{split}' under '{img_dir}'.")
    return torch.from_numpy(np.stack(xs)), torch.tensor(ys, dtype=torch.long)


def train_scene_model(
    manifest_path: str = "dataset/manifests/videos.json",
    frames_root: str = "dataset/frames",
    output_dir: str = "models/scene_classifier",
    backbone: str = "efficientnet_b0",
    epochs: int = 8,
    batch_size: int = 8,
    lr: float = 3e-4,
    allow_unverified: bool = False,
) -> Dict:
    readiness = verify_training_readiness(manifest_path, task="scene")
    if not readiness["ready"] and not allow_unverified:
        raise RuntimeError(
            "Scene classifier training blocked until dataset prerequisites are met:\n- "
            + "\n- ".join(readiness["reasons"])
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X_train, y_train = _load_split_tensors(manifest_path, frames_root, "train")
    X_val, y_val = _load_split_tensors(manifest_path, frames_root, "validation")

    model = SceneClassifier._build_model_head(backbone, num_classes=2, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    os.makedirs(output_dir, exist_ok=True)
    best_ckpt = os.path.join(output_dir, f"scene_{backbone}_best.pt")

    history = []
    best_val_f1 = -1.0
    best_val_metrics: Dict = {}
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * bx.size(0)

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val.to(device))
            preds = torch.argmax(val_logits, dim=1).cpu().tolist()

        y_true_str = [SCENE_TRAIN_CLASSES[int(i)] for i in y_val.tolist()]
        y_pred_str = [SCENE_TRAIN_CLASSES[int(i)] for i in preds]
        val_metrics = compute_classification_metrics(
            y_true_str,
            y_pred_str,
            labels=SCENE_TRAIN_CLASSES,
            labels_verified=bool(readiness["ready"]),
        )
        ep_log = {
            "epoch": ep,
            "train_loss": round(total_loss / max(1, len(X_train)), 4),
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
        }
        history.append(ep_log)
        if val_metrics["macro_f1"] >= best_val_f1:
            best_val_f1 = val_metrics["macro_f1"]
            best_val_metrics = val_metrics
            torch.save(
                {
                    "backbone": backbone,
                    "classes": list(SCENE_TRAIN_CLASSES),
                    "model_state_dict": model.state_dict(),
                    "epoch": ep,
                    "val_macro_f1": best_val_f1,
                },
                best_ckpt,
            )

    report = {
        "task": "scene_classification",
        "backbone": backbone,
        "device": str(device),
        "checkpoint_path": best_ckpt,
        "readiness_verified": bool(readiness["ready"]),
        "training_time_sec": round(time.perf_counter() - t0, 2),
        "history": history,
        "best_validation_metrics": best_val_metrics,
    }
    with open(os.path.join(output_dir, "training_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main():
    parser = argparse.ArgumentParser(description="Train DineSight Step 1 Scene Classifier")
    parser.add_argument("--manifest", default="dataset/manifests/videos.json")
    parser.add_argument("--backbone", default="efficientnet_b0", choices=["efficientnet_b0", "resnet50"])
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=8)
    args = parser.parse_args()
    train_scene_model(manifest_path=args.manifest, backbone=args.backbone, epochs=args.epochs, batch_size=args.batch_size)


if __name__ == "__main__":
    main()
