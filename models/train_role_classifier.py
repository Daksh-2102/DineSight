"""
DineSight AI - Phase F Custom Role Classifier Training Script
============================================================
Trains a 4-class (`CUSTOMER`, `WAITER`, `MANAGER`, `UNKNOWN`) person-crop
classifier using EfficientNet-B0 or ResNet-50 on verified YOLO role labels
(`dataset/frames/{split}/{images,labels}`). Refuses training unless annotations
have been human-verified (`role_annotations_ready: true`).
"""

import argparse
import json
import os
import sys
import time
from typing import Dict, List, Optional, Tuple
import cv2
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
if REPO_ROOT not in sys.path:
    sys.path.insert(0, REPO_ROOT)

from backend.app.core.intelligence.role_classifier import (
    ROLE_CLASS_ORDER,
    RoleClassifier,
)
from evaluation.metrics import compute_classification_metrics
from models.training_utils import verify_training_readiness

# YOLO class IDs in dataset/annotations/dinesight_phase1.yaml -> Role IDs
YOLO_CLS_TO_ROLE_IDX = {0: 0, 1: 1, 2: 2}  # 0=customer, 1=waiter, 2=manager


def _extract_verified_crops(frames_root: str, split: str) -> Tuple[torch.Tensor, torch.Tensor]:
    img_dir = os.path.join(frames_root, split, "images")
    lbl_dir = os.path.join(frames_root, split, "labels")
    xs: List[np.ndarray] = []
    ys: List[int] = []

    if not os.path.isdir(img_dir) or not os.path.isdir(lbl_dir):
        raise RuntimeError(f"Missing split directories under '{frames_root}/{split}'.")

    for fname in sorted(os.listdir(img_dir)):
        if not fname.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        stem = os.path.splitext(fname)[0]
        lbl_path = os.path.join(lbl_dir, f"{stem}.txt")
        if not os.path.exists(lbl_path):
            continue
        img = cv2.imread(os.path.join(img_dir, fname))
        if img is None:
            continue
        ih, iw = img.shape[:2]
        with open(lbl_path, "r", encoding="utf-8") as f:
            for line in f:
                parts = line.strip().split()
                if len(parts) < 5:
                    continue
                cls_id = int(float(parts[0]))
                if cls_id not in YOLO_CLS_TO_ROLE_IDX:
                    continue
                xc, yc, bw, bh = [float(v) for v in parts[1:5]]
                x1 = (xc - bw / 2.0) * iw
                y1 = (yc - bh / 2.0) * ih
                x2 = (xc + bw / 2.0) * iw
                y2 = (yc + bh / 2.0) * ih
                crop, meta = RoleClassifier.extract_person_crop(img, [x1, y1, x2, y2])
                if crop is None or not meta.get("valid", False):
                    continue
                rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
                resized = cv2.resize(rgb, (128, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
                norm = (resized - RoleClassifier.IMAGENET_MEAN) / RoleClassifier.IMAGENET_STD
                xs.append(np.transpose(norm, (2, 0, 1)))
                ys.append(YOLO_CLS_TO_ROLE_IDX[cls_id])

    if not xs:
        raise RuntimeError(f"No valid person-role crops extracted from '{lbl_dir}'.")
    return torch.from_numpy(np.stack(xs)), torch.tensor(ys, dtype=torch.long)


def _extract_verified_crops_from_csv(csv_path: str, split: str) -> Tuple[torch.Tensor, torch.Tensor]:
    """Load manually verified person crops from role_labeling_sheet.csv (`label_status == VERIFIED`)."""
    import csv as _csv

    xs: List[np.ndarray] = []
    ys: List[int] = []
    label_to_idx = {r: i for i, r in enumerate(ROLE_CLASS_ORDER)}
    if not os.path.exists(csv_path):
        raise RuntimeError(f"Role labeling CSV not found: '{csv_path}'.")

    with open(csv_path, "r", encoding="utf-8") as cf:
        for row in _csv.DictReader(cf):
            if row.get("split") != split:
                continue
            if row.get("label_status", "").strip().upper() != "VERIFIED":
                continue
            lbl = row.get("manual_role_label", "").strip().upper()
            if lbl not in label_to_idx:
                continue
            cpath = row.get("crop_path", "")
            if not os.path.exists(cpath):
                continue
            crop = cv2.imread(cpath)
            if crop is None:
                continue
            rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
            resized = cv2.resize(rgb, (128, 256), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            norm = (resized - RoleClassifier.IMAGENET_MEAN) / RoleClassifier.IMAGENET_STD
            xs.append(np.transpose(norm, (2, 0, 1)))
            ys.append(label_to_idx[lbl])

    if not xs:
        raise RuntimeError(f"No verified CSV crops found for split='{split}' in '{csv_path}'.")
    return torch.from_numpy(np.stack(xs)), torch.tensor(ys, dtype=torch.long)


def train_role_model(
    manifest_path: str = "dataset/manifests/videos.json",
    frames_root: str = "dataset/frames",
    crops_csv: Optional[str] = "dataset/role_crops/role_labeling_sheet.csv",
    output_dir: str = "models/role_classifier",
    backbone: str = "mobilenet_v3_large",
    epochs: int = 10,
    batch_size: int = 16,
    lr: float = 3e-4,
    allow_unverified: bool = False,
) -> Dict:
    readiness = verify_training_readiness(manifest_path, task="role")
    if not readiness["ready"] and not allow_unverified:
        raise RuntimeError(
            "Role classifier training blocked until human role annotations are verified:\n- "
            + "\n- ".join(readiness["reasons"])
        )

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if crops_csv and os.path.exists(crops_csv):
        try:
            X_train, y_train = _extract_verified_crops_from_csv(crops_csv, "train")
            X_val, y_val = _extract_verified_crops_from_csv(crops_csv, "validation")
        except RuntimeError:
            X_train, y_train = _extract_verified_crops(frames_root, "train")
            X_val, y_val = _extract_verified_crops(frames_root, "validation")
    else:
        X_train, y_train = _extract_verified_crops(frames_root, "train")
        X_val, y_val = _extract_verified_crops(frames_root, "validation")

    num_classes = len(ROLE_CLASS_ORDER)
    model = RoleClassifier._build_crop_head(backbone, num_classes=num_classes, pretrained=True).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)
    os.makedirs(output_dir, exist_ok=True)
    best_ckpt = os.path.join(output_dir, f"role_{backbone}_best.pt")

    history = []
    best_f1 = -1.0
    best_metrics: Dict = {}
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for bx, by in train_loader:
            bx, by = bx.to(device), by.to(device)
            optimizer.zero_grad()
            loss = criterion(model(bx), by)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item()) * bx.size(0)

        model.eval()
        with torch.no_grad():
            preds = torch.argmax(model(X_val.to(device)), dim=1).cpu().tolist()

        y_true_str = [ROLE_CLASS_ORDER[int(i)] for i in y_val.tolist()]
        y_pred_str = [ROLE_CLASS_ORDER[int(i)] for i in preds]
        val_metrics = compute_classification_metrics(
            y_true_str,
            y_pred_str,
            labels=ROLE_CLASS_ORDER,
            labels_verified=bool(readiness["ready"]),
        )
        history.append({
            "epoch": ep,
            "train_loss": round(total_loss / max(1, len(X_train)), 4),
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
        })
        if val_metrics["macro_f1"] >= best_f1:
            best_f1 = val_metrics["macro_f1"]
            best_metrics = val_metrics
            torch.save(
                {
                    "backbone": backbone,
                    "classes": list(ROLE_CLASS_ORDER),
                    "model_state_dict": model.state_dict(),
                    "epoch": ep,
                    "val_macro_f1": best_f1,
                },
                best_ckpt,
            )

    report = {
        "task": "role_classification",
        "backbone": backbone,
        "device": str(device),
        "checkpoint_path": best_ckpt,
        "readiness_verified": bool(readiness["ready"]),
        "training_time_sec": round(time.perf_counter() - t0, 2),
        "history": history,
        "best_validation_metrics": best_metrics,
    }
    with open(os.path.join(output_dir, "training_report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, indent=2)
    return report


def main():
    parser = argparse.ArgumentParser(description="Train DineSight Step 4 Role Classifier")
    parser.add_argument("--manifest", default="dataset/manifests/videos.json")
    parser.add_argument(
        "--backbone",
        default="mobilenet_v3_large",
        choices=["mobilenet_v3_small", "mobilenet_v3_large", "efficientnet_b0", "resnet50"],
    )
    parser.add_argument("--epochs", type=int, default=10)
    args = parser.parse_args()
    train_role_model(manifest_path=args.manifest, backbone=args.backbone, epochs=args.epochs)


if __name__ == "__main__":
    main()
