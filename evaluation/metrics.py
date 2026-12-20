"""
DineSight AI - Phase 1 Evaluation Metrics & Confusion Matrix Utilities
======================================================================
Computes accuracy, per-class precision/recall/F1, macro-F1, UNKNOWN abstention
rate, and confusion matrices cleanly without external dependencies beyond NumPy.
Never treats model predictions or unverified provisional labels as validated accuracy.
"""

from typing import Any, Dict, List, Optional, Sequence


def compute_classification_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
    unknown_label: str = "UNKNOWN",
    labels_verified: bool = False,
) -> Dict[str, Any]:
    """
    Calculate classification metrics and confusion matrix across paired labels.

    Args:
        y_true: Ground-truth labels per sample/video.
        y_pred: Predicted labels per sample/video.
        labels: Canonical ordered list of class labels (e.g. ["RESTAURANT", "NON_RESTAURANT", "UNCERTAIN"]).
        unknown_label: Abstention label name to track explicit abstention rate.
        labels_verified: True only when ground-truth labels were manually verified.
    """
    if len(y_true) != len(y_pred):
        raise ValueError(f"Mismatched lengths: y_true={len(y_true)}, y_pred={len(y_pred)}")

    n = len(y_true)
    label_list = list(labels)
    for lbl in list(y_true) + list(y_pred):
        if lbl not in label_list:
            label_list.append(lbl)

    idx_map = {lbl: i for i, lbl in enumerate(label_list)}
    k = len(label_list)
    cm = [[0 for _ in range(k)] for _ in range(k)]

    correct = 0
    unknown_preds = 0
    for yt, yp in zip(y_true, y_pred):
        cm[idx_map[yt]][idx_map[yp]] += 1
        if yt == yp:
            correct += 1
        if yp == unknown_label or yp == "UNCERTAIN":
            unknown_preds += 1

    per_class: Dict[str, Dict[str, Any]] = {}
    f1_scores_for_macro: List[float] = []

    for i, lbl in enumerate(label_list):
        tp = cm[i][i]
        fp = sum(cm[r][i] for r in range(k) if r != i)
        fn = sum(cm[i][c] for c in range(k) if c != i)
        support = sum(cm[i])

        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

        per_class[lbl] = {
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "support": support,
        }
        if support > 0:
            f1_scores_for_macro.append(f1)

    accuracy = round(correct / n, 4) if n > 0 else 0.0
    macro_f1 = round(sum(f1_scores_for_macro) / len(f1_scores_for_macro), 4) if f1_scores_for_macro else 0.0
    unknown_rate = round(unknown_preds / n, 4) if n > 0 else 0.0

    return {
        "sample_count": n,
        "labels_verified": bool(labels_verified),
        "validation_status": (
            "VERIFIED_GROUND_TRUTH"
            if labels_verified
            else "PROVISIONAL_UNVERIFIED_BASELINE_ONLY"
        ),
        "accuracy": accuracy,
        "macro_f1": macro_f1,
        "abstention_or_unknown_rate": unknown_rate,
        "labels_order": label_list,
        "confusion_matrix": cm,
        "per_class": per_class,
    }
