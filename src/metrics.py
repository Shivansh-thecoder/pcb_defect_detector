"""Metrics for multi-label image classification, not bounding-box detection."""

import numpy as np
from sklearn.metrics import average_precision_score, precision_recall_fscore_support
from .dataset import DEFECT_NAMES


def classification_metrics(targets, probabilities, threshold=0.5):
    targets, probabilities = np.asarray(targets), np.asarray(probabilities)
    if targets.ndim != 2 or targets.shape[1] != 6 or not len(targets):
        raise ValueError("Expected nonempty N x 6 targets")
    if targets.shape != probabilities.shape or not np.isfinite(probabilities).all():
        raise ValueError("Invalid prediction shape or nonfinite probabilities")
    if not 0 < threshold < 1:
        raise ValueError("Threshold must be between 0 and 1")
    predicted = probabilities >= threshold
    precision, recall, f1, support = precision_recall_fscore_support(
        targets, predicted, average=None, zero_division=0
    )
    micro = precision_recall_fscore_support(targets, predicted, average="micro", zero_division=0)[2]
    per_class = {}
    aps = []
    for i, name in enumerate(DEFECT_NAMES):
        ap = float(average_precision_score(targets[:, i], probabilities[:, i])) if support[i] else None
        if ap is not None:
            aps.append(ap)
        truth, pred = targets[:, i].astype(bool), predicted[:, i]
        per_class[name] = {
            "precision": float(precision[i]),
            "recall": float(recall[i]),
            "f1": float(f1[i]),
            "support": int(support[i]),
            "average_precision": ap,
            "tp": int((truth & pred).sum()),
            "fp": int((~truth & pred).sum()),
            "fn": int((truth & ~pred).sum()),
            "tn": int((~truth & ~pred).sum()),
        }
    return {
        "samples": len(targets),
        "threshold": threshold,
        "macro_f1": float(f1.mean()),
        "micro_f1": float(micro),
        "mean_average_precision_supported_classes": float(np.mean(aps)) if aps else None,
        "average_precision_class_count": len(aps),
        "exact_match_accuracy": float((targets == predicted).all(axis=1).mean()),
        "per_class": per_class,
    }
