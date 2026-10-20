"""Held-out classification evaluation with overlap checks and inspectable predictions."""

import csv
import hashlib
import json
from pathlib import Path

import numpy as np
from torch.utils.data import DataLoader

from .checkpoint import load_checkpoint
from .dataset import DEFECT_NAMES, image_hash
from .metrics import classification_metrics
from .train import predict_loader


def evaluate_model(dataset, model_path, output_dir, batch_size=32, device="cpu"):
    model, checkpoint = load_checkpoint(model_path, device)
    splits = checkpoint.get("splits")
    if not splits or not splits.get("train") or not splits.get("validation"):
        raise ValueError("Checkpoint lacks split provenance; cannot audit held-out evaluation")
    prior = splits["train"] + splits["validation"]
    prior_pairs = {s["pair_id"] for s in prior}
    prior_hashes = {s["pixel_sha256"] for s in prior}
    if prior_pairs & {s.pair_id for s in dataset.samples}:
        raise ValueError("Evaluation set overlaps training/validation image pairs")
    hashes = [image_hash(s.image) for s in dataset.samples]
    if prior_hashes & set(hashes):
        raise ValueError("Evaluation set contains training/validation image content")
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    if any(output.iterdir()):
        raise ValueError(f"Evaluation directory must be empty: {output}")
    targets, probabilities = predict_loader(model, DataLoader(dataset, batch_size=batch_size), device)
    metrics = classification_metrics(targets, probabilities, checkpoint["threshold"])
    # Official test may contain unseen crops of familiar source layouts. Report this explicitly.
    metrics["source_groups_shared_with_development"] = sorted(
        {s["group"] for s in prior} & {s.group for s in dataset.samples}
    )
    metrics["checkpoint_sha256"] = hashlib.sha256(Path(model_path).read_bytes()).hexdigest()
    metrics["best_epoch"] = checkpoint["best_epoch"]
    metrics["test_manifest"] = [
        {"image": str(s.image), "pair_id": s.pair_id, "group": s.group, "pixel_sha256": h}
        for s, h in zip(dataset.samples, hashes)
    ]
    # A constant prior baseline fitted only on training targets exposes label-prevalence shortcuts.
    prior_targets = np.asarray([s["labels"] for s in splits["train"]])
    metrics["training_prevalence_baseline"] = classification_metrics(
        targets, np.broadcast_to(prior_targets.mean(axis=0), targets.shape), checkpoint["threshold"]
    )
    (output / "metrics.json").write_text(json.dumps(metrics, indent=2))
    with (output / "predictions.csv").open("w", newline="") as file:
        writer = csv.writer(file)
        writer.writerow(
            ["image", *[f"target_{n}" for n in DEFECT_NAMES], *[f"score_{n}" for n in DEFECT_NAMES]]
        )
        for sample, target, probability in zip(dataset.samples, targets, probabilities):
            writer.writerow([str(sample.image), *target.astype(int), *probability])
    print(
        json.dumps(
            {
                k: metrics[k]
                for k in (
                    "samples",
                    "macro_f1",
                    "micro_f1",
                    "mean_average_precision_supported_classes",
                    "source_groups_shared_with_development",
                )
            },
            indent=2,
        )
    )
    return metrics
