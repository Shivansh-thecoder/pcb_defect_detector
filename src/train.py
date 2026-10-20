"""Reproducible training with independent validation and portable artifacts."""

import json
from pathlib import Path
import random
import subprocess
import warnings

import numpy as np
import torch
from torch.utils.data import DataLoader

from .dataset import DEFECT_NAMES, assert_disjoint, image_hash, training_pos_weight
from .metrics import classification_metrics
from .model import ARCHITECTURE, PCBDefectCNN
from .transforms import IMAGE_SIZE


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    torch.use_deterministic_algorithms(True, warn_only=True)


def manifest(samples):
    return [
        {
            "image": str(s.image),
            "pair_id": s.pair_id,
            "group": s.group,
            "labels": list(s.labels),
            "pixel_sha256": image_hash(s.image),
        }
        for s in samples
    ]


def predict_loader(model, loader, device):
    targets, probabilities = [], []
    model.eval()
    with torch.inference_mode():
        for images, labels in loader:
            probabilities.append(model(images.to(device)).sigmoid().cpu().numpy())
            targets.append(labels.numpy())
    return np.concatenate(targets), np.concatenate(probabilities)


def train_model(
    train_data,
    val_data,
    output_dir,
    epochs=40,
    batch_size=32,
    lr=3e-4,
    seed=42,
    threshold=0.5,
    device="cpu",
    patience=8,
):
    if epochs < 1 or batch_size < 1 or lr <= 0 or patience < 1 or not 0 < threshold < 1:
        raise ValueError("Invalid training hyperparameters")
    assert_disjoint(train_data.samples, val_data.samples, require_groups=True)
    output = Path(output_dir)
    output.mkdir(parents=True, exist_ok=True)
    # Preserve prior experiments instead of silently overwriting their evidence.
    if any(output.iterdir()):
        raise ValueError(f"Run directory must be empty: {output}")
    seed_everything(seed)
    model = PCBDefectCNN().to(device)
    generator = torch.Generator().manual_seed(seed)
    train_loader = DataLoader(train_data, batch_size=batch_size, shuffle=True, generator=generator)
    val_loader = DataLoader(val_data, batch_size=batch_size)
    pos_weight = training_pos_weight(train_data.samples)
    support = np.asarray([s.labels for s in train_data.samples]).sum(axis=0)
    if (support == 0).any():
        warnings.warn(
            "Training split has classes with no positive examples; inspect run.json support counts."
        )
    criterion = torch.nn.BCEWithLogitsLoss(pos_weight=pos_weight.to(device))
    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", patience=3)
    try:
        commit = subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, stderr=subprocess.DEVNULL
        ).strip()
        dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], text=True))
    except (OSError, subprocess.CalledProcessError):
        commit, dirty = None, None
    config = {
        "architecture": ARCHITECTURE,
        "classes": list(DEFECT_NAMES),
        "image_size": IMAGE_SIZE,
        "threshold": threshold,
        "seed": seed,
        "epochs": epochs,
        "batch_size": batch_size,
        "learning_rate": lr,
        "patience": patience,
        "device": str(device),
        "torch_version": str(torch.__version__),
        "git_commit": commit,
        "git_dirty": dirty,
        "parameters": sum(p.numel() for p in model.parameters()),
        "train_positive_support": support.tolist(),
        "pos_weight": pos_weight.tolist(),
        "splits": {"train": manifest(train_data.samples), "validation": manifest(val_data.samples)},
    }
    (output / "run.json").write_text(json.dumps(config, indent=2))
    history, best, stale = [], -1.0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for images, targets in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(images.to(device)), targets.to(device))
            if not torch.isfinite(loss):
                raise RuntimeError("Nonfinite training loss")
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(images)
        targets, probabilities = predict_loader(model, val_loader, device)
        metrics = classification_metrics(targets, probabilities, threshold)
        score = metrics["macro_f1"]
        history.append(
            {
                "epoch": epoch,
                "train_loss": total_loss / len(train_data),
                "validation": metrics,
                "learning_rate": optimizer.param_groups[0]["lr"],
            }
        )
        (output / "history.json").write_text(json.dumps(history, indent=2))
        print(f"Epoch {epoch}/{epochs}: loss={history[-1]['train_loss']:.4f}, val macro F1={score:.4f}")
        if score > best:
            best, stale = score, 0
            torch.save(
                {**config, "state_dict": model.state_dict(), "best_epoch": epoch, "validation": metrics},
                output / "best_model.pt",
            )
        else:
            stale += 1
        scheduler.step(score)
        if stale >= patience:
            print(f"Early stopping after {patience} epochs without improvement")
            break
    return output / "best_model.pt"
