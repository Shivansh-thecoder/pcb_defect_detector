"""Strict DeepPCB parsing and group-aware, multi-label datasets."""

from dataclasses import dataclass
from pathlib import Path
import hashlib
import random

import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset

# Official annotation IDs 1..6, not the order used in the prose introduction.
DEFECT_NAMES = ("Open Circuit", "Short Circuit", "Mouse Bite", "Spur", "Spurious Copper", "Pin Hole")


@dataclass(frozen=True)
class Sample:
    image: Path
    labels: tuple[int, ...]
    pair_id: str
    group: str


def _inside(root, relative):
    path = (root / relative).resolve()
    if not path.is_relative_to(root):
        raise ValueError(f"Path escapes dataset root: {relative}")
    if not path.is_file():
        raise FileNotFoundError(f"Dataset file missing: {path}")
    return path


def read_samples(data_dir, split_file):
    """Read every annotation; keep test/template pairs together by source group."""
    root = Path(data_dir).resolve()
    samples, seen = [], set()
    for line_no, line in enumerate(Path(split_file).read_text().splitlines(), 1):
        if not line.strip():
            continue
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(f"{split_file}:{line_no}: expected image and annotation paths")
        base = Path(parts[0].replace("\\", "/"))
        pair_id = base.with_suffix("").as_posix()
        if pair_id in seen:
            raise ValueError(f"Duplicate image pair: {pair_id}")
        seen.add(pair_id)
        annotation = _inside(root, parts[1].replace("\\", "/"))
        target = [0] * len(DEFECT_NAMES)
        for annotation_line, row in enumerate(annotation.read_text().splitlines(), 1):
            if not row.strip():
                continue
            try:
                x1, y1, x2, y2, label = map(int, row.split())
                if not (0 <= x1 < x2 and 0 <= y1 < y2 and 1 <= label <= 6):
                    raise ValueError
            except ValueError as exc:
                raise ValueError(f"Invalid annotation at {annotation}:{annotation_line}: {row}") from exc
            target[label - 1] = 1
        # Directory groups represent related crops/layouts in DeepPCB.
        group = base.parent.as_posix()
        for suffix, labels in (("_test", tuple(target)), ("_temp", (0,) * 6)):
            image = _inside(root, base.with_name(base.stem + suffix).with_suffix(base.suffix))
            samples.append(Sample(image, labels, pair_id, group))
    if not samples:
        raise ValueError(f"Empty split: {split_file}")
    return samples


def split_samples(samples, val_fraction=0.2, seed=42):
    if not 0 < val_fraction < 1:
        raise ValueError("val_fraction must be between 0 and 1")
    groups = sorted({sample.group for sample in samples})
    if len(groups) < 2:
        raise ValueError("Need at least two source groups for an independent validation split")
    random.Random(seed).shuffle(groups)
    count = max(1, min(len(groups) - 1, round(len(groups) * val_fraction)))
    validation_groups = set(groups[:count])
    train = [s for s in samples if s.group not in validation_groups]
    val = [s for s in samples if s.group in validation_groups]
    assert_disjoint(train, val, require_groups=True)
    return train, val


def image_hash(path):
    """Hash decoded pixels so identical images with different encodings collide."""
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        return hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()


def assert_disjoint(left, right, require_groups=False):
    if {s.pair_id for s in left} & {s.pair_id for s in right}:
        raise ValueError("Image-pair leakage between splits")
    if require_groups and {s.group for s in left} & {s.group for s in right}:
        raise ValueError("Source-group leakage between splits")
    if {s.image.resolve() for s in left} & {s.image.resolve() for s in right}:
        raise ValueError("Image-path leakage between splits")
    if {image_hash(s.image) for s in left} & {image_hash(s.image) for s in right}:
        raise ValueError("Identical image content across splits")


class PCBDefectDataset(Dataset):
    def __init__(self, samples, transform):
        if not samples:
            raise ValueError("Dataset cannot be empty")
        self.samples = list(samples)
        self.transform = transform

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, index):
        sample = self.samples[index]
        with Image.open(sample.image) as image:
            tensor = self.transform(image.convert("RGB"))
        return tensor, torch.tensor(sample.labels, dtype=torch.float32)


def training_pos_weight(samples):
    targets = np.asarray([s.labels for s in samples])
    positive = targets.sum(axis=0)
    # A missing class has no learnable positive examples; surface this in metadata.
    weights = np.divide(len(targets) - positive, positive, out=np.ones(6, dtype=float), where=positive > 0)
    return torch.tensor(np.maximum(weights, 1.0), dtype=torch.float32)
