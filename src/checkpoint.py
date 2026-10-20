"""Versioned checkpoints reject incompatible legacy single-label weights."""

from pathlib import Path
import torch
from .dataset import DEFECT_NAMES
from .model import ARCHITECTURE, PCBDefectCNN
from .transforms import IMAGE_SIZE


def load_checkpoint(path, device="cpu"):
    if not Path(path).is_file():
        raise FileNotFoundError(
            f"Checkpoint missing: {path}. Train with `python main.py train --help` first."
        )
    checkpoint = torch.load(path, map_location=device, weights_only=True)
    if (
        checkpoint.get("architecture") != ARCHITECTURE
        or checkpoint.get("classes") != list(DEFECT_NAMES)
        or checkpoint.get("image_size") != IMAGE_SIZE
    ):
        raise ValueError(
            "Incompatible checkpoint. Retrain the six-label v2 model; legacy seven-class weights are unsupported."
        )
    threshold = checkpoint.get("threshold", 0)
    if not 0 < threshold < 1:
        raise ValueError("Invalid checkpoint threshold")
    model = PCBDefectCNN().to(device)
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    return model, checkpoint
