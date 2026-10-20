import numpy as np
from PIL import Image
import pytest
import torch


@pytest.fixture
def deep_pcb(tmp_path):
    """Small unique images with real DeepPCB directory/annotation conventions."""
    root = tmp_path / "PCBData"
    lines = []
    for group in range(5):
        for pair in range(2):
            directory = root / f"group{group}" / f"board{group}"
            directory.mkdir(parents=True, exist_ok=True)
            name = f"{group}_{pair}"
            for suffix, offset in (("test", 0), ("temp", 100)):
                rng = np.random.default_rng(group * 10 + pair + offset)
                image = rng.integers(0, 256, size=(32, 32, 3), dtype=np.uint8)
                Image.fromarray(image).save(directory / f"{name}_{suffix}.png")
            annotation = directory / f"{name}.txt"
            annotation.write_text(f"1 2 10 12 {group % 6 + 1}\n12 12 20 20 6\n")
            lines.append(f"group{group}/board{group}/{name}.png group{group}/board{group}/{name}.txt\n")
    (root / "trainval.txt").write_text("".join(lines[:8]))
    (root / "test.txt").write_text("".join(lines[8:]))
    return root


@pytest.fixture(autouse=True)
def limit_threads():
    torch.set_num_threads(2)
