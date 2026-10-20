import json

import gradio as gr
import pytest
import torch
from PIL import Image

from app import Predictor, create_app
from main import main
from src.checkpoint import load_checkpoint
from src.dataset import PCBDefectDataset, read_samples
from src.evaluate import evaluate_model
from src.model import PCBDefectCNN
from src.transforms import get_transforms


def test_model_is_compact_and_has_six_independent_outputs():
    model = PCBDefectCNN()
    assert sum(p.numel() for p in model.parameters()) < 400_000
    assert model(torch.zeros(2, 3, 224, 224)).shape == (2, 6)


def test_missing_checkpoint_and_empty_input(tmp_path):
    predictor = Predictor(tmp_path / "missing.pt")
    with pytest.raises(gr.Error, match="Upload"):
        predictor.predict(None)
    with pytest.raises(gr.Error, match="Checkpoint missing"):
        predictor.predict(Image.new("RGB", (32, 32)))
    assert create_app(tmp_path / "missing.pt") is not None


def test_old_weights_rejected(tmp_path):
    path = tmp_path / "legacy.pt"
    torch.save(PCBDefectCNN().state_dict(), path)
    with pytest.raises(ValueError, match="Incompatible checkpoint"):
        load_checkpoint(path)


def test_train_evaluate_predict_and_overlap_guard(deep_pcb, tmp_path):
    run = tmp_path / "run"
    with pytest.warns(UserWarning, match="no positive examples"):
        main(
            [
                "train",
                "--data-dir",
                str(deep_pcb),
                "--output-dir",
                str(run),
                "--epochs",
                "1",
                "--batch-size",
                "2",
            ]
        )
    checkpoint = run / "best_model.pt"
    assert checkpoint.is_file()  # Also saved when first-epoch F1 is zero.
    metadata = json.loads((run / "run.json").read_text())
    assert metadata["seed"] == 42
    assert not (
        {s["group"] for s in metadata["splits"]["train"]}
        & {s["group"] for s in metadata["splits"]["validation"]}
    )
    evaluation = tmp_path / "eval"
    main(
        [
            "eval",
            "--data-dir",
            str(deep_pcb),
            "--checkpoint",
            str(checkpoint),
            "--output-dir",
            str(evaluation),
            "--batch-size",
            "2",
        ]
    )
    report = json.loads((evaluation / "metrics.json").read_text())
    assert report["samples"] == 4
    assert report["checkpoint_sha256"]
    assert "training_prevalence_baseline" in report
    assert len((evaluation / "predictions.csv").read_text().splitlines()) == 5
    prediction = Predictor(checkpoint).predict(Image.new("L", (64, 64)))
    assert "Model score" in prediction and "uncalibrated" in prediction
    samples = read_samples(deep_pcb, deep_pcb / "trainval.txt")
    with pytest.raises(ValueError, match="overlaps"):
        evaluate_model(PCBDefectDataset(samples, get_transforms()[1]), checkpoint, tmp_path / "bad")
    with pytest.raises(SystemExit):
        main(["train", "--data-dir", str(deep_pcb), "--output-dir", str(run), "--epochs", "1"])
