import numpy as np
import pytest

from src.metrics import classification_metrics


def test_multilabel_metrics_and_absent_class():
    targets = np.array([[1, 1, 0, 0, 0, 0], [0, 0, 0, 0, 0, 0]])
    scores = np.array([[0.9, 0.8, 0.7, 0, 0, 0], [0.1, 0.1, 0.1, 0, 0, 0]])
    report = classification_metrics(targets, scores)
    assert report["micro_f1"] == pytest.approx(0.8)
    assert report["macro_f1"] == pytest.approx(2 / 6)
    assert report["exact_match_accuracy"] == 0.5
    assert report["per_class"]["Mouse Bite"]["fp"] == 1
    assert report["per_class"]["Mouse Bite"]["average_precision"] is None
    assert report["average_precision_class_count"] == 2


def test_bad_threshold():
    with pytest.raises(ValueError, match="Threshold"):
        classification_metrics(np.zeros((1, 6)), np.zeros((1, 6)), 1.5)
