from dataclasses import replace

import pytest
import torch

from src.dataset import PCBDefectDataset, assert_disjoint, read_samples, split_samples, training_pos_weight
from src.transforms import get_transforms


def test_all_annotations_and_normal_template(deep_pcb):
    samples = read_samples(deep_pcb, deep_pcb / "trainval.txt")
    assert samples[0].labels == (1, 0, 0, 0, 0, 1)
    assert samples[1].labels == (0, 0, 0, 0, 0, 0)
    assert samples[0].pair_id == samples[1].pair_id
    assert len(samples) == 16  # No duplicated oversampling.


def test_source_groups_and_pairs_stay_together(deep_pcb):
    samples = read_samples(deep_pcb, deep_pcb / "trainval.txt")
    train, val = split_samples(samples, seed=42)
    assert not {s.group for s in train} & {s.group for s in val}
    assert not {s.pair_id for s in train} & {s.pair_id for s in val}
    assert len(train) + len(val) == len(samples)
    assert split_samples(samples, seed=42) == (train, val)
    assert all(sum(t.pair_id == s.pair_id for t in train) == 2 for s in train)


def test_validation_is_deterministic(deep_pcb):
    samples = read_samples(deep_pcb, deep_pcb / "trainval.txt")
    train_transform, validation_transform = get_transforms()
    assert train_transform is not validation_transform
    dataset = PCBDefectDataset(samples, validation_transform)
    image, target = dataset[0]
    assert image.shape == (3, 224, 224)
    assert target.shape == (6,)
    assert torch.equal(image, dataset[0][0])


@pytest.mark.parametrize("annotation", ["0 0 10 10 7", "10 0 0 10 1", "broken", "0 0 10 10 1.5"])
def test_malformed_annotations_are_not_silently_dropped(deep_pcb, annotation):
    (deep_pcb / "group0/board0/0_0.txt").write_text(annotation)
    with pytest.raises(ValueError, match="Invalid annotation"):
        read_samples(deep_pcb, deep_pcb / "trainval.txt")


def test_missing_file_is_actionable(deep_pcb):
    (deep_pcb / "group0/board0/0_0_test.png").unlink()
    with pytest.raises(FileNotFoundError, match="Dataset file missing"):
        read_samples(deep_pcb, deep_pcb / "trainval.txt")


def test_duplicate_rows_rejected(deep_pcb):
    split = deep_pcb / "trainval.txt"
    split.write_text(split.read_text() * 2)
    with pytest.raises(ValueError, match="Duplicate image pair"):
        read_samples(deep_pcb, split)


def test_same_image_under_other_name_is_leakage(deep_pcb):
    samples = read_samples(deep_pcb, deep_pcb / "trainval.txt")
    copy_path = deep_pcb / "copy.png"
    copy_path.write_bytes(samples[0].image.read_bytes())
    copied = replace(samples[0], image=copy_path, pair_id="different", group="different")
    with pytest.raises(ValueError, match="Identical image content"):
        assert_disjoint([samples[0]], [copied])


def test_single_group_is_rejected(deep_pcb):
    samples = read_samples(deep_pcb, deep_pcb / "trainval.txt")
    with pytest.raises(ValueError, match="at least two source groups"):
        split_samples(samples[:4])


def test_weights_use_only_supplied_training_samples(deep_pcb):
    samples = read_samples(deep_pcb, deep_pcb / "trainval.txt")
    weights = training_pos_weight(samples[:4])
    assert torch.equal(weights, torch.ones(6))  # Two positives + two negatives; missing classes stay finite.
    assert torch.isfinite(weights).all()
