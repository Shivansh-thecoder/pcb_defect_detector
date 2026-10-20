"""Portable command line entry point; no datasets or models load at import time."""

import argparse
from pathlib import Path
import torch

from src.dataset import PCBDefectDataset, assert_disjoint, read_samples, split_samples
from src.evaluate import evaluate_model
from src.train import train_model
from src.transforms import get_transforms


def main(argv=None):
    parser = argparse.ArgumentParser(description="DeepPCB multi-label image classification baseline")
    commands = parser.add_subparsers(dest="command", required=True)
    train = commands.add_parser("train", help="Train using grouped training/validation splits")
    evaluate = commands.add_parser("eval", help="Evaluate a checkpoint on untouched test images")
    for subparser in (train, evaluate):
        subparser.add_argument("--data-dir", type=Path, required=True, help="DeepPCB PCBData directory")
        subparser.add_argument("--batch-size", type=int, default=32)
        subparser.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
        subparser.add_argument("--threads", type=int, default=2, help="CPU threads")
        subparser.add_argument("--output-dir", type=Path, required=True, help="New/empty artifact directory")
    train.add_argument("--train-split", type=Path, help="Defaults to DATA_DIR/trainval.txt")
    train.add_argument(
        "--test-split", type=Path, help="Defaults to DATA_DIR/test.txt; audited for overlap only"
    )
    train.add_argument("--val-fraction", type=float, default=0.2, help="Fraction of source groups held out")
    train.add_argument("--epochs", type=int, default=40)
    train.add_argument("--lr", type=float, default=3e-4)
    train.add_argument("--seed", type=int, default=42)
    train.add_argument("--patience", type=int, default=8)
    train.add_argument("--threshold", type=float, default=0.5, help="Fix before test evaluation")
    evaluate.add_argument("--test-split", type=Path, help="Defaults to DATA_DIR/test.txt")
    evaluate.add_argument("--checkpoint", type=Path, required=True)
    args = parser.parse_args(argv)
    if args.batch_size < 1 or args.threads < 1:
        parser.error("batch-size and threads must be positive")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA requested but unavailable; use --device cpu")
    torch.set_num_threads(args.threads)
    train_transform, val_transform = get_transforms()
    try:
        if args.command == "train":
            samples = read_samples(args.data_dir, args.train_split or args.data_dir / "trainval.txt")
            test_samples = read_samples(args.data_dir, args.test_split or args.data_dir / "test.txt")
            assert_disjoint(samples, test_samples)
            train_samples, val_samples = split_samples(samples, args.val_fraction, args.seed)
            checkpoint = train_model(
                PCBDefectDataset(train_samples, train_transform),
                PCBDefectDataset(val_samples, val_transform),
                args.output_dir,
                args.epochs,
                args.batch_size,
                args.lr,
                args.seed,
                args.threshold,
                args.device,
                args.patience,
            )
            print(f"Best checkpoint: {checkpoint}")
        else:
            samples = read_samples(args.data_dir, args.test_split or args.data_dir / "test.txt")
            evaluate_model(
                PCBDefectDataset(samples, val_transform),
                args.checkpoint,
                args.output_dir,
                args.batch_size,
                args.device,
            )
    except (ValueError, FileNotFoundError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
