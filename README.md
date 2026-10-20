# PCB Defect Inspector

A reproducible computer-vision project for **multi-label PCB defect classification**, built with a compact CNN from scratch in PyTorch and a Gradio inspection demo. Designed around electronics inspection problems and sound ML evaluation.

Given a PCB image, the model scores six defect types independently. A board can contain multiple types. This is an **image-level classification baseline**: it does not predict bounding boxes, and its metrics are not comparable to DeepPCB's object-detection benchmark.

**Status:** the software pipeline is tested, including a tiny real-data smoke run. A full retrained benchmark is not yet available. The legacy seven-class model and its reported 84% accuracy are not valid evidence for this version.

## What makes this project useful

- **Correct labels:** every annotation contributes to a six-element target. Clean template images have an all-zero target. Official annotation IDs map to Open Circuit, Short Circuit, Mouse Bite, Spur, Spurious Copper, and Pin Hole.
- **Leakage controls:** split source-image directory groups before augmentation. Test/template pairs and related crops stay together in development splits. Reject shared pairs, paths, and identical decoded image content across splits.
- **Independent validation:** training gets random flips and modest brightness/contrast changes; validation, test, and inference use the same deterministic preprocessing.
- **Imbalance handling:** `BCEWithLogitsLoss` uses positive weights computed from training samples only. No duplicated oversampling. Missing positive classes are reported explicitly.
- **Auditable experiments:** save seed, hyperparameters, class support, split membership, pixel hashes, Git revision/dirty state, training history, and a versioned best checkpoint. Choose checkpoints using validation macro F1, never test metrics.
- **Honest evaluation:** report per-class precision/recall/F1/AP, macro/micro F1, exact-match accuracy, and per-class TP/FP/FN/TN. Compare with a constant training-label-prevalence baseline. Export image-level scores for error analysis.
- **Practical demo:** upload an image, see multiple predicted defect types and model scores, and measure CPU preprocessing/inference time. Missing checkpoints produce an actionable message.

## Quick start

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/). The lockfile uses CPU PyTorch wheels; no GPU, credentials, or external service is required.

```bash
uv sync --locked
uv run pytest -q
uv run ruff check .
```

Obtain the [DeepPCB research dataset](https://github.com/tangsanli5201/DeepPCB), respecting its research-only use restriction:

```bash
git clone --depth 1 https://github.com/tangsanli5201/DeepPCB.git data/DeepPCB
```

The dataset root must contain `trainval.txt`, `test.txt`, and the `group*/` directories. Each split row contains a base image path and annotation path; `_test` and `_temp` image names are derived from the base path. Missing images and malformed annotations are errors, not silently discarded examples.

Train a baseline with a new output directory:

```bash
uv run python main.py train \
  --data-dir data/DeepPCB/PCBData \
  --output-dir runs/baseline \
  --epochs 40 --seed 42 --batch-size 32
```

This holds out 20% of **source groups**, not 20% of image rows. Group sizes differ, so the image fraction may differ. The official test split is checked for overlap but is not used for training or checkpoint selection. CPU is the default; `--threads` controls CPU parallelism. `--device cuda` requires a separately installed compatible CUDA PyTorch environment.

After fixing all training and threshold choices, evaluate once on the untouched official test set:

```bash
uv run python main.py eval \
  --data-dir data/DeepPCB/PCBData \
  --checkpoint runs/baseline/best_model.pt \
  --output-dir runs/baseline-test
```

Output directories must be empty to protect previous experiment evidence. Use `--help` for custom split paths, validation fraction, patience, learning rate, and the fixed decision threshold. The default threshold is 0.5. If tuning it, use validation only and document the procedure before opening test results.

Launch the demo:

```bash
uv run python app.py --checkpoint runs/baseline/best_model.pt
```

The UI can start without weights; predictions require a checkpoint trained by this version. Legacy seven-class state dictionaries are rejected. “No defect score exceeds the threshold” is a model outcome, not certification that a board is defect-free. Sigmoid scores are not calibrated confidence estimates.

## Architecture and decisions

`RGB → 3 × (Conv/ReLU/MaxPool) → adaptive 4×4 pooling → 128-unit dense layer → 6 logits`

The CNN has **356,294 parameters**. Adaptive pooling replaces the original large flattened dense layer, reducing model storage and compute requirements. Inputs are resized to 224×224 and normalized identically during evaluation and inference. Training uses AdamW, a validation-driven learning-rate scheduler, and early stopping.

This intentionally simple baseline makes the experiment understandable. Resizing can erase small defects, and binarized templates may create shortcuts. A strong next experiment is a template-aware or patch-based approach that preserves small-defect detail; object localization would need a separate detection task and IoU-based evaluation.

## Experiment artifacts

| Artifact | Purpose |
|---|---|
| `run.json` | Hyperparameters, environment details, source-group split manifests and image hashes |
| `history.json` | Training loss and validation metrics by epoch |
| `best_model.pt` | Best validation model, label order, preprocessing version, threshold and provenance |
| `metrics.json` | Held-out metrics, per-class confusion counts, baseline comparison and source-group overlap |
| `predictions.csv` | Ground truth and scores for every test image |

Average precision is undefined for a class with no positives; it is stored as `null` and excluded from the reported mean with an explicit class count. Macro F1 includes all six classes with zero-division set to zero. Review class support before interpreting either aggregate.

DeepPCB's official test split includes some source layouts shared with training. Evaluation rejects duplicate image pairs/content and reports shared source groups. Results on that split do **not** demonstrate generalization to entirely unseen PCB layouts. See the [model card](docs/MODEL_CARD.md) for further limits and a publication checklist.

## Validation and portfolio use

Run `uv run pytest -q` for regression tests covering label aggregation, group/pair leakage, duplicate image content, deterministic validation, invalid data, metrics, model shape, checkpoint compatibility, missing-model UX, and an end-to-end train/evaluate/predict cycle. Tests use small generated fixtures; they do not measure PCB accuracy. GitHub Actions runs lint and tests on pushes and pull requests.

See [validation evidence](docs/VALIDATION.md) and [resume/interview notes](docs/PORTFOLIO.md). Use measured results only after a full held-out experiment. The old confusion-matrix image is retained in `results/` as a legacy artifact; it does not describe this pipeline.

## Layout

```text
main.py                train/evaluate CLI
app.py                 lazy-loading Gradio inspection UI
src/dataset.py         strict annotations, source groups, overlap checks
src/transforms.py      training and deterministic evaluation transforms
src/model.py           compact CNN
src/train.py           reproducible training and checkpoint selection
src/evaluate.py        held-out evaluation and prediction export
src/metrics.py         multi-label metrics
src/checkpoint.py      checkpoint compatibility checks
tests/                 regression and workflow tests
docs/                  model card, validation, portfolio guidance
```

Dataset credit: [DeepPCB / On-line PCB Defect Detector On A New PCB Defect Dataset](https://github.com/tangsanli5201/DeepPCB). Dataset imagery and annotations are not distributed with this repository. Project author: [Shivansh](https://github.com/Shivansh-thecoder).
