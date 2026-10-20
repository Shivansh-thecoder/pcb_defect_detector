# Model card: PCB CNN v2

## Intended use

Educational and research work in electronics visual inspection. Image-level multi-label classification of six DeepPCB defect types; no bounding-box localization. The current model is a baseline, not a validated industrial inspection system.

## Inputs and targets

RGB or grayscale images converted to RGB, resized to 224×224, normalized using the recorded preprocessing convention. Six sigmoid outputs follow official annotation IDs: open, short, mousebite, spur, copper, pin-hole. All defect annotations in an image are aggregated; counts and locations are not modeled. Clean template images have zero positive labels. An empty valid annotation file also yields an all-zero target.

## Training and evaluation protocol

1. Keep the official test split untouched for model selection. Audit development/test image pairs and pixel hashes before training.
2. Hold out entire source-directory groups from the official trainval split. Keep template/test pairs and related crops in the same split. Default seed: 42. Directory grouping is a conservative dataset-specific proxy for source identity, not a verified physical-board identifier.
3. Apply augmentation only to training data. Compute positive loss weights from training targets only. Absent positive classes receive finite weights and generate a warning; inspect support counts and collect data if necessary.
4. Save the checkpoint with the highest validation macro F1; ties keep the earlier checkpoint. Early-stop after eight unimproved epochs by default. The first epoch saves even when F1 is zero.
5. Freeze the threshold (default 0.5) and all modeling choices before test evaluation. Preserve output directories, prediction files, and checkpoint hashes.
6. Report six-class macro and micro F1, per-class precision/recall/AP/support, false negatives, exact-match accuracy, and the training-prevalence baseline. Document which classes contribute to mean AP.

## Evidence and limitations

A full benchmark has not been run for v2. Synthetic tests and a tiny real-data smoke run demonstrate software behavior only. Legacy validation was compromised by splitting oversampled examples, stochastic validation, and assigning a multi-defect image only its first annotation. Its accuracy and confusion matrix must not be used as evidence for v2.

DeepPCB contains binarized images, manually augmented defects, and clean templates. Performance on it may not transfer to color camera images, new PCB layouts, lighting, focus, component-populated boards, or real factory defect prevalence. Many images may contain most defect types, making constant-prevalence predictions deceptively strong; inspect the baseline comparison. Template-vs-tested-image artifacts can also create shortcuts.

Pixel hashing catches exact decoded duplicates, not near duplicates or all related boards. The official test split contains both familiar and new source layouts; the report exposes shared group names but aggregate metrics do not isolate unseen-layout performance. A future study should separately analyze those subgroups and use a board-disjoint external test set.

Resizing to 224 pixels may remove tiny defects. This classifier ignores annotation boxes and cannot localize a defect, count instances, or establish DeepPCB detection mAP. Class scores are uncalibrated. An all-negative prediction does not guarantee a safe or functional PCB.

Reproducibility is seeded on the tested CPU environment. GPU kernels/platform changes can vary results; deterministic algorithms are requested with warnings for unsupported operations. The lockfile is CPU-oriented. Checkpoint deserialization uses PyTorch's weights-only loader; use trusted artifacts.

## Before claiming results publicly

- Run a complete experiment and record dataset revision, source commit, lockfile, seed, class support and split hashes. Commit source changes so `git_dirty` is false.
- Review missed defects and false positives using `predictions.csv`; report the constant-baseline comparison.
- Measure multiple fixed seeds without choosing a seed using test performance. Present variation and disclose any validation-based tuning.
- Report the evaluation population, threshold, per-class recall and sample counts alongside aggregates.
- Measure latency with warm-up, repeated timings, input size, hardware and batch size. The UI's single-request timing is diagnostic, not a deployment benchmark.
- Respect DeepPCB's stated research-only use restriction. A commercial system requires appropriate data rights and independent validation.
