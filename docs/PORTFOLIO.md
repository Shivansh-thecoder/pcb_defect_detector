# Portfolio framing: ECE / computer vision / ML engineering

## Resume bullets supported by the implementation

- Built a PCB inspection research pipeline in Python/PyTorch with a 356K-parameter CNN, six-label defect classification, and an interactive Gradio inference interface.
- Corrected evaluation leakage using source-group splits, paired-image isolation, deterministic validation, and decoded-image duplicate checks; aggregated every defect annotation into multi-label targets.
- Implemented reproducible training with training-only class weighting, early stopping, versioned checkpoints, split manifests, and per-class precision/recall/F1/AP reports with a prevalence baseline.

These describe implemented engineering work, not model quality. Add a performance bullet only after a complete held-out run, for example:

> Evaluated on [N] held-out DeepPCB images, achieving [macro F1] and [per-class recall range] at threshold [t], compared with [baseline macro F1]; recorded [hardware/protocol] inference latency.

Replace every bracket with measured evidence. Do not reuse the old 84% accuracy claim, describe this as object localization, claim production readiness, or imply embedded deployment has been demonstrated.

## Interview discussion

Explain why a PCB may have multiple defects and why six sigmoid scores/BCE fit that target better than a seven-way softmax. Show a parsed annotation with multiple labels. Explain why a clean template is an all-zero target rather than an independent seventh label that could contradict a defect prediction.

Walk through how duplicated oversampling before random splitting leaks source images, why template/test pairs and related crops must stay together, and why validation augmentation makes comparisons noisy. Show saved split membership and the test that rejects renamed copies of an image.

Discuss the compact architecture as a controlled baseline: pooling reduces parameter count, while resizing may hide tiny defects. Explain how the next experiment would use higher-resolution patches or aligned template differences, and how a localization task would require bounding-box predictions and different metrics.

Use the prevalence baseline to discuss dataset shortcuts, class support and false negatives. Relate missed opens/shorts to inspection risk without presenting dataset classification as electrical continuity testing.

## Strong next experiments

1. Complete the full dataset protocol and inspect failure cases. Compare multiple fixed seeds and familiar/unseen layout groups.
2. Compare the scratch CNN with a pretrained backbone under identical splits, resolution and metrics.
3. Evaluate a template-aware or patch-based model that preserves small defects. Split before extracting patches.
4. Only after establishing model quality, export and benchmark on a specified edge device. Report measured memory, latency, power and accuracy tradeoffs.
