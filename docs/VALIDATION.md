# Validation evidence

The following checks were executed in the development environment using Python 3.12 and CPU PyTorch. They validate pipeline behavior, not deployment suitability or a full-dataset accuracy claim.

| Check | Result |
|---|---|
| `uv sync --locked` | Dependency installation succeeded |
| `uv run ruff check .` | Passed |
| `uv run pytest -q` | 18 tests passed |
| `git diff --check` | Passed |
| Real DeepPCB parsing and training | One epoch completed on 8 images, with 4 separate validation images |
| Held-out evaluation | 4 further images evaluated; JSON metrics and CSV predictions produced |
| Gradio HTTP request | A real PCB image upload returned all six model scores |

Synthetic tests deliberately include a training split with absent positive classes and verify that the condition is surfaced. Their generated images are not a PCB benchmark.

## Real-data smoke run

Source: `tangsanli5201/DeepPCB`, revision `08e98c4db5922613fb97176eb3d6497d48260cb1`.

The local, ignored `data/smoke/` subset contains the first two listed pairs from each of `group20085`, `group00041`, and `group13000` in the upstream training split, and the first two listed pairs from `group12100` in the upstream test split. Training groups were split with seed 42 and validation fraction 0.2. Each pair includes a tested image and a clean template. Pixel overlap checks passed.

Commands executed:

```bash
uv run python main.py train --data-dir data/smoke \
  --output-dir runs/real-smoke --epochs 1 --batch-size 2
uv run python main.py eval --data-dir data/smoke \
  --checkpoint runs/real-smoke/best_model.pt \
  --output-dir runs/real-smoke-test --batch-size 2
uv run python app.py --checkpoint runs/real-smoke/best_model.pt --port 7860
```

The app was tested through `gradio_client.Client` with an image upload to `/predict`, then stopped. Local artifacts are in the ignored `runs/` directory. Use new output directories if repeating a run. The smoke subset and weights are not included in Git and are not a pretrained release.

The sample is far too small and the training too brief to support a model-quality claim. No headline accuracy is reported from this smoke run. Full-dataset training, multiple-seed evaluation, unseen-layout subgroup analysis, calibrated scores, and edge-device benchmarking remain future experiments. GitHub Actions is configured but has not been observed running remotely.
