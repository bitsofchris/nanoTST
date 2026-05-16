# NanoTST Project Log

This is the living handoff for the NanoTST repo. Keep it concise: current status, implemented features, next feature ideas, and pointers to deeper docs.

## Current State

As of 2026-05-16, the repo has a working Python package, CLI report runner, and local web training cockpit.

Run the cockpit:

```bash
cd /Users/chris/repos/nanoTST
.venv/bin/python web_train/app.py
```

Open:

```text
http://127.0.0.1:8000
```

## Implemented

- Package code lives in `src/nanotst/`.
- CLI report runner lives at `scripts/run_interpretability.py`.
- Web cockpit lives in `web_train/`.
- Web app supports one active training job at a time.
- Current controls include train/eval size, epochs, batch size, learning rate, model width/depth/heads/patch size, seeds, and replay persistence.
- Training controls support start, pause, resume, stop, and manual checkpoint save.
- Main views include live loss, canonical predictions, replay snapshots, and a Network tab with tensor-flow and parameter counts.
- Run artifacts are written under `runs/web/<run-id>/`.

Current run artifact shape:

```text
runs/web/<run-id>/
  config.json
  history.csv
  checkpoints/
    latest.pt
    best.pt
    manual.pt  # only if Save is clicked
  snapshots/
    epoch_001.json  # only when Persist replay snapshots is enabled
```

## Docs

- Product and architecture plan: `docs/project-plan.md`
- Current handoff/project log: `docs/project-log.md`
- Setup and baseline commands: `README.md`

## Current Principle

Behavior first. Interpretability second.

If the model cannot predict a behavior, there is no useful mechanism to interpret for that behavior. The cockpit should make behavior visible before it adds deeper mechanism views.

## Near-Term Priorities

1. Add per-family validation metrics that line up with prediction panels and replay snapshots.
2. Add richer synthetic data controls for family mix and factor ranges.
3. Add data preview/sample visualization so users can see what each family/preset generates before training.
4. Add run list, run comparison, checkpoint loading, and evaluation-only mode.
5. Add a fixed held-out secret test suite and local leaderboard over saved runs.
6. Add a narrow Interpretability tab that runs probes, attention heatmaps, ablations, and PCA on demand from a checkpoint or paused model.
7. Add safe component swaps through registries for optimizer, loss, data preset, and model preset.

## Feature Ideas To Track

- Per-family metrics: show flat, trend, sine, noisy sine, and jump losses over time.
- Prediction alignment: keep metrics, canonical visual examples, replay snapshots, and data families using the same family names where possible.
- Data controls: expose family weights, frequency range, amplitude range, trend range, offset range, noise range, jump probability, jump size range, and named presets.
- Data preview: show generated sample traces from each family as controls change.
- Network/code learning view: let users click a model component such as patch embedding, attention, FFN, or Gaussian head and see the source file, line/function/class, object created, and tensor shape transformation.
- Architecture walkthrough: show raw series -> normalization -> patching -> embedding -> transformer blocks -> Gaussian head -> next-patch prediction.
- Run comparison: compare config, parameter count, time, final/best validation, and per-family metrics.
- Secret benchmark: keep validation visible during training, but reserve a fixed deterministic test suite for final scoring and local leaderboards.
- Interpretability workflow: choose checkpoint, choose family/example, verify behavior, then inspect probes/attention/ablation/PCA.

## Dependency Notes

Use Python 3.12. Current pinned dependencies:

```toml
requires-python = ">=3.12,<3.13"
dependencies = [
    "torch==2.2.2",
    "numpy==1.26.4",
    "matplotlib==3.9.3",
]
```

Avoid heavy frontend or experiment-framework dependencies until the local workflow is proven.
