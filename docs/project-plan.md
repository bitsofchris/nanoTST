# NanoTST Project Plan

## Name

NanoTST training cockpit and interpretability lab

## Description

This repo should become a standalone local tool for building intuition about time-series transformers. It starts with a tiny decoder-only transformer trained on synthetic time series, then adds a web UI to configure data/model/training settings and watch learning happen live.

The long-term purpose is not to pretend synthetic data is market data. The purpose is to build a controlled lab where we know the ground-truth latent factors, learn how transformer behavior changes when we nudge the data/model, and build interpretability habits before moving toward real market edge research.

## When To Use

Use this repo when experimenting with:

- synthetic time-series pattern mixtures
- patch size, depth, width, head count, and learning rate
- training dynamics and validation behavior
- prediction snapshots over training
- layer probes, attention views, ablations, and activation summaries
- run-to-run comparisons

## How It Works

The workflow should be:

```text
configure synthetic world
  -> configure NanoTST model
  -> train or resume training
  -> watch loss and predictions update
  -> save checkpoints and compact snapshots
  -> inspect internals only for behaviors the model actually learned
```

Behavior comes first. Interpretability comes second. If the model cannot predict a pattern, there is no meaningful mechanism to interpret for that pattern yet.

## Repository Shape

Target structure:

```text
src/nanotst/
  model.py              # NanoTST model and small baselines
  concept_data.py       # labeled synthetic data worlds
  grammar_eval.py       # canonical eval families
  interpretability.py   # activation capture, probes, ablations

scripts/
  run_interpretability.py

web_train/
  app.py                # local web backend
  trainer.py            # pause/resume/stop capable trainer
  static/
    index.html
    app.js
    styles.css

docs/
  project-plan.md
  project-log.md

runs/
  interpretability/
  web/
```

## UI Goal

Build a local web app that acts like an MLflow-style cockpit, but focused on learning intuition.

Left panel:

- synthetic data controls
- model hyperparameters
- training controls
- run save/load

Main tabs:

- Training: train loss, validation loss, per-family metrics, timing
- Predictions: actual vs predicted canonical families, uncertainty bands
- Replay: scrub epoch snapshots like a movie of learning
- Network: model graph, tensor shapes, and parameter counts
- Interpretability: probes, attention heatmaps, ablations, PCA
- Runs: compare past runs

## Current Status

For the concise living handoff, see `docs/project-log.md`.

The initial package, CLI report runner, and local web cockpit exist.

Implemented:

- Python 3.12 package under `src/nanotst/`
- pinned dependencies in `pyproject.toml`
- CLI report runner at `scripts/run_interpretability.py`
- standard-library web backend at `web_train/app.py`
- one active training job at a time
- start, pause, resume, stop, and manual checkpoint save
- live loss chart and canonical prediction panels
- replay slider backed by in-memory compact epoch snapshots
- optional `Persist replay snapshots` checkbox for writing replay JSON files
- Network tab with tensor-flow diagram and exact PyTorch parameter counts
- latest/best checkpoints and run artifacts under `runs/web/<run-id>/`

Still missing from the original plan:

- richer synthetic data controls for pattern mix and factor ranges
- per-family validation metrics beyond aggregate validation loss
- run list, run loading, and run comparison table
- checkpoint loading and evaluation-only mode
- held-out secret test set discipline
- interpretability views in the web UI
- explicit component swaps for loss functions, optimizers, model variants, and data sources
- leaderboard or shareable benchmark packaging

## Data Controls

The synthetic world should expose:

- train/eval series counts
- sequence length
- pattern family mix: flat, trend, sine, noisy sine, jump
- frequency range
- amplitude range
- trend range
- offset range
- noise range
- jump probability
- jump size range
- random seed

The important rule is that every sampled factor should remain labeled. That is what makes probe and interpretation work possible.

### Data Design Direction

Keep synthetic data first, but make it configurable in a controlled way.

Recommended next controls:

- family mix weights: flat, trend, sine, noisy sine, jump
- frequency, amplitude, trend, offset, noise, and jump ranges
- train/eval/secret-test seeds
- named data presets such as `easy`, `mixed`, `noisy`, `jumpy`, and `high_frequency`

Every generated series should keep labels for latent factors. Any new data source should implement the same contract:

```text
series: tensor
labels: known factors when available
family: family name
metadata: generator/source settings
```

## Model Controls

Expose:

- patch size
- d_model
- n_heads
- n_layers
- learning rate
- batch size
- Gaussian head on/off later if useful

## Training Controls

Expose:

- start
- pause after current batch or epoch
- resume
- stop
- train N more epochs
- save checkpoint
- load checkpoint

The trainer should write compact snapshots every epoch or every configured interval.

### Saving UX

Use three levels of persistence:

1. Always write minimal run recovery artifacts: `config.json`, `history.csv`, `checkpoints/latest.pt`, and `checkpoints/best.pt`.
2. Keep compact replay snapshots in memory for the active browser session so pause/replay is always available.
3. Write replay snapshots to disk only when `Persist replay snapshots` is enabled.

Manual `Save` should mean: "this is worth keeping." It should write a named checkpoint and eventually mark the run as retained/favorited for comparison.

Avoid saving full activations by default. Regenerate activations from a checkpoint when the user asks an interpretability question.

## Snapshot Format

Do not save full activations by default. Save compact, replayable summaries:

```text
runs/web/<run-id>/
  config.json
  history.csv
  snapshots/
    epoch_001.json
    epoch_005.json
    epoch_010.json
  checkpoints/
    latest.pt
    best.pt
```

Each snapshot should contain:

- epoch
- train loss
- validation loss
- per-family metrics
- canonical prediction traces
- sigma traces
- optional probe scores
- optional attention summaries

Detailed activations should be regenerated from a checkpoint for a selected batch when the user asks a specific interpretability question.

## Evaluation And Leaderboard Design

Add a fixed held-out secret test set before adding leaderboard behavior.

Recommended split:

- train: generated from the user-selected config
- validation: visible during training and used for best checkpoint selection
- secret test: deterministic, hidden from the tuning loop, run only on demand or at completion

The secret test should include canonical families and stress cases:

- flat
- up/down trend
- low/high frequency sine
- noisy sine
- jump
- mixed trend+sine+jump
- out-of-range stress cases, clearly labeled as stress tests

Leaderboard should be local-first at first:

- compare runs in `runs/web/`
- rank by secret-test aggregate and per-family metrics
- show config, parameter count, training time, and checkpoint path

Only later consider public/shared leaderboards. For public use, freeze benchmark definitions and version the evaluation suite so scores remain meaningful.

## Interpretability Questions

Only inspect mechanisms after the model has learned a behavior.

Examples:

- Trend: which layer first linearly exposes slope?
- Frequency: does frequency become more decodable after attention blocks?
- Noise: does predicted sigma increase for noisy or jumpy examples?
- Jump: which modules matter most when ablated?
- Patch size: does smaller patch size help high-frequency sine prediction?
- Depth: does more depth improve compositional patterns or just overfit?

### Interpretability UX Direction

The web interpretability tab should start narrow:

- choose a saved checkpoint
- choose an eval family or canonical case
- run probes on known factors
- show attention heatmap for selected layer/head/case
- show ablation deltas by block component
- show activation PCA colored by true labels

Do not run these continuously during training. Run them on demand against a checkpoint or paused model.

The external note `2026-05-16 - interpretability for time series` should be treated as inspiration if available, but the repo must keep enough local docs to be understandable without that note.

## Component Swap Design

Make components swappable through registries rather than ad hoc branches.

Safe first swaps:

- optimizer: `adamw`, then maybe `sgd`
- loss: Gaussian NLL, MSE baseline
- data preset: synthetic generator configurations
- model size presets: tiny, small, medium

Later swaps:

- model component variants: attention block, FFN width, Gaussian head on/off
- patching strategies
- real or external data adapters

Each swappable component should record its name and parameters into `config.json`, and any run comparison should display these choices.

Do not add a dependency-heavy experiment framework yet. A small local registry in Python is enough until the interaction model is proven.

## Build Phases

### Phase 1: Clean Package And CLI

- Keep the migrated model working.
- Save every run into a unique folder.
- Keep the HTML report as the non-web fallback.
- Make imports package-safe.
- Add setup docs.

### Phase 2: Web Training Cockpit

- Add a local backend.
- Add a minimal vanilla HTML/JS frontend.
- Start/pause/resume/stop one active training job.
- Stream or poll live training state.
- Show loss curves and prediction panels.
- Show model tensor-flow and parameter-count views.

### Phase 3: Replay And Compare

- Save per-epoch snapshots.
- Add an epoch slider.
- Add a run list and run comparison table.
- Compare validation loss and family metrics across runs.
- Add explicit run retention/favorite state.
- Add checkpoint loading and evaluation-only mode.

### Phase 4: Interpretability Tab

- Add layer probe score views.
- Add attention heatmaps for selected canonical examples.
- Add ablation impact tables.
- Add activation PCA for selected checkpoints.

### Phase 5: Market Research Bridge

- Add real-data adapters only after the synthetic cockpit is useful.
- Preserve the same evaluation discipline: behavior first, interpretation second.
- Start with regime/anomaly/uncertainty questions before direct trading claims.

### Phase 6: Shareable Benchmark

- Freeze a versioned synthetic benchmark suite.
- Add local leaderboard from run artifacts.
- Add exportable run summaries.
- Consider public leaderboard only after benchmark/versioning discipline exists.

## First Web Implementation Choice

Prefer a small standard-library or minimal-dependency web stack first. If dependencies are added, pin exact versions and document why.

The first usable version can use:

- Python backend
- vanilla HTML/CSS/JS
- SVG charts or lightweight browser-side canvas
- polling every 500-1000 ms

Avoid React or a heavy dashboard framework until the interaction model is proven.
