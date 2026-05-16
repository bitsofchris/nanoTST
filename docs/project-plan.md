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
- Interpretability: probes, attention heatmaps, ablations, PCA
- Runs: compare past runs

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

## Interpretability Questions

Only inspect mechanisms after the model has learned a behavior.

Examples:

- Trend: which layer first linearly exposes slope?
- Frequency: does frequency become more decodable after attention blocks?
- Noise: does predicted sigma increase for noisy or jumpy examples?
- Jump: which modules matter most when ablated?
- Patch size: does smaller patch size help high-frequency sine prediction?
- Depth: does more depth improve compositional patterns or just overfit?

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

### Phase 3: Replay And Compare

- Save per-epoch snapshots.
- Add an epoch slider.
- Add a run list and run comparison table.
- Compare validation loss and family metrics across runs.

### Phase 4: Interpretability Tab

- Add layer probe score views.
- Add attention heatmaps for selected canonical examples.
- Add ablation impact tables.
- Add activation PCA for selected checkpoints.

### Phase 5: Market Research Bridge

- Add real-data adapters only after the synthetic cockpit is useful.
- Preserve the same evaluation discipline: behavior first, interpretation second.
- Start with regime/anomaly/uncertainty questions before direct trading claims.

## First Web Implementation Choice

Prefer a small standard-library or minimal-dependency web stack first. If dependencies are added, pin exact versions and document why.

The first usable version can use:

- Python backend
- vanilla HTML/CSS/JS
- SVG charts or lightweight browser-side canvas
- polling every 500-1000 ms

Avoid React or a heavy dashboard framework until the interaction model is proven.

