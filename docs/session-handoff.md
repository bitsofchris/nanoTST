# NanoTST Session Handoff

## Why This Repo Exists

This project started inside `/Users/chris/repos/deep-learning/code/18_time-series-transformer-from-scratch` as a tiny educational transformer for time series. The model was useful for learning how GPT-style decoder-only transformers work on continuous time-series patches.

The project is now becoming its own standalone tool in:

```text
/Users/chris/repos/nanoTST
```

The goal is not just to train a tiny model. The goal is to build a local experimentation cockpit where we can:

- configure a synthetic time-series world
- configure a tiny transformer model
- train, pause, resume, and compare runs
- watch loss and predictions evolve live
- inspect internal representations only after the model has learned behavior worth interpreting

The long-term motivation is to build intuition for time-series representation learning before moving toward market research. Synthetic data is valuable because we know the true latent factors: trend, frequency, amplitude, noise, jumps, and offset. That lets us ask clean questions that are hard to ask on market data at first.

## Core Principle

Behavior first. Interpretability second.

If the model cannot predict a concept, there is no useful mechanism to interpret for that concept. The intended workflow is:

```text
train model
  -> verify behavior on known eval families
  -> compare model/data nudges
  -> then inspect activations, probes, attention, and ablations
```

The important questions are:

- Does the model actually predict flat/trend/sine/noisy/jump examples?
- Which concepts are learned first?
- Which hyperparameters help or hurt?
- Where do trend/frequency/jump/noise representations appear inside the model?
- Which layers/heads/components causally matter for those behaviors?

## What We Are Building

A local web UI tool for NanoTST.

Desired UX:

```text
left side: controls
main area: live charts, predictions, replay, interpretability
```

Controls should include:

- synthetic data mix and diversity
- frequency/amplitude/trend/noise/jump settings
- model hyperparameters: patch size, d_model, n_heads, n_layers
- training settings: epochs, batch size, learning rate
- start, pause, resume, stop, save checkpoint

Main views should include:

- loss curves for train and validation
- per-family validation metrics
- actual vs predicted traces for canonical eval families
- uncertainty/sigma traces
- run replay by epoch, like a movie of learning
- run comparison table
- later: probe scores, attention heatmaps, ablation deltas, activation PCA

The CLI report runner is a stepping stone. The real next milestone is a web training cockpit.

## Where We Started

Original useful files in the deep-learning repo:

```text
/Users/chris/repos/deep-learning/code/18_time-series-transformer-from-scratch/nano_tst.py
/Users/chris/repos/deep-learning/code/18_time-series-transformer-from-scratch/concept_data.py
/Users/chris/repos/deep-learning/code/18_time-series-transformer-from-scratch/interpretability.py
/Users/chris/repos/deep-learning/code/18_time-series-transformer-from-scratch/ts_grammar_eval.py
/Users/chris/repos/deep-learning/code/18_time-series-transformer-from-scratch/run_interpretability.py
```

The original model:

- takes a length-512 continuous time series
- normalizes each instance
- chunks it into patches
- embeds patches
- applies decoder-only causal transformer blocks
- predicts a Gaussian distribution over the next patch

The original eval/reporting now saves:

- `history.csv`
- `predictions.csv`
- `probe_scores.csv`
- `ablation_scores.csv`
- `report.html`
- `checkpoints/latest.pt`
- `checkpoints/best.pt`

## Evidence The Toy Model Learns

In the deep-learning repo, a meaningful baseline run was created:

```text
/Users/chris/repos/deep-learning/code/18_time-series-transformer-from-scratch/images/interpretability/runs/baseline_d64_l2_e25
```

Config:

```text
epochs: 25
train series: 500
eval series: 150
d_model: 64
n_layers: 2
batch size: 64
```

Results:

```text
epoch 1:  train 1.9597 | val 1.7429
epoch 25: train 0.2623 | val 0.2660
total time: about 10.1s
seconds per epoch: about 0.40s
```

Interpretation:

The model is learning the toy synthetic task. It is not evidence of market usefulness. It is good enough to justify building a cockpit and starting behavior-first interpretability on synthetic concepts.

## New Repo State

New repo:

```text
/Users/chris/repos/nanoTST
```

Current structure:

```text
src/nanotst/
  __init__.py
  model.py
  concept_data.py
  interpretability.py
  grammar_eval.py

scripts/
  run_interpretability.py

docs/
  project-plan.md
  session-handoff.md

web_train/
  # empty placeholder

runs/
  # ignored; future run outputs
```

Added files:

```text
README.md
pyproject.toml
.python-version
.gitignore
docs/project-plan.md
docs/session-handoff.md
```

The copied code has been partially package-converted:

- `src/nanotst/model.py` imports `train_with_grammar` from `nanotst.grammar_eval`
- `scripts/run_interpretability.py` imports from `nanotst.*`
- run outputs now target `runs/interpretability/...`

## Dependency Decision

Do not use Python 3.14 for now.

A venv was initially created with Python `3.14.4`, but installing `torch==2.2.2` failed because no compatible wheel was available. PyTorch’s official install docs recommend Python `3.9-3.12` on macOS, and the existing deep-learning project already works with Python 3.12 and `torch==2.2.2`.

Decision:

- use Python `3.12.11`
- keep `torch==2.2.2`
- keep `matplotlib==3.9.3`
- do not upgrade PyTorch just to chase Python 3.14 compatibility

`pyproject.toml` now says:

```toml
requires-python = ">=3.12,<3.13"
dependencies = [
    "torch==2.2.2",
    "matplotlib==3.9.3",
]
```

`.python-version` contains:

```text
3.12.11
```

Recommended setup:

```bash
cd /Users/chris/repos/nanoTST
rm -rf .venv
/Users/chris/.pyenv/versions/3.12.11/bin/python -m venv .venv
.venv/bin/python -m pip install -e .
```

The user declined the approval request to remove/recreate `.venv`, so the current `.venv` may still be Python 3.14 and unusable for PyTorch. Recreate it with Python 3.12 before continuing.

## Important Safety/Repo Notes

The new repo is a clean standalone repo. The old deep-learning repo may have unrelated untracked/modified files; do not assume they are part of this project.

Dependencies must be pinned. The project AGENTS instructions from the deep-learning repo emphasized supply-chain safety:

- check packages before adding them
- pin exact versions
- avoid unnecessary dependencies
- ask before adding new dependencies

For the web UI, prefer minimal dependencies at first.

## Current Plan

The full plan is in:

```text
/Users/chris/repos/nanoTST/docs/project-plan.md
```

Build phases:

1. Clean package and CLI
2. Web training cockpit
3. Replay and compare
4. Interpretability tab
5. Market research bridge

## Next Immediate Steps

1. Fix the new repo venv:

```bash
cd /Users/chris/repos/nanoTST
rm -rf .venv
/Users/chris/.pyenv/versions/3.12.11/bin/python -m venv .venv
.venv/bin/python -m pip install -e .
```

2. Smoke test package imports:

```bash
PYTHONPATH=src .venv/bin/python - <<'PY'
from nanotst import NanoTST
from nanotst.concept_data import generate_labeled_data

batch = generate_labeled_data(n_series=8)
model = NanoTST(d_model=32, n_layers=2)
print(model.forward_and_loss(batch.series).item())
PY
```

3. Smoke test the migrated report runner:

```bash
.venv/bin/python -u scripts/run_interpretability.py \
  --run-name smoke \
  --epochs 1 \
  --train-series 24 \
  --eval-series 12 \
  --d-model 32 \
  --n-layers 2 \
  --batch-size 12
```

Expected output folder:

```text
runs/interpretability/runs/smoke/
```

4. Start `web_train/` implementation.

Recommended first web version:

- no React
- no heavy dashboard framework
- Python backend
- vanilla HTML/CSS/JS frontend
- browser polling every 500-1000 ms
- SVG charts or simple canvas
- one active training job at a time

First web milestone:

```bash
.venv/bin/python web_train/app.py
```

Then open:

```text
http://localhost:8000
```

Minimum useful UI:

- configure train/eval series, d_model, layers, batch size, epochs
- start training
- see live train/val loss
- see live prediction panels for canonical families
- pause/stop training
- save latest/best checkpoints

## What Not To Do Yet

Do not start with market data.

Do not overbuild interpretability before the model behavior is clear.

Do not save full activations every epoch by default. Save compact snapshots and regenerate detailed activations from checkpoints when needed.

Do not add a heavy frontend stack until the interaction model is proven.

Do not upgrade PyTorch and Python at the same time unless there is a specific need and a smoke test to validate the change.

## Mental Model

This repo should become a microscope for time-series transformers.

The synthetic world gives known truth. The tiny model gives fast iteration. The UI gives live feedback. Interpretability gives a way to connect learned behavior to internal structure.

The endgame is better judgment for market models:

- what a model has actually learned
- when it is just fitting noise
- whether uncertainty is meaningful
- whether representations separate regimes
- whether architecture/data nudges improve the right behaviors

