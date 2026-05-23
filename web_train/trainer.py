from __future__ import annotations

import csv
from dataclasses import asdict, dataclass
from datetime import datetime
import json
from pathlib import Path
import threading
import time
import traceback

import torch

from nanotst.concept_data import FAMILY_NAMES, generate_labeled_data, make_concept_cases, make_family_preview
from nanotst.interpretability import capture_activations, probe_concepts, summarize_tokens
from nanotst.model import NanoTST


REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = REPO_ROOT / "runs" / "web"
MASE_DENOM_EPS = 1e-4


@dataclass
class TrainingConfig:
    run_name: str | None = None
    train_series: int = 500
    eval_series: int = 150
    epochs: int = 25
    batch_size: int = 64
    lr: float = 3e-4
    d_model: int = 64
    n_heads: int = 4
    n_layers: int = 2
    series_length: int = 512
    patch_size: int = 32
    seed: int = 77
    eval_seed: int = 78
    flat_weight: float = 1.0
    trend_weight: float = 1.0
    sine_weight: float = 1.0
    noisy_sine_weight: float = 1.0
    jump_weight: float = 1.0
    freq_min: float = 2.0
    freq_max: float = 20.0
    amplitude_min: float = 0.5
    amplitude_max: float = 2.5
    trend_min: float = -0.5
    trend_max: float = 0.5
    offset_min: float = -5.0
    offset_max: float = 5.0
    noise_min: float = 0.02
    noise_max: float = 0.20
    jump_prob: float = 1.0
    jump_size_min: float = -2.5
    jump_size_max: float = 2.5
    record_snapshots: bool = False

    @classmethod
    def from_payload(cls, payload: dict) -> "TrainingConfig":
        fields = {field.name for field in cls.__dataclass_fields__.values()}
        data = {key: value for key, value in payload.items() if key in fields}
        config = cls(**data)
        config._validate()
        return config

    def _validate(self) -> None:
        int_fields = [
            "train_series",
            "eval_series",
            "epochs",
            "batch_size",
            "d_model",
            "n_heads",
            "n_layers",
            "series_length",
            "patch_size",
            "seed",
            "eval_seed",
        ]
        for name in int_fields:
            value = int(getattr(self, name))
            setattr(self, name, value)
        self.lr = float(self.lr)
        float_fields = [
            "flat_weight",
            "trend_weight",
            "sine_weight",
            "noisy_sine_weight",
            "jump_weight",
            "freq_min",
            "freq_max",
            "amplitude_min",
            "amplitude_max",
            "trend_min",
            "trend_max",
            "offset_min",
            "offset_max",
            "noise_min",
            "noise_max",
            "jump_prob",
            "jump_size_min",
            "jump_size_max",
        ]
        for name in float_fields:
            setattr(self, name, float(getattr(self, name)))
        self.record_snapshots = bool(self.record_snapshots)
        if self.train_series < 1 or self.eval_series < 1:
            raise ValueError("train_series and eval_series must be positive")
        if self.epochs < 1 or self.batch_size < 1:
            raise ValueError("epochs and batch_size must be positive")
        if self.d_model < 1 or self.n_heads < 1 or self.n_layers < 1:
            raise ValueError("model dimensions must be positive")
        if self.d_model % self.n_heads != 0:
            raise ValueError("d_model must be divisible by n_heads")
        if self.series_length < 2:
            raise ValueError("series_length must be at least 2")
        if self.patch_size < 1 or self.series_length % self.patch_size != 0:
            raise ValueError("patch_size must divide series_length")
        if self.series_length // self.patch_size < 2:
            raise ValueError("series_length must contain at least two patches")
        if self.lr <= 0:
            raise ValueError("lr must be positive")
        weights = [self.flat_weight, self.trend_weight, self.sine_weight, self.noisy_sine_weight, self.jump_weight]
        if any(weight < 0 for weight in weights) or sum(weights) <= 0:
            raise ValueError("family weights must be non-negative and at least one must be positive")
        for min_name, max_name in [
            ("freq_min", "freq_max"),
            ("amplitude_min", "amplitude_max"),
            ("trend_min", "trend_max"),
            ("offset_min", "offset_max"),
            ("noise_min", "noise_max"),
            ("jump_size_min", "jump_size_max"),
        ]:
            if getattr(self, max_name) < getattr(self, min_name):
                raise ValueError(f"{max_name} must be >= {min_name}")
        if not 0 <= self.jump_prob <= 1:
            raise ValueError("jump_prob must be between 0 and 1")

    def family_weights(self) -> dict[str, float]:
        return {
            "flat": self.flat_weight,
            "trend": self.trend_weight,
            "sine": self.sine_weight,
            "noisy_sine": self.noisy_sine_weight,
            "jump": self.jump_weight,
        }

    def data_kwargs(self) -> dict:
        return {
            "family_weights": self.family_weights(),
            "freq_range": (self.freq_min, self.freq_max),
            "amplitude_range": (self.amplitude_min, self.amplitude_max),
            "trend_range": (self.trend_min, self.trend_max),
            "offset_range": (self.offset_min, self.offset_max),
            "noise_range": (self.noise_min, self.noise_max),
            "jump_prob": self.jump_prob,
            "jump_size_range": (self.jump_size_min, self.jump_size_max),
        }


def iter_batches(data: torch.Tensor, batch_size: int):
    for i in range(0, len(data), batch_size):
        batch = data[i : i + batch_size]
        if len(batch) > 0:
            yield batch


def eval_loss(model: NanoTST, data: torch.Tensor, batch_size: int) -> float:
    was_training = model.training
    model.eval()
    total_loss, n = 0.0, 0
    with torch.no_grad():
        for batch in iter_batches(data, batch_size):
            total_loss += model.forward_and_loss(batch).item()
            n += 1
    if was_training:
        model.train()
    return total_loss / max(n, 1)


def eval_family_losses(model: NanoTST, batch, batch_size: int) -> dict[str, float | None]:
    family_ids = batch.labels.get("family_id")
    if family_ids is None:
        return {}
    losses = {}
    for family_index, family_name in enumerate(FAMILY_NAMES):
        idx = torch.where(family_ids == family_index)[0]
        if len(idx) == 0:
            losses[family_name] = None
            continue
        losses[family_name] = eval_loss(model, batch.series[idx], batch_size)
    return losses


def eval_model_errors(model: NanoTST, data: torch.Tensor, batch_size: int) -> dict[str, float]:
    was_training = model.training
    model.eval()
    totals = {"model_mse": 0.0, "model_mae": 0.0}
    n = 0
    with torch.no_grad():
        for batch in iter_batches(data, batch_size):
            mu, _sigma = model(batch)
            x_norm = (batch - model.norm.mean) / model.norm.std
            patches = x_norm.view(batch.shape[0], -1, model.ps)
            target = patches[:, 1:]
            model_pred = mu[:, :-1]
            err = model_pred - target
            totals["model_mse"] += (err**2).mean().item()
            totals["model_mae"] += err.abs().mean().item()
            n += 1
    if was_training:
        model.train()
    return {key: value / max(n, 1) for key, value in totals.items()}


def eval_static_baselines(data: torch.Tensor, patch_size: int, batch_size: int, seasonal_lag: int = 4) -> dict[str, float]:
    totals = {
        "naive_mse": 0.0,
        "naive_mae": 0.0,
        "seasonal_naive_mse": 0.0,
        "seasonal_naive_mae": 0.0,
    }
    n = 0
    for batch in iter_batches(data, batch_size):
        mean = batch.mean(dim=-1, keepdim=True)
        std = batch.std(dim=-1, keepdim=True) + 1e-5
        x_norm = (batch - mean) / std
        patches = x_norm.view(batch.shape[0], -1, patch_size)
        target = patches[:, 1:]
        naive_pred = patches[:, :-1]
        naive_err = naive_pred - target
        totals["naive_mse"] += (naive_err**2).mean().item()
        totals["naive_mae"] += naive_err.abs().mean().item()
        if patches.shape[1] > seasonal_lag:
            seasonal_target = patches[:, seasonal_lag:]
            seasonal_pred = patches[:, :-seasonal_lag]
            seasonal_err = seasonal_pred - seasonal_target
            totals["seasonal_naive_mse"] += (seasonal_err**2).mean().item()
            totals["seasonal_naive_mae"] += seasonal_err.abs().mean().item()
        else:
            totals["seasonal_naive_mse"] += float("nan")
            totals["seasonal_naive_mae"] += float("nan")
        n += 1
    return {key: value / max(n, 1) for key, value in totals.items()}


def collect_predictions(model: NanoTST, max_points: int = 160) -> dict:
    was_training = model.training
    model.eval()
    cases = {}
    stride = max(1, (model.context_len - model.ps) // max_points)
    with torch.no_grad():
        for name, series in make_concept_cases(length=model.context_len).items():
            mu, sigma = model(series)
            x_norm = (series - model.norm.mean) / model.norm.std
            patches = x_norm.view(1, -1, model.ps)
            target = patches[0, 1:].reshape(-1)
            pred = mu[0, :-1].reshape(-1)
            target_original = model.norm.denormalize(target).reshape(-1)
            pred_original = model.norm.denormalize(pred).reshape(-1)
            sig = sigma[0, :-1].reshape(-1)
            points = []
            for idx in range(0, len(target), stride):
                points.append(
                    {
                        "t": int(idx + model.ps),
                        "actual": float(target[idx].item()),
                        "pred": float(pred[idx].item()),
                        "actual_original": float(target_original[idx].item()),
                        "pred_original": float(pred_original[idx].item()),
                        "sigma": float(sig[idx].item()),
                    }
                )
            cases[name] = points[:max_points]
    if was_training:
        model.train()
    return cases


def collect_attention_heatmap(model: NanoTST, case_name: str, layer: int, head: int) -> dict:
    cases = make_concept_cases(length=model.context_len)
    if case_name not in cases:
        raise ValueError(f"unknown case: {case_name}")
    if layer < 0 or layer >= len(model.blocks):
        raise ValueError(f"layer must be between 0 and {len(model.blocks) - 1}")
    n_heads = model.blocks[layer].attn.n_heads
    if head < 0 or head >= n_heads:
        raise ValueError(f"head must be between 0 and {n_heads - 1}")

    was_training = model.training
    model.eval()
    with torch.no_grad():
        _mu, _sigma = model(cases[case_name])
        attn = model.blocks[layer].attn.last_attn[0, head].detach().cpu()
    if was_training:
        model.train()
    return {
        "case": case_name,
        "layer": layer,
        "head": head,
        "patch_size": model.ps,
        "matrix": [[float(value) for value in row] for row in attn.tolist()],
    }


def collect_probe_panel(model: NanoTST, config: TrainingConfig, factor: str = "family_id", summary: str = "last") -> dict:
    batch = generate_labeled_data(
        n_series=max(80, min(300, config.eval_series)),
        length=config.series_length,
        seed=config.eval_seed,
        **config.data_kwargs(),
    )
    results = probe_concepts(model, batch.series, batch.labels, summary=summary)
    rows = [
        {
            "layer": result.layer,
            "factor": result.concept,
            "score": float(result.score),
            "score_label": _probe_score_label(result.concept),
        }
        for result in results
    ]
    factors = sorted({row["factor"] for row in rows})
    selected = factor if factor in factors else factors[0]
    return {
        "factor": selected,
        "summary": summary,
        "factors": factors,
        "layers": _activation_layer_names(model),
        "rows": rows,
        "selected_rows": [row for row in rows if row["factor"] == selected],
        "help": {
            "probe": "A probe is a small readout trained on frozen activations. It asks whether a known data factor is easy to read at a layer.",
            "score": "Higher is better. Family and jump-present use accuracy; continuous factors use R2, where 1 is perfect and 0 is about baseline.",
        },
    }


def collect_feature_browser(
    model: NanoTST,
    config: TrainingConfig,
    layer: str = "final_norm",
    factor: str = "freq",
    feature: int | None = None,
    summary: str = "last",
) -> dict:
    batch = generate_labeled_data(
        n_series=max(80, min(300, config.eval_series)),
        length=config.series_length,
        seed=config.eval_seed,
        **config.data_kwargs(),
    )
    cache, _attn, _output = capture_activations(model, batch.series)
    if layer not in cache:
        layer = "final_norm" if "final_norm" in cache else next(iter(cache))
    x = summarize_tokens(cache[layer], mode=summary).float()
    labels = _numeric_labels(batch.labels)
    if factor not in labels:
        factor = "freq"
    target = labels[factor].float()
    scores = []
    for idx in range(x.shape[1]):
        scores.append((idx, abs(_pearson(x[:, idx], target))))
    scores.sort(key=lambda item: item[1], reverse=True)
    top_features = [{"feature": idx, "score": float(score)} for idx, score in scores[:20]]
    if feature is None or feature < 0 or feature >= x.shape[1]:
        feature = top_features[0]["feature"] if top_features else 0

    activation = x[:, feature]
    top_idx = torch.topk(activation, k=min(6, activation.numel())).indices.tolist()
    low_idx = torch.topk(-activation, k=min(3, activation.numel())).indices.tolist()
    examples = [
        _feature_example("top", rank, idx, batch, activation, model.ps)
        for rank, idx in enumerate(top_idx, start=1)
    ] + [
        _feature_example("low", rank, idx, batch, activation, model.ps)
        for rank, idx in enumerate(low_idx, start=1)
    ]
    correlations = [
        {"factor": name, "corr": float(_pearson(activation, values.float()))}
        for name, values in labels.items()
    ]
    correlations.sort(key=lambda row: abs(row["corr"]), reverse=True)
    return {
        "layer": layer,
        "factor": factor,
        "feature": int(feature),
        "summary": summary,
        "layers": list(cache.keys()),
        "factors": sorted(labels.keys()),
        "top_features": top_features,
        "correlations": correlations,
        "histogram": _histogram(activation),
        "examples": examples,
        "help": {
            "feature": "This first browser treats one activation dimension as a candidate feature. Later this can be replaced by SAE features.",
            "top": "Top activating examples are the eval traces where this activation dimension is largest.",
        },
    }


def collect_intervention(
    model: NanoTST,
    case_name: str,
    target: str,
    scale: float,
    max_points: int = 160,
) -> dict:
    cases = make_concept_cases(length=model.context_len)
    if case_name not in cases:
        raise ValueError(f"unknown case: {case_name}")
    module = _intervention_module(model, target)
    scale = float(scale)
    if scale < -2 or scale > 3:
        raise ValueError("scale must be between -2 and 3")

    series = cases[case_name]
    was_training = model.training
    model.eval()
    with torch.no_grad():
        base_loss = model.forward_and_loss(series).item()
        base_points = _prediction_points(model, series, max_points)
    handle = module.register_forward_hook(lambda _module, _inputs, output: output * scale)
    try:
        with torch.no_grad():
            intervened_loss = model.forward_and_loss(series).item()
            intervened_points = _prediction_points(model, series, max_points)
    finally:
        handle.remove()
        if was_training:
            model.train()
    return {
        "case": case_name,
        "target": target,
        "scale": scale,
        "base_loss": base_loss,
        "intervened_loss": intervened_loss,
        "delta": intervened_loss - base_loss,
        "points": [
            {
                "t": base["t"],
                "actual": base["actual"],
                "base": base["pred"],
                "intervened": changed["pred"],
            }
            for base, changed in zip(base_points, intervened_points)
        ],
        "help": {
            "scale": "Scale 1 is normal behavior, 0 ablates the target, values below 1 dampen it, and values above 1 amplify it.",
            "delta": "Positive delta means the intervention made loss worse for this case; negative delta means it helped under this metric.",
        },
    }


def describe_network(config: TrainingConfig) -> dict:
    model = NanoTST(
        patch_size=config.patch_size,
        d_model=config.d_model,
        n_heads=config.n_heads,
        n_layers=config.n_layers,
        context_len=config.series_length,
    )
    n_patches = config.series_length // config.patch_size
    head_dim = config.d_model // config.n_heads
    modules = [
        ("Instance norm", "norm", "per-series normalization", 0),
        ("Patch embedding", "embed.proj", f"{config.patch_size} -> {config.d_model}", _count_params(model.embed.proj)),
        ("Position embedding", "pos", f"{n_patches} learned patch positions", _count_params(model.pos)),
    ]

    for idx, block in enumerate(model.blocks):
        prefix = f"blocks.{idx}"
        modules.extend(
            [
                (f"Block {idx} norm 1", f"{prefix}.norm1", f"scale+bias for {config.d_model} channels", _count_params(block.norm1)),
                (
                    f"Block {idx} attention",
                    f"{prefix}.attn",
                    f"{config.n_heads} heads, head_dim {head_dim}",
                    _count_params(block.attn),
                ),
                (f"Block {idx} norm 2", f"{prefix}.norm2", f"scale+bias for {config.d_model} channels", _count_params(block.norm2)),
                (f"Block {idx} FFN", f"{prefix}.ffn", f"{config.d_model} -> {config.d_model * 4} -> {config.d_model}", _count_params(block.ffn)),
            ]
        )

    modules.extend(
        [
            ("Final norm", "final_norm", f"scale+bias for {config.d_model} channels", _count_params(model.final_norm)),
            ("Gaussian head", "head", f"two {config.d_model} -> {config.patch_size} projections", _count_params(model.head)),
        ]
    )

    total = _count_params(model)
    return {
        "config": asdict(config),
        "total_params": total,
        "trainable_params": sum(parameter.numel() for parameter in model.parameters() if parameter.requires_grad),
        "n_patches": n_patches,
        "flow": _network_flow(config, n_patches, head_dim),
        "modules": [
            {"label": label, "path": path, "shape": shape, "params": params}
            for label, path, shape, params in modules
        ],
    }


def preview_data(config: TrainingConfig) -> dict:
    return {"families": make_family_preview(asdict(config))}


def list_runs(limit: int = 100) -> dict:
    rows = []
    if not RUN_ROOT.exists():
        return {"runs": rows}

    for run_dir in sorted(RUN_ROOT.iterdir(), key=lambda path: path.stat().st_mtime, reverse=True):
        if not run_dir.is_dir():
            continue
        config = _read_json_file(run_dir / "config.json")
        history = _read_history(run_dir / "history.csv")
        last = history[-1] if history else {}
        best = min((row.get("val_loss") for row in history if row.get("val_loss") is not None), default=None)
        trained_epochs = max((row.get("epoch", 0) for row in history if isinstance(row.get("epoch"), int)), default=0)
        rows.append(
            {
                "run_id": run_dir.name,
                "out_dir": str(run_dir),
                "updated_at": datetime.fromtimestamp(run_dir.stat().st_mtime).isoformat(timespec="seconds"),
                "epochs": trained_epochs,
                "target_epochs": config.get("epochs"),
                "train_series": config.get("train_series"),
                "eval_series": config.get("eval_series"),
                "d_model": config.get("d_model"),
                "n_heads": config.get("n_heads"),
                "n_layers": config.get("n_layers"),
                "series_length": config.get("series_length"),
                "patch_size": config.get("patch_size"),
                "lr": config.get("lr"),
                "final_train_loss": last.get("train_loss"),
                "final_val_loss": last.get("val_loss"),
                "final_model_mse": last.get("val_model_mse"),
                "final_naive_mse": last.get("val_naive_mse"),
                "final_seasonal_naive_mse": last.get("val_seasonal_naive_mse"),
                "final_mase": last.get("val_mase"),
                "final_seasonal_mase": last.get("val_seasonal_mase"),
                "best_val_loss": best,
                "family_losses": {family: last.get(f"val_{family}_loss") for family in FAMILY_NAMES},
                "elapsed_seconds": last.get("elapsed_seconds"),
            }
        )
        if len(rows) >= limit:
            break
    return {"runs": rows}


def _read_json_file(path: Path) -> dict:
    if not path.exists():
        return {}
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return {}


def _read_history(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    try:
        with open(path, newline="") as f:
            for row in csv.DictReader(f):
                rows.append({key: _parse_float(value) for key, value in row.items()})
    except OSError:
        return []
    return rows


def _parse_float(value):
    if value in {None, ""}:
        return None
    try:
        parsed = float(value)
    except ValueError:
        return value
    if parsed.is_integer():
        return int(parsed)
    return parsed


def _safe_scaled_error(model_error: float, baseline_error: float | None) -> float | None:
    if baseline_error is None or not torch.isfinite(torch.tensor(float(baseline_error))):
        return None
    if abs(float(baseline_error)) < MASE_DENOM_EPS:
        return None
    return float(model_error) / float(baseline_error)


def _count_params(module: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


def _activation_layer_names(model: NanoTST) -> list[str]:
    return ["embed"] + [f"blocks.{idx}.resid" for idx in range(len(model.blocks))] + ["final_norm"]


def _probe_score_label(factor: str) -> str:
    if factor in {"family_id", "has_jump"}:
        return "accuracy"
    return "R2"


def _numeric_labels(labels: dict) -> dict[str, torch.Tensor]:
    wanted = ["family_id", "freq", "amplitude", "trend", "offset", "noise_std", "has_jump", "jump_pos", "jump_size"]
    return {name: labels[name].float() for name in wanted if name in labels}


def _pearson(x: torch.Tensor, y: torch.Tensor) -> float:
    x = x.float()
    y = y.float()
    x = x - x.mean()
    y = y - y.mean()
    denom = torch.sqrt((x**2).sum() * (y**2).sum()).clamp_min(1e-8)
    return float(((x * y).sum() / denom).item())


def _histogram(values: torch.Tensor, bins: int = 16) -> list[dict]:
    values = values.float()
    lo = float(values.min().item())
    hi = float(values.max().item())
    if hi == lo:
        return [{"x0": lo, "x1": hi, "count": int(values.numel())}]
    counts = torch.histc(values, bins=bins, min=lo, max=hi)
    width = (hi - lo) / bins
    return [
        {"x0": lo + idx * width, "x1": lo + (idx + 1) * width, "count": int(count.item())}
        for idx, count in enumerate(counts)
    ]


def _feature_example(kind: str, rank: int, idx: int, batch, activation: torch.Tensor, patch_size: int) -> dict:
    series = batch.series[idx]
    stride = max(1, series.numel() // 140)
    family_id = int(batch.labels["family_id"][idx].item())
    return {
        "kind": kind,
        "rank": rank,
        "activation": float(activation[idx].item()),
        "family": FAMILY_NAMES[family_id],
        "labels": {
            "freq": float(batch.labels["freq"][idx].item()),
            "amplitude": float(batch.labels["amplitude"][idx].item()),
            "trend": float(batch.labels["trend"][idx].item()),
            "offset": float(batch.labels["offset"][idx].item()),
            "noise_std": float(batch.labels["noise_std"][idx].item()),
            "has_jump": float(batch.labels["has_jump"][idx].item()),
            "jump_size": float(batch.labels["jump_size"][idx].item()),
        },
        "patch_size": patch_size,
        "points": [
            {"t": int(pos), "value": float(series[pos].item())}
            for pos in range(0, series.numel(), stride)
        ][:140],
    }


def _intervention_module(model: NanoTST, target: str) -> torch.nn.Module:
    if target == "final_norm":
        return model.final_norm
    parts = target.split(".")
    if len(parts) == 3 and parts[0] == "blocks":
        idx = int(parts[1])
        if idx < 0 or idx >= len(model.blocks):
            raise ValueError(f"layer must be between 0 and {len(model.blocks) - 1}")
        if parts[2] == "attn":
            return model.blocks[idx].attn
        if parts[2] == "ffn":
            return model.blocks[idx].ffn
    raise ValueError(f"unknown intervention target: {target}")


def _prediction_points(model: NanoTST, series: torch.Tensor, max_points: int = 160) -> list[dict]:
    mu, sigma = model(series)
    x_norm = (series - model.norm.mean) / model.norm.std
    patches = x_norm.view(1, -1, model.ps)
    target = patches[0, 1:].reshape(-1)
    pred = mu[0, :-1].reshape(-1)
    target_original = model.norm.denormalize(target).reshape(-1)
    pred_original = model.norm.denormalize(pred).reshape(-1)
    sig = sigma[0, :-1].reshape(-1)
    stride = max(1, len(target) // max_points)
    return [
        {
            "t": int(idx + model.ps),
            "actual": float(target[idx].item()),
            "pred": float(pred[idx].item()),
            "actual_original": float(target_original[idx].item()),
            "pred_original": float(pred_original[idx].item()),
            "sigma": float(sig[idx].item()),
        }
        for idx in range(0, len(target), stride)
    ][:max_points]


def _network_flow(config: TrainingConfig, n_patches: int, head_dim: int) -> list[dict]:
    block_children = [
        {
            "label": "LayerNorm",
            "shape": f"(B, {n_patches}, {config.d_model})",
            "detail": f"2 x {config.d_model} params",
        },
        {
            "label": "Q/K/V",
            "shape": f"3 x (B, {config.n_heads}, {n_patches}, {head_dim})",
            "detail": f"{config.d_model} -> {3 * config.d_model}",
        },
        {
            "label": "Causal attention",
            "shape": f"(B, {config.n_heads}, {n_patches}, {n_patches})",
            "detail": "masked patch-to-patch weights",
        },
        {
            "label": "Attention out",
            "shape": f"(B, {n_patches}, {config.d_model})",
            "detail": "residual add",
        },
        {
            "label": "LayerNorm",
            "shape": f"(B, {n_patches}, {config.d_model})",
            "detail": f"2 x {config.d_model} params",
        },
        {
            "label": "FFN hidden",
            "shape": f"(B, {n_patches}, {config.d_model * 4})",
            "detail": f"{config.d_model} -> {config.d_model * 4} -> {config.d_model}",
        },
        {
            "label": "Block out",
            "shape": f"(B, {n_patches}, {config.d_model})",
            "detail": "residual add",
        },
    ]
    return [
        {
            "label": "Raw series",
            "shape": f"(B, {config.series_length})",
            "detail": "continuous values",
        },
        {
            "label": "Normalize",
            "shape": f"(B, {config.series_length})",
            "detail": "per-series mean/std",
        },
        {
            "label": "Patch",
            "shape": f"(B, {n_patches}, {config.patch_size})",
            "detail": f"{config.series_length} / {config.patch_size}",
        },
        {
            "label": "Embed + position",
            "shape": f"(B, {n_patches}, {config.d_model})",
            "detail": f"patch vector -> d_model {config.d_model}",
        },
        {
            "label": f"Transformer block x{config.n_layers}",
            "shape": f"(B, {n_patches}, {config.d_model})",
            "detail": "same outer tensor shape through every block",
            "children": block_children,
        },
        {
            "label": "Final norm",
            "shape": f"(B, {n_patches}, {config.d_model})",
            "detail": f"2 x {config.d_model} params",
        },
        {
            "label": "Gaussian head",
            "shape": f"mu,sigma: (B, {n_patches}, {config.patch_size})",
            "detail": "next-patch distribution",
        },
    ]


class TrainingJob:
    def __init__(self, config: TrainingConfig):
        self.config = config
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        safe_name = "".join(c if c.isalnum() or c in "-_" else "_" for c in (config.run_name or timestamp))
        self.run_id = safe_name or timestamp
        self.out_dir = RUN_ROOT / self.run_id
        self.snapshots_dir = self.out_dir / "snapshots"
        self.ckpt_dir = self.out_dir / "checkpoints"
        self.lock = threading.RLock()
        self.pause_cond = threading.Condition(self.lock)
        self.stop_requested = False
        self.pause_requested = False
        self.status = "created"
        self.error: str | None = None
        self.history: list[dict] = []
        self.predictions: dict = {}
        self.snapshots: list[dict] = []
        self.current_epoch = 0
        self.best_val = float("inf")
        self.started_at: float | None = None
        self.completed_at: float | None = None
        self.thread = threading.Thread(target=self._run, name=f"nanotst-{self.run_id}", daemon=True)

    def start(self) -> None:
        with self.lock:
            self.status = "running"
        self.thread.start()

    def pause(self) -> None:
        with self.lock:
            if self.status == "running":
                self.pause_requested = True

    def resume(self) -> None:
        with self.pause_cond:
            self.pause_requested = False
            if self.status == "paused":
                self.status = "running"
            self.pause_cond.notify_all()

    def stop(self) -> None:
        with self.pause_cond:
            self.stop_requested = True
            self.pause_requested = False
            if self.status in {"running", "paused", "created"}:
                self.status = "stopping"
            self.pause_cond.notify_all()

    def snapshot(self) -> dict:
        with self.lock:
            elapsed = None
            if self.started_at is not None:
                end = self.completed_at or time.perf_counter()
                elapsed = end - self.started_at
            return {
                "run_id": self.run_id,
                "status": self.status,
                "error": self.error,
                "config": asdict(self.config),
                "current_epoch": self.current_epoch,
                "history": list(self.history),
                "predictions": self.predictions,
                "snapshots": list(self.snapshots),
                "best_val_loss": None if self.best_val == float("inf") else self.best_val,
                "elapsed_seconds": elapsed,
                "out_dir": str(self.out_dir),
            }

    def save_checkpoint(self, name: str = "manual.pt") -> Path:
        with self.lock:
            if not hasattr(self, "model"):
                raise RuntimeError("model is not initialized yet")
            self.ckpt_dir.mkdir(parents=True, exist_ok=True)
            path = self.ckpt_dir / name
            torch.save(
                {
                    "epoch": self.current_epoch,
                    "model_state": self.model.state_dict(),
                    "history": self.history,
                    "config": asdict(self.config),
                },
                path,
            )
            return path

    def attention_heatmap(self, case_name: str, layer: int, head: int) -> dict:
        with self.lock:
            if not hasattr(self, "model"):
                raise RuntimeError("model is not initialized yet")
            return collect_attention_heatmap(self.model, case_name, layer, head)

    def probe_panel(self, factor: str, summary: str) -> dict:
        with self.lock:
            if not hasattr(self, "model"):
                raise RuntimeError("model is not initialized yet")
            return collect_probe_panel(self.model, self.config, factor=factor, summary=summary)

    def feature_browser(self, layer: str, factor: str, feature: int | None, summary: str) -> dict:
        with self.lock:
            if not hasattr(self, "model"):
                raise RuntimeError("model is not initialized yet")
            return collect_feature_browser(
                self.model,
                self.config,
                layer=layer,
                factor=factor,
                feature=feature,
                summary=summary,
            )

    def intervention(self, case_name: str, target: str, scale: float) -> dict:
        with self.lock:
            if not hasattr(self, "model"):
                raise RuntimeError("model is not initialized yet")
            return collect_intervention(self.model, case_name, target, scale)

    def _run(self) -> None:
        try:
            self._prepare_run_dir()
            data_kwargs = self.config.data_kwargs()
            train_batch = generate_labeled_data(
                n_series=self.config.train_series,
                length=self.config.series_length,
                seed=self.config.seed,
                **data_kwargs,
            )
            eval_batch = generate_labeled_data(
                n_series=self.config.eval_series,
                length=self.config.series_length,
                seed=self.config.eval_seed,
                **data_kwargs,
            )
            self.model = NanoTST(
                patch_size=self.config.patch_size,
                d_model=self.config.d_model,
                n_heads=self.config.n_heads,
                n_layers=self.config.n_layers,
                context_len=self.config.series_length,
            )
            optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.config.lr)
            val_static_baselines = eval_static_baselines(
                eval_batch.series,
                patch_size=self.config.patch_size,
                batch_size=self.config.batch_size,
            )
            self.started_at = time.perf_counter()
            self._record_eval_snapshot(
                epoch=0,
                train_loss=eval_loss(self.model, train_batch.series, self.config.batch_size),
                eval_batch=eval_batch,
                val_static_baselines=val_static_baselines,
                epoch_seconds=0.0,
            )
            self._save_latest("init.pt")
            self._save_latest("best.pt")

            for epoch in range(self.config.epochs):
                if self._should_stop():
                    break
                self.model.train()
                epoch_started = time.perf_counter()
                perm = torch.randperm(len(train_batch.series))
                total_loss, n = 0.0, 0

                for i in range(0, len(train_batch.series), self.config.batch_size):
                    self._wait_if_paused()
                    if self._should_stop():
                        break
                    idx = perm[i : i + self.config.batch_size]
                    loss = self.model.forward_and_loss(train_batch.series[idx])
                    optimizer.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                    optimizer.step()
                    total_loss += loss.item()
                    n += 1

                if self._should_stop():
                    break

                train_loss = total_loss / max(n, 1)
                val_loss = self._record_eval_snapshot(
                    epoch=epoch + 1,
                    train_loss=train_loss,
                    eval_batch=eval_batch,
                    val_static_baselines=val_static_baselines,
                    epoch_seconds=time.perf_counter() - epoch_started,
                )
                self._save_latest()
                if val_loss <= self.best_val:
                    self._save_latest("best.pt")

            with self.lock:
                if self.status == "stopping" or self.stop_requested:
                    self.status = "stopped"
                else:
                    self.status = "completed"
                self.completed_at = time.perf_counter()
        except Exception:
            with self.lock:
                self.status = "failed"
                self.error = traceback.format_exc()
                self.completed_at = time.perf_counter()

    def _record_eval_snapshot(
        self,
        epoch: int,
        train_loss: float,
        eval_batch,
        val_static_baselines: dict[str, float],
        epoch_seconds: float,
    ) -> float:
        val_loss = eval_loss(self.model, eval_batch.series, self.config.batch_size)
        val_family_losses = eval_family_losses(self.model, eval_batch, self.config.batch_size)
        val_baselines = {**eval_model_errors(self.model, eval_batch.series, self.config.batch_size), **val_static_baselines}
        val_baselines["mase"] = _safe_scaled_error(val_baselines["model_mae"], val_baselines["naive_mae"])
        val_baselines["seasonal_mase"] = _safe_scaled_error(
            val_baselines["model_mae"],
            val_baselines["seasonal_naive_mae"],
        )
        self.predictions = collect_predictions(self.model)
        row = {
            "epoch": epoch,
            "train_loss": train_loss,
            "val_loss": val_loss,
            "val_by_family": val_family_losses,
            "val_baselines": val_baselines,
            "epoch_seconds": epoch_seconds,
            "elapsed_seconds": time.perf_counter() - self.started_at,
        }
        snapshot = {
            "epoch": row["epoch"],
            "label": "random initialization" if epoch == 0 else f"epoch {epoch}",
            "train_loss": row["train_loss"],
            "val_loss": row["val_loss"],
            "val_by_family": row["val_by_family"],
            "val_baselines": row["val_baselines"],
            "predictions": self.predictions,
        }
        with self.lock:
            self.current_epoch = epoch
            self.history.append(row)
            self.snapshots.append(snapshot)
            self.best_val = min(self.best_val, val_loss)
        self._write_history()
        self._write_snapshot(snapshot)
        return val_loss

    def _prepare_run_dir(self) -> None:
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.ckpt_dir.mkdir(parents=True, exist_ok=True)
        if self.config.record_snapshots:
            self.snapshots_dir.mkdir(parents=True, exist_ok=True)
        with open(self.out_dir / "config.json", "w") as f:
            json.dump(asdict(self.config), f, indent=2)
        RUN_ROOT.mkdir(parents=True, exist_ok=True)
        with open(RUN_ROOT / "latest_run.txt", "w") as f:
            f.write(str(self.out_dir) + "\n")

    def _wait_if_paused(self) -> None:
        with self.pause_cond:
            while self.pause_requested and not self.stop_requested:
                self.status = "paused"
                self.pause_cond.wait(timeout=0.5)
            if not self.stop_requested and self.status == "paused":
                self.status = "running"

    def _should_stop(self) -> bool:
        with self.lock:
            return self.stop_requested

    def _write_history(self) -> None:
        path = self.out_dir / "history.csv"
        with self.lock, open(path, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=[
                    "epoch",
                    "train_loss",
                    "val_loss",
                    "val_model_mse",
                    "val_model_mae",
                    "val_naive_mse",
                    "val_naive_mae",
                    "val_seasonal_naive_mse",
                    "val_seasonal_naive_mae",
                    "val_mase",
                    "val_seasonal_mase",
                    *[f"val_{family}_loss" for family in FAMILY_NAMES],
                    "epoch_seconds",
                    "elapsed_seconds",
                ],
            )
            writer.writeheader()
            for row in self.history:
                csv_row = {key: value for key, value in row.items() if key != "val_by_family"}
                val_baselines = csv_row.pop("val_baselines", {}) or {}
                csv_row["val_model_mse"] = val_baselines.get("model_mse")
                csv_row["val_model_mae"] = val_baselines.get("model_mae")
                csv_row["val_naive_mse"] = val_baselines.get("naive_mse")
                csv_row["val_naive_mae"] = val_baselines.get("naive_mae")
                csv_row["val_seasonal_naive_mse"] = val_baselines.get("seasonal_naive_mse")
                csv_row["val_seasonal_naive_mae"] = val_baselines.get("seasonal_naive_mae")
                csv_row["val_mase"] = val_baselines.get("mase")
                csv_row["val_seasonal_mase"] = val_baselines.get("seasonal_mase")
                for family in FAMILY_NAMES:
                    csv_row[f"val_{family}_loss"] = (row.get("val_by_family") or {}).get(family)
                writer.writerow(csv_row)

    def _write_snapshot(self, snapshot: dict) -> None:
        if not self.config.record_snapshots:
            return
        path = self.snapshots_dir / f"epoch_{snapshot['epoch']:03d}.json"
        with open(path, "w") as f:
            json.dump(snapshot, f)

    def _save_latest(self, name: str = "latest.pt") -> None:
        self.save_checkpoint(name)


class TrainerManager:
    def __init__(self):
        self.lock = threading.RLock()
        self.job: TrainingJob | None = None

    def start(self, config: TrainingConfig) -> dict:
        with self.lock:
            if self.job and self.job.status in {"created", "running", "paused", "stopping"}:
                raise RuntimeError("a training job is already active")
            self.job = TrainingJob(config)
            self.job.start()
            return self.job.snapshot()

    def pause(self) -> dict:
        job = self._require_job()
        job.pause()
        return job.snapshot()

    def resume(self) -> dict:
        job = self._require_job()
        job.resume()
        return job.snapshot()

    def stop(self) -> dict:
        job = self._require_job()
        job.stop()
        return job.snapshot()

    def save(self) -> dict:
        job = self._require_job()
        path = job.save_checkpoint()
        payload = job.snapshot()
        payload["saved_checkpoint"] = str(path)
        return payload

    def attention(self, case_name: str, layer: int, head: int) -> dict:
        job = self._require_job()
        return job.attention_heatmap(case_name, layer, head)

    def probes(self, factor: str, summary: str) -> dict:
        job = self._require_job()
        return job.probe_panel(factor, summary)

    def features(self, layer: str, factor: str, feature: int | None, summary: str) -> dict:
        job = self._require_job()
        return job.feature_browser(layer, factor, feature, summary)

    def intervention(self, case_name: str, target: str, scale: float) -> dict:
        job = self._require_job()
        return job.intervention(case_name, target, scale)

    def state(self) -> dict:
        with self.lock:
            if not self.job:
                return {"status": "idle", "history": [], "predictions": {}, "snapshots": [], "config": None}
            return self.job.snapshot()

    def _require_job(self) -> TrainingJob:
        with self.lock:
            if not self.job:
                raise RuntimeError("no training job exists")
            return self.job
