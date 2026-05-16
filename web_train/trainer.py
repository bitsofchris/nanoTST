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
from nanotst.model import NanoTST


REPO_ROOT = Path(__file__).resolve().parents[1]
RUN_ROOT = REPO_ROOT / "runs" / "web"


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
        if self.patch_size < 1 or 512 % self.patch_size != 0:
            raise ValueError("patch_size must divide the fixed length 512 context")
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


def collect_predictions(model: NanoTST, max_points: int = 160) -> dict:
    was_training = model.training
    model.eval()
    cases = {}
    stride = max(1, (512 - model.ps) // max_points)
    with torch.no_grad():
        for name, series in make_concept_cases().items():
            mu, sigma = model(series)
            x_norm = (series - model.norm.mean) / model.norm.std
            patches = x_norm.view(1, -1, model.ps)
            target = patches[0, 1:].reshape(-1)
            pred = mu[0, :-1].reshape(-1)
            sig = sigma[0, :-1].reshape(-1)
            points = []
            for idx in range(0, len(target), stride):
                points.append(
                    {
                        "t": int(idx + model.ps),
                        "actual": float(target[idx].item()),
                        "pred": float(pred[idx].item()),
                        "sigma": float(sig[idx].item()),
                    }
                )
            cases[name] = points[:max_points]
    if was_training:
        model.train()
    return cases


def describe_network(config: TrainingConfig) -> dict:
    model = NanoTST(
        patch_size=config.patch_size,
        d_model=config.d_model,
        n_heads=config.n_heads,
        n_layers=config.n_layers,
    )
    n_patches = 512 // config.patch_size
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


def _count_params(module: torch.nn.Module) -> int:
    return sum(parameter.numel() for parameter in module.parameters())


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
            "shape": "(B, 512)",
            "detail": "continuous values",
        },
        {
            "label": "Normalize",
            "shape": "(B, 512)",
            "detail": "per-series mean/std",
        },
        {
            "label": "Patch",
            "shape": f"(B, {n_patches}, {config.patch_size})",
            "detail": f"512 / {config.patch_size}",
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

    def _run(self) -> None:
        try:
            self._prepare_run_dir()
            data_kwargs = self.config.data_kwargs()
            train_batch = generate_labeled_data(n_series=self.config.train_series, seed=self.config.seed, **data_kwargs)
            eval_batch = generate_labeled_data(n_series=self.config.eval_series, seed=self.config.eval_seed, **data_kwargs)
            self.model = NanoTST(
                patch_size=self.config.patch_size,
                d_model=self.config.d_model,
                n_heads=self.config.n_heads,
                n_layers=self.config.n_layers,
            )
            optimizer = torch.optim.AdamW(self.model.parameters(), lr=self.config.lr)
            self.started_at = time.perf_counter()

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
                val_loss = eval_loss(self.model, eval_batch.series, self.config.batch_size)
                val_family_losses = eval_family_losses(self.model, eval_batch, self.config.batch_size)
                self.predictions = collect_predictions(self.model)
                row = {
                    "epoch": epoch + 1,
                    "train_loss": train_loss,
                    "val_loss": val_loss,
                    "val_by_family": val_family_losses,
                    "epoch_seconds": time.perf_counter() - epoch_started,
                    "elapsed_seconds": time.perf_counter() - self.started_at,
                }
                snapshot = {
                    "epoch": row["epoch"],
                    "train_loss": row["train_loss"],
                    "val_loss": row["val_loss"],
                    "val_by_family": row["val_by_family"],
                    "predictions": self.predictions,
                }
                with self.lock:
                    self.current_epoch = epoch + 1
                    self.history.append(row)
                    self.snapshots.append(snapshot)
                    self.best_val = min(self.best_val, val_loss)
                self._write_history()
                self._write_snapshot(snapshot)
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
                    *[f"val_{family}_loss" for family in FAMILY_NAMES],
                    "epoch_seconds",
                    "elapsed_seconds",
                ],
            )
            writer.writeheader()
            for row in self.history:
                csv_row = {key: value for key, value in row.items() if key != "val_by_family"}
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
