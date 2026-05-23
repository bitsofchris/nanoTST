"""
Labeled synthetic time-series data for interpretability experiments.

The point of this module is to keep the data generating factors available
after sampling. If the model learns something useful, these labels let us ask
where trend, frequency, amplitude, noise, and jumps appear in the activations.
"""

from dataclasses import dataclass
import math

import torch

FAMILY_NAMES = ["flat", "trend", "sine", "noisy_sine", "jump"]
FAMILY_TO_ID = {name: idx for idx, name in enumerate(FAMILY_NAMES)}


@dataclass
class ConceptBatch:
    series: torch.Tensor
    labels: dict[str, torch.Tensor]


def generate_labeled_data(
    n_series=1000,
    length=512,
    seed=77,
    jump_prob=1.0,
    family_weights=None,
    freq_range=(2.0, 20.0),
    amplitude_range=(0.5, 2.5),
    trend_range=(-0.5, 0.5),
    offset_range=(-5.0, 5.0),
    noise_range=(0.02, 0.20),
    jump_size_range=(-2.5, 2.5),
):
    """
    Generate labeled synthetic time series and return the true latent factors.

    Labels:
      - family_id: integer id for flat/trend/sine/noisy_sine/jump
      - freq: sine frequency
      - amplitude: sine amplitude
      - trend: linear slope coefficient
      - offset: vertical offset
      - noise_std: observation noise level
      - has_jump: whether a step jump was inserted
      - jump_pos: timestep where the jump starts (-1 if no jump)
      - jump_size: signed jump magnitude
    """
    generator = torch.Generator().manual_seed(seed)
    t = torch.linspace(0, 1, length).unsqueeze(0).expand(n_series, -1)

    weights = _normalize_family_weights(family_weights)
    family_id = torch.multinomial(weights, n_series, replacement=True, generator=generator)
    family_names = [FAMILY_NAMES[idx] for idx in family_id.tolist()]

    freq = _uniform(generator, n_series, *freq_range)
    amplitude = _uniform(generator, n_series, *amplitude_range)
    trend = _uniform(generator, n_series, *trend_range)
    offset = _uniform(generator, n_series, *offset_range)
    noise_std = _uniform(generator, n_series, *noise_range)

    series = offset.expand(-1, length).clone()

    trend_mask = _family_mask(family_id, "trend")
    sine_mask = _family_mask(family_id, "sine")
    noisy_mask = _family_mask(family_id, "noisy_sine")
    jump_mask_family = _family_mask(family_id, "jump")

    series = torch.where(trend_mask, offset + trend * t, series)
    sine = offset + amplitude * torch.sin(2 * math.pi * freq * t)
    series = torch.where(sine_mask | noisy_mask | jump_mask_family, sine, series)

    effective_noise = torch.where(noisy_mask, noise_std, torch.zeros_like(noise_std))
    noise = torch.randn(n_series, length, generator=generator) * effective_noise
    series = series + noise

    has_jump = (family_id.unsqueeze(-1) == FAMILY_TO_ID["jump"]) & (
        torch.rand(n_series, 1, generator=generator) < float(jump_prob)
    )
    jump_pos = torch.randint(length // 4, 3 * length // 4, (n_series, 1), generator=generator)
    jump_size = _uniform(generator, n_series, *jump_size_range)
    time_after_jump = torch.arange(length).unsqueeze(0) >= jump_pos
    jumps = has_jump.float() * jump_size * time_after_jump.float()
    series = series + jumps

    labels = {
        "family_id": family_id,
        "freq": freq.squeeze(-1),
        "amplitude": amplitude.squeeze(-1),
        "trend": trend.squeeze(-1),
        "offset": offset.squeeze(-1),
        "noise_std": effective_noise.squeeze(-1),
        "has_jump": has_jump.float().squeeze(-1),
        "jump_pos": torch.where(has_jump.squeeze(-1), jump_pos.squeeze(-1), torch.full((n_series,), -1)),
        "jump_size": torch.where(has_jump.squeeze(-1), jump_size.squeeze(-1), torch.zeros(n_series)),
    }
    return ConceptBatch(series=series, labels=labels | {"family_names": family_names})


def make_concept_cases(length=512):
    """Canonical probes for attention, activation, and ablation plots."""
    t = torch.linspace(0, 1, length)
    return {
        "flat": torch.ones(1, length) * 3.0,
        "trend": torch.linspace(0, 5, length).unsqueeze(0),
        "sine": torch.sin(2 * math.pi * 5 * t).unsqueeze(0),
        "noisy_sine": (
            torch.sin(2 * math.pi * 8 * t)
            + torch.randn(length, generator=torch.Generator().manual_seed(123)) * 0.25
        ).unsqueeze(0),
        "jump": (torch.sin(2 * math.pi * 5 * t) + (t > 0.55).float() * 2.0).unsqueeze(0),
    }


def make_family_preview(config, length=None, max_points=180):
    """Generate one display sample per family using the same knobs as training."""
    if length is None:
        length = int(config.get("series_length", 512))
    previews = {}
    for offset, family in enumerate(FAMILY_NAMES):
        weights = {name: (1.0 if name == family else 0.0) for name in FAMILY_NAMES}
        batch = generate_labeled_data(
            n_series=1,
            length=length,
            seed=int(config.get("seed", 77)) + offset,
            jump_prob=float(config.get("jump_prob", 1.0)),
            family_weights=weights,
            freq_range=(float(config.get("freq_min", 2.0)), float(config.get("freq_max", 20.0))),
            amplitude_range=(float(config.get("amplitude_min", 0.5)), float(config.get("amplitude_max", 2.5))),
            trend_range=(float(config.get("trend_min", -0.5)), float(config.get("trend_max", 0.5))),
            offset_range=(float(config.get("offset_min", -5.0)), float(config.get("offset_max", 5.0))),
            noise_range=(float(config.get("noise_min", 0.02)), float(config.get("noise_max", 0.20))),
            jump_size_range=(float(config.get("jump_size_min", -2.5)), float(config.get("jump_size_max", 2.5))),
        )
        series = batch.series[0]
        stride = max(1, length // max_points)
        previews[family] = [
            {"t": int(idx), "value": float(series[idx].item())}
            for idx in range(0, length, stride)
        ][:max_points]
    return previews


def _uniform(generator, n_series, low, high):
    low = float(low)
    high = float(high)
    if high < low:
        raise ValueError(f"range max {high} must be >= min {low}")
    return torch.rand(n_series, 1, generator=generator) * (high - low) + low


def _normalize_family_weights(family_weights):
    if family_weights is None:
        raw = torch.ones(len(FAMILY_NAMES), dtype=torch.float)
    elif isinstance(family_weights, dict):
        raw = torch.tensor([float(family_weights.get(name, 0.0)) for name in FAMILY_NAMES])
    else:
        raw = torch.tensor([float(value) for value in family_weights])
        if raw.numel() != len(FAMILY_NAMES):
            raise ValueError(f"family_weights must have {len(FAMILY_NAMES)} values")
    if (raw < 0).any():
        raise ValueError("family weights must be non-negative")
    if raw.sum().item() <= 0:
        raise ValueError("at least one family weight must be positive")
    return raw / raw.sum()


def _family_mask(family_id, family):
    return family_id.unsqueeze(-1) == FAMILY_TO_ID[family]
