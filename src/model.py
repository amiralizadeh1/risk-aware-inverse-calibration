"""Synthetic nonlinear forward model and data generation."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import numpy as np


@dataclass(frozen=True)
class ModelParams:
    """Parameters for y = a * exp(-b * x) + c."""

    a: float
    b: float
    c: float

    def as_array(self) -> np.ndarray:
        return np.array([self.a, self.b, self.c], dtype=float)


def forward(x: np.ndarray, params: ModelParams | np.ndarray) -> np.ndarray:
    """Evaluate the exponential decay model."""
    if isinstance(params, ModelParams):
        a, b, c = params.a, params.b, params.c
    else:
        a, b, c = params
    return a * np.exp(-b * x) + c


def generate_synthetic_data(
    n_points: int = 40,
    x_range: Tuple[float, float] = (0.0, 5.0),
    true_params: ModelParams | None = None,
    noise_std: float = 0.15,
    seed: int = 42,
) -> Tuple[np.ndarray, np.ndarray, ModelParams]:
    """Generate noisy observations from the forward model."""
    rng = np.random.default_rng(seed)
    true_params = true_params or ModelParams(a=2.5, b=0.8, c=0.3)

    x = np.linspace(x_range[0], x_range[1], n_points)
    y_clean = forward(x, true_params)
    y = y_clean + rng.normal(0.0, noise_std, size=n_points)

    return x, y, true_params
