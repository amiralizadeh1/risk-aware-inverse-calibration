"""Bootstrap uncertainty and prediction intervals."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.calibration import calibrate_scipy
from src.model import ModelParams, forward


@dataclass
class UncertaintyResult:
    param_samples: np.ndarray
    param_mean: ModelParams
    param_std: np.ndarray
    x_grid: np.ndarray
    pred_mean: np.ndarray
    pred_lower: np.ndarray
    pred_upper: np.ndarray
    alpha: float


def bootstrap_calibration(
    x: np.ndarray,
    y: np.ndarray,
    n_bootstrap: int = 200,
    alpha: float = 0.05,
    seed: int = 0,
) -> UncertaintyResult:
    """Resample pairs, refit model, and build prediction intervals."""
    rng = np.random.default_rng(seed)
    n = len(x)
    x_grid = np.linspace(x.min(), x.max(), 100)

    base = calibrate_scipy(x, y)
    samples = np.zeros((n_bootstrap, 3), dtype=float)

    for i in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        fit = calibrate_scipy(x[idx], y[idx], initial_guess=base.params)
        samples[i] = fit.params.as_array()

    pred_curves = np.array([forward(x_grid, s) for s in samples])
    lower_q = 100 * (alpha / 2)
    upper_q = 100 * (1 - alpha / 2)

    return UncertaintyResult(
        param_samples=samples,
        param_mean=ModelParams(*samples.mean(axis=0)),
        param_std=samples.std(axis=0, ddof=1),
        x_grid=x_grid,
        pred_mean=pred_curves.mean(axis=0),
        pred_lower=np.percentile(pred_curves, lower_q, axis=0),
        pred_upper=np.percentile(pred_curves, upper_q, axis=0),
        alpha=alpha,
    )
