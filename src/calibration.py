"""Inverse calibration via SciPy and optional Adam (PyTorch)."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Dict

import numpy as np
from scipy.optimize import least_squares

try:
    import torch
    import torch.nn as nn
except ImportError:  # pragma: no cover
    torch = None
    nn = None

from src.model import ModelParams, forward


@dataclass
class CalibrationResult:
    params: ModelParams
    residuals: np.ndarray
    cost: float
    success: bool
    method: str
    history: Dict[str, list] | None = None


def _residuals(theta: np.ndarray, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    return forward(x, theta) - y


def calibrate_scipy(
    x: np.ndarray,
    y: np.ndarray,
    initial_guess: ModelParams | None = None,
) -> CalibrationResult:
    """Nonlinear least-squares calibration using SciPy."""
    guess = initial_guess or ModelParams(a=1.0, b=0.5, c=0.0)
    result = least_squares(
        _residuals,
        x0=guess.as_array(),
        args=(x, y),
        bounds=([0.0, 0.0, -np.inf], [np.inf, np.inf, np.inf]),
    )

    fitted = ModelParams(*result.x)
    residuals = result.fun
    return CalibrationResult(
        params=fitted,
        residuals=residuals,
        cost=float(result.cost),
        success=bool(result.success),
        method="scipy_least_squares",
    )


def calibrate_adam(
    x: np.ndarray,
    y: np.ndarray,
    initial_guess: ModelParams | None = None,
    lr: float = 0.05,
    n_epochs: int = 3000,
) -> CalibrationResult:
    """Gradient-based calibration with Adam."""
    if torch is None:
        raise ImportError("PyTorch is required for Adam calibration.")

    guess = initial_guess or ModelParams(a=1.0, b=0.5, c=0.0)
    x_t = torch.tensor(x, dtype=torch.float32)
    y_t = torch.tensor(y, dtype=torch.float32)

    raw = nn.Parameter(torch.tensor(guess.as_array(), dtype=torch.float32))
    optimizer = torch.optim.Adam([raw], lr=lr)
    loss_history: list[float] = []

    for _ in range(n_epochs):
        optimizer.zero_grad()
        a = torch.nn.functional.softplus(raw[0]) + 1e-6
        b = torch.nn.functional.softplus(raw[1]) + 1e-6
        c = raw[2]
        y_pred = a * torch.exp(-b * x_t) + c
        loss = torch.mean((y_pred - y_t) ** 2)
        loss.backward()
        optimizer.step()
        loss_history.append(float(loss.item()))

    with torch.no_grad():
        a = float(torch.nn.functional.softplus(raw[0]) + 1e-6)
        b = float(torch.nn.functional.softplus(raw[1]) + 1e-6)
        c = float(raw[2])
        fitted = ModelParams(a=a, b=b, c=c)
        y_hat = forward(x, fitted.as_array())
        residuals = y_hat - y

    return CalibrationResult(
        params=fitted,
        residuals=residuals,
        cost=float(np.mean(residuals**2)),
        success=True,
        method="adam",
        history={"loss": loss_history},
    )


def calibrate(
    x: np.ndarray,
    y: np.ndarray,
    method: str = "scipy",
    **kwargs,
) -> CalibrationResult:
    """Dispatch to the selected calibration backend."""
    backends: Dict[str, Callable] = {
        "scipy": calibrate_scipy,
        "adam": calibrate_adam,
    }
    if method not in backends:
        raise ValueError(f"Unknown method '{method}'. Choose from {list(backends)}.")
    return backends[method](x, y, **kwargs)
