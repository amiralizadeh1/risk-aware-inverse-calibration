"""Publication-style figures for calibration and risk."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt

from src.calibration import CalibrationResult
from src.model import forward
from src.uncertainty import UncertaintyResult


def plot_results(
    x,
    y,
    calibration: CalibrationResult,
    uncertainty: UncertaintyResult,
    output_path: str | Path = "outputs/calibration_summary.png",
) -> Path:
    """Create a two-panel summary figure."""
    output_path = Path(output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    y_fit = forward(x, calibration.params.as_array())

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))

    ax = axes[0]
    ax.scatter(x, y, s=35, alpha=0.8, label="Observations")
    ax.plot(x, y_fit, linewidth=2, label="Calibrated fit")
    ax.fill_between(
        uncertainty.x_grid,
        uncertainty.pred_lower,
        uncertainty.pred_upper,
        alpha=0.25,
        label=f"{int((1 - uncertainty.alpha) * 100)}% PI",
    )
    ax.plot(uncertainty.x_grid, uncertainty.pred_mean, linestyle="--", alpha=0.8)
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.set_title("Inverse calibration with uncertainty")
    ax.legend()
    ax.grid(alpha=0.3)

    ax = axes[1]
    labels = ["a", "b", "c"]
    for i, label in enumerate(labels):
        ax.hist(uncertainty.param_samples[:, i], bins=20, alpha=0.55, label=label)
    ax.set_xlabel("Parameter value")
    ax.set_ylabel("Count")
    ax.set_title("Bootstrap parameter uncertainty")
    ax.legend()
    ax.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(output_path, dpi=150)
    plt.close(fig)
    return output_path
