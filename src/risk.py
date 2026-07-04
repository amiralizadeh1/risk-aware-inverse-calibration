"""Simple risk scoring from calibration uncertainty."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from src.calibration import CalibrationResult
from src.uncertainty import UncertaintyResult


@dataclass
class RiskAssessment:
    score: float
    level: str
    components: dict


def compute_risk_score(
    calibration: CalibrationResult,
    uncertainty: UncertaintyResult,
    target_x: float,
    safe_y_min: float,
    weights: dict | None = None,
) -> RiskAssessment:
    """
    Combine residual misfit, parameter spread, and interval width
    into a single interpretable risk score in [0, 100].
    """
    weights = weights or {
        "residual": 0.35,
        "param_uncertainty": 0.30,
        "interval_width": 0.35,
    }

    rmse = float(np.sqrt(np.mean(calibration.residuals**2)))
    rel_param_unc = float(
        np.mean(uncertainty.param_std / (np.abs(uncertainty.param_mean.as_array()) + 1e-6))
    )

    idx = int(np.argmin(np.abs(uncertainty.x_grid - target_x)))
    interval_width = float(
        uncertainty.pred_upper[idx] - uncertainty.pred_lower[idx]
    )
    pred_at_target = float(uncertainty.pred_mean[idx])
    safety_margin = pred_at_target - safe_y_min

    residual_score = min(100.0, 100.0 * rmse / 0.5)
    param_score = min(100.0, 100.0 * rel_param_unc / 0.25)
    interval_score = min(100.0, 100.0 * interval_width / 1.0)
    safety_penalty = 0.0 if safety_margin >= 0 else min(100.0, 100.0 * abs(safety_margin) / 0.5)

    total = (
        weights["residual"] * residual_score
        + weights["param_uncertainty"] * param_score
        + weights["interval_width"] * interval_score
        + safety_penalty
    )
    total = float(np.clip(total, 0.0, 100.0))

    if total < 25:
        level = "low"
    elif total < 55:
        level = "moderate"
    else:
        level = "high"

    return RiskAssessment(
        score=total,
        level=level,
        components={
            "rmse": rmse,
            "relative_param_uncertainty": rel_param_unc,
            "prediction_interval_width": interval_width,
            "prediction_at_target": pred_at_target,
            "safety_margin": safety_margin,
            "residual_score": residual_score,
            "param_score": param_score,
            "interval_score": interval_score,
            "safety_penalty": safety_penalty,
        },
    )
