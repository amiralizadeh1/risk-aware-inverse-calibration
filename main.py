"""End-to-end demo: synthetic data -> calibration -> uncertainty -> risk."""

from __future__ import annotations

import argparse

from src.calibration import calibrate
from src.model import generate_synthetic_data
from src.plotting import plot_results
from src.risk import compute_risk_score
from src.uncertainty import bootstrap_calibration


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Risk-aware inverse calibration demo."
    )
    parser.add_argument("--method", choices=["scipy", "adam"], default="scipy")
    parser.add_argument("--n-bootstrap", type=int, default=200)
    parser.add_argument("--target-x", type=float, default=4.0)
    parser.add_argument("--safe-y-min", type=float, default=0.5)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()

    x, y, true_params = generate_synthetic_data(seed=args.seed)
    print("True parameters:", true_params)

    calibration = calibrate(x, y, method=args.method)
    print(f"\nCalibrated ({calibration.method}):")
    print(f"  a={calibration.params.a:.4f}")
    print(f"  b={calibration.params.b:.4f}")
    print(f"  c={calibration.params.c:.4f}")
    print(f"  cost={calibration.cost:.6f}")

    uncertainty = bootstrap_calibration(
        x, y, n_bootstrap=args.n_bootstrap, seed=args.seed
    )
    print("\nBootstrap parameter std:", uncertainty.param_std)

    risk = compute_risk_score(
        calibration,
        uncertainty,
        target_x=args.target_x,
        safe_y_min=args.safe_y_min,
    )
    print(f"\nRisk score: {risk.score:.1f}/100 ({risk.level})")
    for key, value in risk.components.items():
        print(f"  {key}: {value:.4f}")

    fig_path = plot_results(x, y, calibration, uncertainty)
    print(f"\nSaved figure to: {fig_path}")


if __name__ == "__main__":
    main()
