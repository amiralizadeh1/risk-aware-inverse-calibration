# Risk-Aware Inverse Calibration

A compact research demo for **inverse calibration** of a nonlinear model with
**uncertainty quantification** and a simple **risk score**. Built as a 2-day
portfolio project for job applications.

## Problem

Given noisy observations $(x_i, y_i)$, estimate the parameters of the nonlinear model:

$$
y = a \cdot e^{-b x} + c
$$

The objective is then to quantify parameter uncertainty and assess operational risk at a target operating point.

## Features

- Synthetic data generation with known ground truth
- Inverse calibration via **SciPy** (`least_squares`) or **Adam** (PyTorch)
- **Bootstrap** resampling for parameter and prediction uncertainty
- **Prediction intervals** on a dense grid
- **Risk score** combining residual error, parameter spread, interval width, and safety margin
- Reproducible CLI entry point and summary figure

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python main.py
python main.py --method adam --n-bootstrap 300 --target-x 4.0
```

## Project layout

```
src/
  model.py         # Forward model and synthetic data
  calibration.py   # SciPy / Adam inverse fitting
  uncertainty.py   # Bootstrap intervals
  risk.py          # Risk scoring
  plotting.py      # Summary figures
main.py            # CLI pipeline
```

## Methodology

1. **Calibration** — nonlinear least squares (or Adam with softplus constraints for \(a, b > 0\)).
2. **Uncertainty** — nonparametric bootstrap over \((x, y)\) pairs; refit per sample.
3. **Prediction intervals** — percentile bands from bootstrap forward curves.
4. **Risk** — weighted combination of fit quality, parameter uncertainty, interval width, and violation of a minimum safe response.

## Example output

```
Risk score: 31.2/100 (moderate)
Saved figure to: outputs/calibration_summary.png
```

## Extensions

- Prior / Bayesian inference (e.g. MCMC)
- Cross-validation for model selection
- Multi-objective risk (cost vs. safety)
- Unit tests with `pytest`
- CI workflow (GitHub Actions)

## License

MIT
