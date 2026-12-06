"""95% CI coverage over 200 seeds (SPEC AC-8). Slow: run with `uv run pytest -m slow`."""

import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from cde.ope.dr import crossfit_outcomes, dr
from cde.ope.ips import ips, snips

N, SEEDS, BOOT = 10_000, 200, 200


def sigmoid(z: np.ndarray) -> np.ndarray:
    out: np.ndarray = 1 / (1 + np.exp(-z))
    return out


def mean_outcome(x: np.ndarray, a: np.ndarray) -> np.ndarray:
    return sigmoid(-1 + x[:, 0] + 0.5 * a)


def policy(x: np.ndarray) -> np.ndarray:
    out: np.ndarray = (x[:, 1] > 0).astype(int)
    return out


def true_value() -> float:
    x = np.random.default_rng(12345).normal(size=(4_000_000, 2))
    return float(mean_outcome(x, policy(x)).mean())


@pytest.mark.slow
def test_ci_coverage_for_each_estimator() -> None:
    truth = true_value()
    covered = {"ips": 0, "snips": 0, "dr": 0}
    for seed in range(SEEDS):
        rng = np.random.default_rng(seed)
        x = rng.normal(size=(N, 2))
        e = np.clip(sigmoid(0.8 * x[:, 0]), 0.05, 0.95)
        t = (rng.random(N) < e).astype(int)
        y = (rng.random(N) < mean_outcome(x, t)).astype(int)
        pi = policy(x)
        mu0, mu1 = crossfit_outcomes(x, t, y, 2, seed, lambda s: LogisticRegression())
        estimates = {
            "ips": ips(t, y, e, pi, clip=0.0, n_boot=BOOT, seed=seed),
            "snips": snips(t, y, e, pi, clip=0.0, n_boot=BOOT, seed=seed),
            "dr": dr(t, y, e, pi, mu0, mu1, clip=0.0, n_boot=BOOT, seed=seed),
        }
        for name, est in estimates.items():
            covered[name] += est.low <= truth <= est.high
    rates = {name: c / SEEDS for name, c in covered.items()}
    print(f"coverage over {SEEDS} seeds: {rates}")
    assert all(0.90 <= r <= 0.98 for r in rates.values()), rates
