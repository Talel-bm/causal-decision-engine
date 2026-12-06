"""IPS and self-normalized IPS (SPEC AC-8).

Weights w_i = 1[t_i = pi_i] / P(t_i | x_i), with P(1 | x) = e(x) clipped to [clip, 1 - clip].
IPS = mean(w * y); SNIPS = sum(w * y) / sum(w). The 95% CI is a seeded percentile bootstrap;
ESS = (sum w)^2 / sum(w^2).
"""

import warnings
from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

DEFAULT_CLIP = 0.01


@dataclass(frozen=True)
class OpeEstimate:
    value: float
    low: float
    high: float
    ess: float


def check_propensity(e: np.ndarray) -> None:
    if np.any((e <= 0) | (e >= 1)):
        raise ValueError("propensity out of (0,1): every e(x) must satisfy 0 < e < 1")


def ips_weights(t: np.ndarray, e: np.ndarray, policy: np.ndarray, clip: float) -> np.ndarray:
    check_propensity(e)
    if not len(t) == len(e) == len(policy):
        raise ValueError("t, e and policy must have the same length")
    e = np.clip(e, clip, 1 - clip)
    prob = np.where(t == 1, e, 1 - e)
    w: np.ndarray = np.where(t == policy, 1.0 / prob, 0.0)
    return w


def effective_sample_size(w: np.ndarray) -> float:
    total = float(w.sum())
    return total**2 / float((w**2).sum()) if total > 0 else 0.0


def bootstrap_ci(
    stat: Callable[[np.ndarray], float], n: int, n_boot: int, seed: int
) -> tuple[float, float]:
    """95% percentile interval of stat(indices) over `n_boot` resamples of row indices."""
    rng = np.random.default_rng(seed)
    draws = np.array([stat(rng.integers(0, n, size=n)) for _ in range(n_boot)])
    draws = draws[~np.isnan(draws)]
    if draws.size == 0:
        return float("nan"), float("nan")
    low, high = np.percentile(draws, [2.5, 97.5])
    return float(low), float(high)


def ips(
    t: np.ndarray,
    y: np.ndarray,
    e: np.ndarray,
    policy: np.ndarray,
    *,
    clip: float = DEFAULT_CLIP,
    n_boot: int = 200,
    seed: int = 0,
) -> OpeEstimate:
    w = ips_weights(t, e, policy, clip)
    terms = w * y
    low, high = bootstrap_ci(lambda idx: float(terms[idx].mean()), len(terms), n_boot, seed)
    return OpeEstimate(float(terms.mean()), low, high, effective_sample_size(w))


def _snips_value(w: np.ndarray, y: np.ndarray) -> float:
    total = float(w.sum())
    return float((w * y).sum()) / total if total > 0 else float("nan")


def snips(
    t: np.ndarray,
    y: np.ndarray,
    e: np.ndarray,
    policy: np.ndarray,
    *,
    clip: float = DEFAULT_CLIP,
    n_boot: int = 200,
    seed: int = 0,
) -> OpeEstimate:
    w = ips_weights(t, e, policy, clip)
    value = _snips_value(w, y)
    if np.isnan(value):
        warnings.warn(
            "SNIPS: no support (no logged row matches the policy)", RuntimeWarning, stacklevel=2
        )
        return OpeEstimate(value, float("nan"), float("nan"), 0.0)
    low, high = bootstrap_ci(lambda idx: _snips_value(w[idx], y[idx]), len(w), n_boot, seed)
    return OpeEstimate(value, low, high, effective_sample_size(w))
