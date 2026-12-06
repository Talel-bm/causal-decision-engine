"""Ground-truth policy value (SPEC AC-6).

Real mode: Horvitz-Thompson on the randomized hold-out with the known RCT probability p:
    V(pi) = mean( 1[t = pi] * y / P(t | p) ),  P(1 | p) = p, P(0 | p) = 1 - p.
It is a mean of independent terms, so its 95% CI uses the normal approximation; a bootstrap
over the 13M-row Criteo hold-out would cost minutes per policy (SPEC change, T-009).
Semi-synthetic mode: the exact value mean(mu0 + pi * tau).
"""

from dataclasses import dataclass

import numpy as np

Z95 = 1.959963984540054


@dataclass(frozen=True)
class Estimate:
    value: float
    low: float
    high: float


def ht_value(t: np.ndarray, y: np.ndarray, policy: np.ndarray, p_rct: float) -> Estimate:
    if not 0.0 < p_rct < 1.0:
        raise ValueError(f"p_rct must be in (0, 1), got {p_rct}")
    if not len(t) == len(y) == len(policy):
        raise ValueError("t, y and policy must have the same length")
    match = t == policy
    prob = np.where(t == 1, p_rct, 1 - p_rct)
    terms = np.where(match, y / prob, 0.0)
    value = float(terms.mean())
    half = Z95 * float(terms.std(ddof=1)) / np.sqrt(len(terms)) if len(terms) > 1 else 0.0
    return Estimate(value, value - half, value + half)


def exact_value(mu0: np.ndarray, tau: np.ndarray, policy: np.ndarray) -> float:
    return float(np.mean(mu0 + policy * tau))
