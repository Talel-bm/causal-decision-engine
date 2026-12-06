"""Doubly robust off-policy estimator (SPEC AC-8).

V_DR = mean( mu(x, pi(x)) + w * (y - mu(x, t)) ), w = 1[t = pi] / P(t | x).
Unbiased if either the outcome model mu or the propensity e is correct. The outcome model
should be cross-fitted (`crossfit_outcomes`) so mu never predicts a row it was trained on (R3).
The bootstrap treats mu as fixed.
"""

from collections.abc import Callable
from typing import Any

import numpy as np

from cde.cate.base import make_classifier, proba
from cde.cate.crossfit import fold_ids
from cde.ope.ips import DEFAULT_CLIP, OpeEstimate, bootstrap_ci, effective_sample_size, ips_weights


def crossfit_outcomes(
    x: np.ndarray,
    t: np.ndarray,
    y: np.ndarray,
    folds: int,
    seed: int,
    model_factory: Callable[[int], Any] = make_classifier,
) -> tuple[np.ndarray, np.ndarray]:
    """Out-of-fold predictions of mu0(x) = P(y=1 | x, t=0) and mu1(x) for every row."""
    ids = fold_ids(t, folds, seed)
    mu0, mu1 = np.empty(len(x)), np.empty(len(x))
    for fold in range(folds):
        own, train = ids == fold, ids != fold
        for arm, out in ((0, mu0), (1, mu1)):
            rows = train & (t == arm)
            if not rows.any():
                raise ValueError(f"no rows with t={arm} in training data of fold {fold}")
            out[own] = proba(model_factory(seed).fit(x[rows], y[rows]), x[own])
    return mu0, mu1


def dr(
    t: np.ndarray,
    y: np.ndarray,
    e: np.ndarray,
    policy: np.ndarray,
    mu0: np.ndarray,
    mu1: np.ndarray,
    *,
    clip: float = DEFAULT_CLIP,
    n_boot: int = 200,
    seed: int = 0,
) -> OpeEstimate:
    if not len(mu0) == len(mu1) == len(t):
        raise ValueError("t, mu0 and mu1 must have the same length")
    w = ips_weights(t, e, policy, clip)
    mu_policy = np.where(policy == 1, mu1, mu0)
    mu_logged = np.where(t == 1, mu1, mu0)
    terms = mu_policy + w * (y - mu_logged)
    low, high = bootstrap_ci(lambda idx: float(terms[idx].mean()), len(terms), n_boot, seed)
    return OpeEstimate(float(terms.mean()), low, high, effective_sample_size(w))
