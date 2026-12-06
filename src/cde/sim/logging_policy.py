"""Confounded logging from a randomized experiment by RCT rejection sampling (RED ZONE R1).

Design and proof: docs/plans/T-007-simulator.md (D-006). In short: with logging propensity
e(x) = clip(sigmoid(logit(p) + gamma * z(x)), eps, 1 - eps), keep a treated row with probability
e / (p M) and a control row with probability (1 - e) / ((1 - p) M). Then P(T=1 | x, kept) = e(x)
exactly and P(kept | x) = 1/M, so the logged covariates follow the pool's distribution and each
kept row keeps its real outcome.
"""

from dataclasses import dataclass
from typing import Literal

import numpy as np
import polars as pl

from cde.data.schema import feature_columns

AUTO_FEATURES = 3


class SimulatorError(ValueError):
    """The simulator cannot produce valid logged data for this input."""


@dataclass(frozen=True)
class LoggedData:
    data: pl.DataFrame  # kept rows, with the logging propensity in column "e"
    gamma: float
    accept_rate: float  # 1 / M: expected share of the pool that is kept
    n_clipped: int  # kept rows whose propensity hit a clip bound
    engagement_weights: dict[str, float]


def _standardize(values: np.ndarray) -> np.ndarray:
    sd = values.std()
    return (values - values.mean()) / sd if sd > 0 else np.zeros_like(values)


def engagement_score(
    df: pl.DataFrame, weights: dict[str, float], log1p: tuple[str, ...] = ()
) -> np.ndarray:
    """z = standardize(sum_j w_j * standardize(g_j(x_j))), g_j = log1p for listed features."""
    total = np.zeros(df.height)
    for feature, weight in weights.items():
        x = df[feature].to_numpy().astype(float)
        if feature in log1p:
            x = np.log1p(x)
        total += weight * _standardize(x)
    return _standardize(total)


def auto_engagement(pool: pl.DataFrame, k: int = AUTO_FEATURES) -> dict[str, float]:
    """The k features most correlated (in absolute value) with y on the pool's control rows."""
    control = pool.filter(pl.col("t") == 0)
    y = control["y"].to_numpy().astype(float)
    corr: dict[str, float] = {}
    for feature in feature_columns(pool):
        x = control[feature].to_numpy()
        if x.std() > 0 and y.std() > 0:
            corr[feature] = float(np.corrcoef(x, y)[0, 1])
    chosen = sorted(corr, key=lambda f: abs(corr[f]), reverse=True)[:k]
    if not chosen:
        raise SimulatorError("engagement 'auto': no feature varies together with the outcome")
    return {f: float(np.sign(corr[f])) for f in chosen}


def simulate_logging(
    pool: pl.DataFrame,
    p_rct: float,
    gamma: float,
    engagement: dict[str, float] | Literal["auto"],
    seed: int,
    *,
    eps: float = 0.05,
    log1p: tuple[str, ...] = (),
    min_rows: int = 1000,
) -> LoggedData:
    """Rejection-sample a confounded logged dataset L(gamma) from the randomized pool."""
    if not 0.0 < p_rct < 1.0:
        raise SimulatorError(f"p_rct must be in (0, 1), got {p_rct}")
    if gamma < 0:
        raise SimulatorError(f"gamma must be >= 0, got {gamma}")
    weights = auto_engagement(pool) if engagement == "auto" else dict(engagement)
    for feature in weights:
        if feature not in pool.columns:
            raise SimulatorError(f"unknown engagement feature '{feature}'")

    z = engagement_score(pool, weights, log1p)
    raw = 1.0 / (1.0 + np.exp(-(np.log(p_rct / (1 - p_rct)) + gamma * z)))
    e = np.clip(raw, eps, 1 - eps) if gamma > 0 else np.full(pool.height, p_rct)
    clipped = (raw < eps) | (raw > 1 - eps) if gamma > 0 else np.zeros(pool.height, dtype=bool)

    ratio_treated = e / p_rct
    ratio_control = (1 - e) / (1 - p_rct)
    m = float(np.max(np.maximum(ratio_treated, ratio_control)))
    t = pool["t"].to_numpy()
    accept = np.where(t == 1, ratio_treated, ratio_control) / m
    keep = np.random.default_rng(seed).random(pool.height) < accept

    if int(keep.sum()) < min_rows:
        raise SimulatorError(
            f"too few rows kept ({int(keep.sum())} < min_rows={min_rows}) at gamma={gamma}"
        )
    data = pool.with_columns(pl.Series("e", e)).filter(pl.Series(keep))
    return LoggedData(
        data=data,
        gamma=gamma,
        accept_rate=1.0 / m,
        n_clipped=int((clipped & keep).sum()),
        engagement_weights=weights,
    )
