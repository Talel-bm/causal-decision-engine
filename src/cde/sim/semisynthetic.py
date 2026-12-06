"""Semi-synthetic outcomes: real covariates and real randomized t, simulated y with known truth.

RED ZONE R2. Design: docs/plans/T-008-semisynthetic.md (D-007).
mu0(x) = logistic model fit on real control rows; tau(x) = target_ate * s(x) / mean(s) with
s(x) = 1[x_k > median(x_k)]; y ~ Bernoulli(mu0 + t * tau). The output keeps `mu0` and `tau`.
"""

import numpy as np
import polars as pl
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from cde.data.schema import feature_columns


class SemisyntheticError(ValueError):
    """The requested semi-synthetic design is not a valid probability model for this data."""


def _logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-12, 1 - 1e-12)
    logit: np.ndarray = np.log(p / (1 - p))
    return logit


def _sigmoid(z: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-z))


def _shift_to_mean(mu: np.ndarray, target: float) -> np.ndarray:
    """Shift the logit intercept by bisection so that mean(mu) == target."""
    base = _logit(mu)
    low, high = -30.0, 30.0
    for _ in range(100):
        mid = (low + high) / 2
        if _sigmoid(base + mid).mean() < target:
            low = mid
        else:
            high = mid
    return _sigmoid(base + (low + high) / 2)


def fit_mu0(df: pl.DataFrame) -> np.ndarray:
    """P(y=1 | x, t=0) from a logistic regression on the control rows, predicted for every row."""
    features = feature_columns(df)
    control = df.filter(pl.col("t") == 0)
    model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))
    model.fit(control.select(features).to_numpy(), control["y"].to_numpy())
    mu0: np.ndarray = model.predict_proba(df.select(features).to_numpy())[:, 1]
    return mu0


def step_tau(x: np.ndarray, target_ate: float, feature: str) -> np.ndarray:
    upper = x > np.median(x)
    if not upper.any():
        raise SemisyntheticError(f"tau_feature '{feature}' has no rows above its median")
    tau: np.ndarray = target_ate * upper / upper.mean()
    return tau


def make_semisynthetic(
    df: pl.DataFrame,
    target_ate: float,
    tau_feature: str,
    seed: int,
    *,
    base_rate: float | None = None,
) -> pl.DataFrame:
    """Replace `y` with draws from a known model; add the truth columns `mu0` and `tau`."""
    if tau_feature not in df.columns:
        raise SemisyntheticError(f"unknown tau_feature '{tau_feature}'")
    mu0 = fit_mu0(df)
    if base_rate is not None:
        mu0 = _shift_to_mean(mu0, base_rate)
    tau = step_tau(df[tau_feature].to_numpy(), target_ate, tau_feature)
    mu1 = mu0 + tau
    bad = int(((mu1 < 0) | (mu1 > 1)).sum())
    if bad:
        raise SemisyntheticError(
            f"mu0 + tau is outside [0, 1] for {bad} rows: "
            "lower |target_ate| or pick another tau_feature"
        )
    t = df["t"].to_numpy()
    y = np.random.default_rng(seed).random(df.height) < mu0 + t * tau
    return df.with_columns(
        pl.Series("y", y.astype(np.int8)),
        pl.Series("mu0", mu0),
        pl.Series("tau", tau),
    )
