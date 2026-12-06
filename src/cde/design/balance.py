"""Randomization check: standardized mean differences between arms (SPEC AC-2)."""

import math
from dataclasses import dataclass

import numpy as np
import polars as pl

from cde.data.schema import feature_columns

SMD_THRESHOLD = 0.1


@dataclass(frozen=True)
class BalanceReport:
    table: pl.DataFrame  # feature, mean_treated, mean_control, smd
    max_abs_smd: float
    worst_feature: str
    treated_share: float
    status: str  # "balanced" or "IMBALANCED"


def smd(treated: np.ndarray, control: np.ndarray) -> float:
    """(mean_t - mean_c) / sqrt((var_t + var_c) / 2); 0 or inf when both variances are 0."""
    diff = float(treated.mean() - control.mean())
    var_t = float(treated.var(ddof=1)) if treated.size > 1 else 0.0
    var_c = float(control.var(ddof=1)) if control.size > 1 else 0.0
    pooled = (var_t + var_c) / 2
    if pooled == 0.0:
        return 0.0 if diff == 0.0 else math.copysign(math.inf, diff)
    return diff / math.sqrt(pooled)


def check_balance(df: pl.DataFrame, threshold: float = SMD_THRESHOLD) -> BalanceReport:
    treated = df.filter(pl.col("t") == 1)
    control = df.filter(pl.col("t") == 0)
    if treated.height == 0:
        raise ValueError("no treated rows: cannot check balance")
    if control.height == 0:
        raise ValueError("no control rows: cannot check balance")
    features = feature_columns(df)
    t_x = {c: treated[c].to_numpy() for c in features}
    c_x = {c: control[c].to_numpy() for c in features}
    smds = {c: smd(t_x[c], c_x[c]) for c in features}
    table = pl.DataFrame(
        {
            "feature": features,
            "mean_treated": [float(t_x[c].mean()) for c in features],
            "mean_control": [float(c_x[c].mean()) for c in features],
            "smd": [smds[c] for c in features],
        }
    )
    worst = max(features, key=lambda c: abs(smds[c]))
    max_abs = abs(smds[worst])
    return BalanceReport(
        table=table,
        max_abs_smd=max_abs,
        worst_feature=worst,
        treated_share=treated.height / df.height,
        status="balanced" if max_abs < threshold else "IMBALANCED",
    )
