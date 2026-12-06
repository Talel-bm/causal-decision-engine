"""Stratified (by `t`), seeded, disjoint splits into a pool P and a randomized hold-out H.

Both splits sort by `row_id` first, so the result depends only on the data and the seed,
not on the input row order (SPEC AC-3).
"""

import numpy as np
import polars as pl


def _stratified_pick(df: pl.DataFrame, counts: dict[int, int], seed: int) -> pl.Series:
    """Boolean mask selecting `counts[t]` random rows from each stratum `t`."""
    rng = np.random.default_rng(seed)
    t = df["t"].to_numpy()
    mask = np.zeros(df.height, dtype=bool)
    for arm in (0, 1):
        idx = np.flatnonzero(t == arm)
        mask[rng.choice(idx, size=counts.get(arm, 0), replace=False)] = True
    return pl.Series("picked", mask)


def _strata_sizes(df: pl.DataFrame) -> dict[int, int]:
    n_treated = int(df["t"].sum())
    return {0: df.height - n_treated, 1: n_treated}


def split_fraction(
    df: pl.DataFrame, holdout_frac: float, seed: int
) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return (pool, holdout) with `holdout_frac` of each arm in the hold-out."""
    if not 0.0 < holdout_frac < 1.0:
        raise ValueError(f"holdout_frac must be in (0, 1), got {holdout_frac}")
    df = df.sort("row_id")
    counts = {arm: round(holdout_frac * n) for arm, n in _strata_sizes(df).items()}
    mask = _stratified_pick(df, counts, seed)
    return df.filter(~mask), df.filter(mask)


def split_pool(df: pl.DataFrame, pool_size: int, seed: int) -> tuple[pl.DataFrame, pl.DataFrame]:
    """Return (pool, holdout): a stratified pool of exactly `pool_size` rows, holdout = rest."""
    if not 0 < pool_size < df.height:
        raise ValueError(f"pool_size must be in [1, {df.height - 1}], got {pool_size}")
    df = df.sort("row_id")
    sizes = _strata_sizes(df)
    exact = {arm: pool_size * n / df.height for arm, n in sizes.items()}
    counts = {arm: int(v) for arm, v in exact.items()}
    # Largest remainder: hand the leftover rows to the arms with the biggest fractions.
    for arm in sorted(exact, key=lambda a: exact[a] - counts[a], reverse=True):
        if sum(counts.values()) < pool_size:
            counts[arm] += 1
    mask = _stratified_pick(df, counts, seed)
    return df.filter(mask), df.filter(~mask)
