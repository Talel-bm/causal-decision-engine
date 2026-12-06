import numpy as np
import polars as pl

from cde.data.synthetic import make_synthetic


def arrays(df: pl.DataFrame) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    x = df.select(pl.col("^X_.*$")).to_numpy()
    return x, df["t"].to_numpy(), df["y"].to_numpy()


def constant_effect(n: int = 20_000, seed: int = 0) -> pl.DataFrame:
    return make_synthetic(n, seed, ate=0.05, heterogeneous=False)


def step_effect(n: int = 20_000, seed: int = 0) -> pl.DataFrame:
    return make_synthetic(n, seed, ate=0.05, heterogeneous=True)  # tau = 0.1 * 1[X_0 > 0]
