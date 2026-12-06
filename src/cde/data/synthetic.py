"""Small randomized datasets with a known effect, for tests and the CI smoke run.

y ~ Bernoulli(mu0(x) + t * tau(x)), mu0(x) = sigmoid(-1.5 + 0.5 * X_0 - 0.3 * X_1),
tau(x) = `ate` (constant) or `2 * ate * 1[X_0 > 0]` (heterogeneous). t ~ Bernoulli(p).
"""

import numpy as np
import polars as pl

N_FEATURES = 5


def make_synthetic(
    n: int, seed: int, *, ate: float = 0.05, heterogeneous: bool = True, p: float = 0.5
) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x = rng.normal(size=(n, N_FEATURES))
    mu0 = 1.0 / (1.0 + np.exp(-(-1.5 + 0.5 * x[:, 0] - 0.3 * x[:, 1])))
    tau = 2 * ate * (x[:, 0] > 0) if heterogeneous else np.full(n, ate)
    t = (rng.random(n) < p).astype(np.int8)
    y = (rng.random(n) < mu0 + t * tau).astype(np.int8)
    return pl.DataFrame(
        {
            **{f"X_{j}": x[:, j] for j in range(N_FEATURES)},
            "t": t,
            "y": y,
            "row_id": np.arange(n, dtype=np.int64),
            "mu0": mu0,
            "tau": tau,
        }
    )
