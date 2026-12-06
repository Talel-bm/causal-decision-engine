import numpy as np
import polars as pl
import pytest

from cde.sim.logging_policy import SimulatorError, engagement_score, simulate_logging

P_RCT = 0.5


def rct(n: int, seed: int, p: float = P_RCT) -> pl.DataFrame:
    """Randomized data where X_0 raises the outcome: a confounder once logging depends on X_0.

    y ~ Bernoulli(0.1 + 0.2 * 1[X_0 > 0] + 0.05 * t), so the true ATE is exactly 0.05.
    """
    rng = np.random.default_rng(seed)
    x0 = rng.normal(size=n)
    x1 = rng.normal(size=n)
    t = (rng.random(n) < p).astype(np.int8)
    y = (rng.random(n) < 0.1 + 0.2 * (x0 > 0) + 0.05 * t).astype(np.int8)
    return pl.DataFrame({"X_0": x0, "X_1": x1, "t": t, "y": y, "row_id": np.arange(n)})


def naive_ate(df: pl.DataFrame) -> float:
    treated = df.filter(pl.col("t") == 1)["y"].to_numpy().mean()
    control = df.filter(pl.col("t") == 0)["y"].to_numpy().mean()
    return float(treated - control)


def test_gamma_zero_keeps_every_row_with_rct_propensity() -> None:
    pool = rct(5000, seed=0)
    logged = simulate_logging(pool, p_rct=P_RCT, gamma=0.0, engagement={"X_0": 1.0}, seed=0)
    assert logged.data.height == pool.height
    assert np.allclose(logged.data["e"].to_numpy(), P_RCT)
    assert logged.data["e"].mean() == pytest.approx(logged.data["t"].mean(), abs=0.01)
    assert naive_ate(logged.data) == naive_ate(pool)
    assert logged.n_clipped == 0


def test_naive_bias_grows_with_gamma() -> None:
    gammas = [0.0, 1.0, 2.0, 4.0]
    bias = {g: [] for g in gammas}  # type: dict[float, list[float]]
    for seed in range(20):
        pool = rct(4000, seed=seed)
        for g in gammas:
            logged = simulate_logging(pool, P_RCT, g, {"X_0": 1.0}, seed=seed)
            bias[g].append(abs(naive_ate(logged.data) - 0.05))
    means = [float(np.mean(bias[g])) for g in gammas]
    assert means == sorted(means), means
    assert means[-1] > 0.08  # strong confounding: naive estimate is far off


def test_reported_propensity_is_the_true_one_ips_recovers_treated_mean() -> None:
    pool = rct(60_000, seed=1)
    logged = simulate_logging(pool, P_RCT, 2.0, {"X_0": 1.0}, seed=1).data
    t, y, e = (logged[c].to_numpy() for c in ("t", "y", "e"))
    ips_treated_mean = float(np.mean(t * y / e))
    pool_treated = pool.filter(pl.col("t") == 1)["y"].to_numpy()
    se = pool_treated.std() / np.sqrt(len(pool_treated)) + np.std(t * y / e) / np.sqrt(len(t))
    assert abs(ips_treated_mean - pool_treated.mean()) < 3 * se


def test_propensity_is_calibrated_within_deciles() -> None:
    logged = simulate_logging(rct(60_000, seed=2), P_RCT, 1.0, {"X_0": 1.0}, seed=2).data
    binned = logged.with_columns(
        pl.col("e").bin_quantiles(10, labels=[str(i) for i in range(10)]).alias("bin")
    )
    stats = binned.group_by("bin").agg(
        pl.col("t").mean().alias("share"), pl.col("e").mean().alias("e")
    )
    gap = (stats["share"] - stats["e"]).abs().max()
    assert isinstance(gap, float)
    assert gap < 0.03


def test_covariate_distribution_is_preserved() -> None:
    pool = rct(60_000, seed=3)
    logged = simulate_logging(pool, P_RCT, 2.0, {"X_0": 1.0}, seed=3).data
    assert logged["X_0"].mean() == pytest.approx(pool["X_0"].mean(), abs=0.03)


def test_criteo_like_rct_probability_keeps_expected_fraction() -> None:
    pool = rct(50_000, seed=4, p=0.85)
    logged = simulate_logging(pool, 0.85, 4.0, {"X_0": 1.0}, seed=4, eps=0.05)
    assert logged.data.height / pool.height == pytest.approx(logged.accept_rate, abs=0.01)
    assert logged.accept_rate >= 0.15
    assert logged.data["e"].mean() == pytest.approx(logged.data["t"].mean(), abs=0.01)


def test_strong_gamma_clips_and_reports() -> None:
    logged = simulate_logging(rct(5000, seed=5), P_RCT, 50.0, {"X_0": 1.0}, seed=5, eps=0.05)
    e = logged.data["e"].to_numpy()
    assert e.min() >= 0.05
    assert e.max() <= 0.95
    assert logged.n_clipped > 0


def test_too_few_rows_aborts_naming_gamma() -> None:
    with pytest.raises(SimulatorError, match=r"too few rows.*gamma=4\.0"):
        simulate_logging(rct(1000, seed=6), P_RCT, 4.0, {"X_0": 1.0}, seed=6, min_rows=999)


def test_deterministic_by_seed() -> None:
    pool = rct(3000, seed=7)
    a = simulate_logging(pool, P_RCT, 2.0, {"X_0": 1.0}, seed=0).data["row_id"].to_list()
    b = simulate_logging(pool, P_RCT, 2.0, {"X_0": 1.0}, seed=0).data["row_id"].to_list()
    c = simulate_logging(pool, P_RCT, 2.0, {"X_0": 1.0}, seed=1).data["row_id"].to_list()
    assert a == b
    assert a != c


def test_engagement_score_standardized_and_log1p() -> None:
    df = pl.DataFrame({"X_a": [0.0, 9.0, 99.0, 999.0], "X_b": [1.0, 2.0, 3.0, 4.0]})
    z = engagement_score(df, {"X_a": 1.0}, log1p=("X_a",))
    assert z.mean() == pytest.approx(0.0, abs=1e-12)
    assert z.std() == pytest.approx(1.0)
    # log1p makes X_a evenly spaced (0, ~2.3, ~4.6, ~6.9), so z is evenly spaced too.
    assert np.allclose(np.diff(z), np.diff(z)[0], rtol=1e-3)
    negative = engagement_score(df, {"X_b": -1.0})
    assert negative[0] > negative[-1]


def test_auto_engagement_picks_the_outcome_related_feature() -> None:
    pool = rct(20_000, seed=8)
    logged = simulate_logging(pool, P_RCT, 2.0, "auto", seed=8)
    assert logged.engagement_weights["X_0"] == 1.0  # X_0 drives y positively
    assert naive_ate(logged.data) - 0.05 > 0.03  # so auto logging confounds


def test_unknown_engagement_feature_is_rejected() -> None:
    with pytest.raises(SimulatorError, match="unknown engagement feature 'X_9'"):
        simulate_logging(rct(500, seed=9), P_RCT, 1.0, {"X_9": 1.0}, seed=0)


@pytest.mark.parametrize("p", [0.0, 1.0])
def test_rct_probability_must_be_inside_zero_one(p: float) -> None:
    with pytest.raises(SimulatorError, match="p_rct"):
        simulate_logging(rct(500, seed=10), p, 1.0, {"X_0": 1.0}, seed=0)
