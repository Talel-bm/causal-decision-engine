import numpy as np
import polars as pl
import pytest

from cde.sim.semisynthetic import SemisyntheticError, make_semisynthetic


def real_like(n: int = 20_000, seed: int = 0) -> pl.DataFrame:
    rng = np.random.default_rng(seed)
    x0 = rng.normal(size=n)
    x1 = rng.exponential(size=n)
    t = rng.integers(0, 2, size=n).astype(np.int8)
    y = (rng.random(n) < 1 / (1 + np.exp(-(-2.5 + 0.8 * x0)))).astype(np.int8)
    return pl.DataFrame({"X_0": x0, "X_1": x1, "t": t, "y": y, "row_id": np.arange(n)})


def test_same_seed_same_outcomes_and_truth() -> None:
    df = real_like()
    a = make_semisynthetic(df, target_ate=0.05, tau_feature="X_1", seed=3)
    b = make_semisynthetic(df, target_ate=0.05, tau_feature="X_1", seed=3)
    c = make_semisynthetic(df, target_ate=0.05, tau_feature="X_1", seed=4)
    assert a["y"].to_list() == b["y"].to_list()
    assert a["tau"].to_list() == b["tau"].to_list()
    assert a["y"].to_list() != c["y"].to_list()


def test_mean_tau_equals_target_and_is_a_step_in_the_feature() -> None:
    df = make_semisynthetic(real_like(), target_ate=0.05, tau_feature="X_1", seed=0)
    tau = df["tau"].to_numpy()
    assert tau.mean() == pytest.approx(0.05, abs=1e-12)
    above = df["X_1"].to_numpy() > np.median(df["X_1"].to_numpy())
    assert np.all(tau[~above] == 0.0)
    assert np.allclose(tau[above], tau[above][0])


def test_fitted_base_rate_matches_control_rate() -> None:
    df = real_like()
    control_rate = df.filter(pl.col("t") == 0)["y"].mean()
    out = make_semisynthetic(df, target_ate=0.02, tau_feature="X_0", seed=0)
    assert out["mu0"].mean() == pytest.approx(control_rate, abs=0.002)


def test_configured_base_rate_is_hit() -> None:
    out = make_semisynthetic(real_like(), 0.02, "X_0", seed=0, base_rate=0.2)
    assert out["mu0"].mean() == pytest.approx(0.2, abs=0.002)


def test_outcomes_follow_mu0_plus_t_tau() -> None:
    out = make_semisynthetic(real_like(200_000), target_ate=0.05, tau_feature="X_1", seed=1)
    expected = (out["mu0"] + out["t"].cast(pl.Float64) * out["tau"]).mean()
    assert out["y"].mean() == pytest.approx(expected, abs=0.003)
    treated = out.filter(pl.col("t") == 1)["y"].mean()
    control = out.filter(pl.col("t") == 0)["y"].mean()
    assert isinstance(treated, float)
    assert isinstance(control, float)
    assert treated - control == pytest.approx(0.05, abs=0.006)  # randomized t: ATE recovered


def test_real_t_and_features_are_kept() -> None:
    df = real_like()
    out = make_semisynthetic(df, 0.05, "X_1", seed=0)
    assert out["t"].to_list() == df["t"].to_list()
    assert out["X_0"].to_list() == df["X_0"].to_list()
    assert out["row_id"].to_list() == df["row_id"].to_list()


def test_effect_pushing_probability_above_one_is_rejected() -> None:
    with pytest.raises(SemisyntheticError, match=r"outside \[0, 1\]"):
        make_semisynthetic(real_like(), target_ate=0.9, tau_feature="X_1", seed=0)


def test_negative_effect_pushing_probability_below_zero_is_rejected() -> None:
    with pytest.raises(SemisyntheticError, match=r"outside \[0, 1\]"):
        make_semisynthetic(real_like(), target_ate=-0.2, tau_feature="X_1", seed=0)


def test_feature_without_upper_half_is_rejected() -> None:
    df = real_like().with_columns(pl.lit(1.0).alias("X_1"))
    with pytest.raises(SemisyntheticError, match="no rows above its median"):
        make_semisynthetic(df, 0.05, "X_1", seed=0)


def test_unknown_tau_feature_is_rejected() -> None:
    with pytest.raises(SemisyntheticError, match="unknown tau_feature 'X_9'"):
        make_semisynthetic(real_like(), 0.05, "X_9", seed=0)
