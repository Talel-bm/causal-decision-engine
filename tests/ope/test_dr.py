import numpy as np
import pytest
from sklearn.linear_model import LogisticRegression

from cde.ope.dr import crossfit_outcomes, dr


def test_perfect_outcome_model_gives_model_value_regardless_of_propensity() -> None:
    # Deterministic outcomes: y equals mu(x, t) exactly, so every residual is 0.
    rng = np.random.default_rng(0)
    n = 1000
    mu0 = rng.integers(0, 2, size=n).astype(float)
    mu1 = rng.integers(0, 2, size=n).astype(float)
    t = rng.integers(0, 2, size=n)
    y = np.where(t == 1, mu1, mu0)
    policy = rng.integers(0, 2, size=n)
    expected = float(np.where(policy == 1, mu1, mu0).mean())
    for e in (np.full(n, 0.5), rng.uniform(0.05, 0.95, size=n)):
        assert dr(t, y, e, policy, mu0, mu1, n_boot=20).value == pytest.approx(expected)


def test_wrong_outcome_model_is_corrected_by_ips_term() -> None:
    # Known e, outcome model constant 0 (badly wrong): DR reduces to IPS, which is unbiased.
    rng = np.random.default_rng(1)
    n = 200_000
    e = rng.uniform(0.2, 0.8, size=n)
    t = (rng.random(n) < e).astype(int)
    y = (rng.random(n) < 0.3 + 0.1 * t).astype(int)
    zero = np.zeros(n)
    est = dr(t, y, e, np.ones(n, dtype=int), zero, zero, n_boot=20)
    assert est.value == pytest.approx(0.4, abs=0.01)


def test_spec_fixture_with_zero_outcome_model_equals_ips() -> None:
    t, y = np.array([1, 1, 0, 0]), np.array([1, 0, 1, 0])
    e = np.array([0.8, 0.8, 0.5, 0.5])
    zero = np.zeros(4)
    assert dr(
        t, y, e, np.ones(4, dtype=int), zero, zero, clip=0.0, n_boot=20
    ).value == pytest.approx(0.3125)


def test_propensity_validation_and_lengths() -> None:
    t, y = np.array([1, 0]), np.array([1, 0])
    with pytest.raises(ValueError, match=r"propensity out of \(0,1\)"):
        dr(t, y, np.array([0.0, 0.5]), np.ones(2), np.zeros(2), np.zeros(2))
    with pytest.raises(ValueError, match="same length"):
        dr(t, y, np.array([0.5, 0.5]), np.ones(2), np.zeros(3), np.zeros(2))


def test_crossfit_outcomes_are_out_of_fold() -> None:
    rng = np.random.default_rng(2)
    n = 3000
    x = rng.normal(size=(n, 2))
    t = rng.integers(0, 2, size=n)
    y = (rng.random(n) < 1 / (1 + np.exp(-x[:, 0]))).astype(int)
    mu0, mu1 = crossfit_outcomes(
        x, t, y, folds=3, seed=0, model_factory=lambda s: LogisticRegression()
    )
    assert mu0.shape == mu1.shape == (n,)
    assert np.all((mu0 > 0) & (mu0 < 1))
    assert np.corrcoef(mu1, x[:, 0])[0, 1] > 0.9
