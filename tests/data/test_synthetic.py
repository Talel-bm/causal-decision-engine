import numpy as np
import pytest

from cde.data.schema import validate_standard
from cde.data.synthetic import make_synthetic


def test_schema_and_determinism() -> None:
    a = make_synthetic(1000, seed=0)
    validate_standard(a)
    assert a.equals(make_synthetic(1000, seed=0))
    assert not a.equals(make_synthetic(1000, seed=1))


def test_heterogeneous_tau_is_a_step_with_the_requested_mean() -> None:
    df = make_synthetic(100_000, seed=0, ate=0.05)
    tau, x0 = df["tau"].to_numpy(), df["X_0"].to_numpy()
    assert set(np.unique(tau)) == {0.0, 0.1}
    assert np.all(tau[x0 > 0] == 0.1)
    assert tau.mean() == pytest.approx(0.05, abs=0.002)


def test_randomized_difference_recovers_ate() -> None:
    df = make_synthetic(200_000, seed=1, ate=0.05, heterogeneous=False)
    t, y = df["t"].to_numpy(), df["y"].to_numpy()
    assert y[t == 1].mean() - y[t == 0].mean() == pytest.approx(0.05, abs=0.006)


def test_treatment_probability() -> None:
    assert make_synthetic(100_000, seed=2, p=0.85)["t"].mean() == pytest.approx(0.85, abs=0.005)
