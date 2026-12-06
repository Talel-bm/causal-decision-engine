import math

import numpy as np
import pytest

from cde.ope.ips import ips, snips

T = np.array([1, 1, 0, 0])
Y = np.array([1, 0, 1, 0])
ALL = np.ones(4, dtype=np.int8)


def test_spec_example_equal_propensities() -> None:
    e = np.full(4, 0.5)
    assert ips(T, Y, e, ALL, clip=0.0).value == pytest.approx(0.5)  # (1/4) * (1/0.5)
    assert snips(T, Y, e, ALL, clip=0.0).value == pytest.approx(0.5)  # 2 / (2 + 2)


def test_spec_example_treated_propensity_0_8() -> None:
    e = np.array([0.8, 0.8, 0.5, 0.5])
    assert ips(T, Y, e, ALL, clip=0.0).value == pytest.approx(0.3125)  # (1/4) * (1/0.8)
    assert snips(T, Y, e, ALL, clip=0.0).value == pytest.approx(0.5)  # 1.25 / 2.5


def test_control_policy_weights_by_one_minus_e() -> None:
    e = np.array([0.5, 0.5, 0.8, 0.8])  # control rows were treated with prob 0.8
    est = ips(T, Y, e, np.zeros(4, dtype=np.int8), clip=0.0)
    assert est.value == pytest.approx((1 / 0.2) / 4)


@pytest.mark.parametrize("bad", [0.0, 1.0, -0.1, 1.2])
def test_propensity_outside_open_interval_is_rejected(bad: float) -> None:
    e = np.array([0.5, bad, 0.5, 0.5])
    with pytest.raises(ValueError, match=r"propensity out of \(0,1\)"):
        ips(T, Y, e, ALL)
    with pytest.raises(ValueError, match=r"propensity out of \(0,1\)"):
        snips(T, Y, e, ALL)


def test_clipping_bounds_the_weights() -> None:
    e = np.array([0.001, 0.5, 0.5, 0.5])
    clipped = ips(T, Y, e, ALL, clip=0.01).value
    assert clipped == pytest.approx((1 / 0.01) / 4)


def test_no_support_ips_zero_snips_nan_with_warning() -> None:
    t = np.zeros(4, dtype=np.int8)  # nobody was treated in the logs
    with pytest.warns(RuntimeWarning, match="no support"):
        est = snips(t, Y, np.full(4, 0.5), ALL)
    assert math.isnan(est.value)
    assert est.ess == 0.0
    assert ips(t, Y, np.full(4, 0.5), ALL).value == 0.0


def test_effective_sample_size() -> None:
    e = np.full(4, 0.5)
    assert ips(T, Y, e, ALL, clip=0.0).ess == pytest.approx(2.0)  # weights [2, 2, 0, 0]
    e = np.array([0.8, 0.2, 0.5, 0.5])  # weights [1.25, 5, 0, 0]
    assert ips(T, Y, e, ALL, clip=0.0).ess == pytest.approx(6.25**2 / (1.25**2 + 25))


def test_bootstrap_ci_contains_estimate_and_is_seeded() -> None:
    rng = np.random.default_rng(0)
    n = 5000
    e = rng.uniform(0.2, 0.8, size=n)
    t = (rng.random(n) < e).astype(np.int8)
    y = (rng.random(n) < 0.3).astype(np.int8)
    a = ips(t, y, e, np.ones(n, dtype=np.int8), n_boot=100, seed=1)
    b = ips(t, y, e, np.ones(n, dtype=np.int8), n_boot=100, seed=1)
    assert a.low < a.value < a.high
    assert (a.low, a.high) == (b.low, b.high)
    assert a.value == pytest.approx(0.3, abs=0.03)


def test_snips_has_lower_variance_than_ips_on_extreme_weights() -> None:
    estimates = {"ips": [], "snips": []}  # type: dict[str, list[float]]
    for seed in range(100):
        rng = np.random.default_rng(seed)
        n = 2000
        e = rng.uniform(0.02, 0.98, size=n)
        t = (rng.random(n) < e).astype(np.int8)
        y = (rng.random(n) < 0.5).astype(np.int8)
        pi = np.ones(n, dtype=np.int8)
        estimates["ips"].append(ips(t, y, e, pi, clip=0.0).value)
        estimates["snips"].append(snips(t, y, e, pi, clip=0.0).value)
    assert np.std(estimates["snips"]) < np.std(estimates["ips"])
