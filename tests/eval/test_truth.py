import numpy as np
import pytest

from cde.eval.truth import exact_value, ht_value

T = np.array([1, 1, 0, 0])
Y = np.array([1, 0, 1, 0])


def test_treat_all_on_spec_fixture() -> None:
    est = ht_value(T, Y, policy=np.ones(4), p_rct=0.5)
    assert est.value == pytest.approx(0.5)  # (1/4) * (1/0.5 + 0)


def test_treat_nobody_on_spec_fixture() -> None:
    assert ht_value(T, Y, policy=np.zeros(4), p_rct=0.5).value == pytest.approx(0.5)


def test_mixed_policy_uses_matching_arm_only() -> None:
    # policy treats rows 0 and 2: row 0 (t=1, y=1) matches -> 1/0.5; row 2 (t=0) does not match
    # rows 1, 3 are untreated by policy: row 3 (t=0, y=0) matches -> 0; row 1 (t=1) does not
    est = ht_value(T, Y, policy=np.array([1, 0, 1, 0]), p_rct=0.5)
    assert est.value == pytest.approx(0.5)  # (1/4) * 2


def test_unequal_rct_probability() -> None:
    # p = 0.8: treated terms weigh 1/0.8, control terms 1/0.2
    est = ht_value(T, Y, policy=np.zeros(4), p_rct=0.8)
    assert est.value == pytest.approx((1 / 0.2) / 4)


def test_no_converting_control_row_gives_zero_not_nan() -> None:
    est = ht_value(np.array([1, 1, 0, 0]), np.array([1, 1, 0, 0]), np.zeros(4), p_rct=0.5)
    assert est.value == 0.0
    assert est.low == 0.0
    assert est.high == 0.0


def test_ci_covers_true_value_about_95_percent() -> None:
    covered = 0
    true_value = 0.1 + 0.5 * 0.05  # half the rows treated by the policy, ATE 0.05
    for seed in range(300):
        rng = np.random.default_rng(seed)
        n = 4000
        t = rng.integers(0, 2, size=n)
        y = (rng.random(n) < 0.1 + 0.05 * t).astype(int)
        policy = (np.arange(n) % 2).astype(int)
        est = ht_value(t, y, policy, p_rct=0.5)
        covered += est.low <= true_value <= est.high
    assert 0.92 <= covered / 300 <= 0.98


def test_ht_is_unbiased_against_known_truth() -> None:
    rng = np.random.default_rng(0)
    n = 400_000
    t = rng.integers(0, 2, size=n)
    y = (rng.random(n) < 0.2 + 0.1 * t).astype(int)
    assert ht_value(t, y, np.ones(n), 0.5).value == pytest.approx(0.3, abs=0.005)


def test_exact_value_semisynthetic() -> None:
    mu0 = np.array([0.1, 0.2, 0.3, 0.4])
    tau = np.array([0.0, 0.1, 0.0, 0.1])
    assert exact_value(mu0, tau, np.zeros(4)) == pytest.approx(0.25)
    assert exact_value(mu0, tau, np.ones(4)) == pytest.approx(0.30)
    assert exact_value(mu0, tau, np.array([0, 1, 0, 0])) == pytest.approx(0.275)


@pytest.mark.parametrize("p", [0.0, 1.0])
def test_rct_probability_bounds(p: float) -> None:
    with pytest.raises(ValueError, match="p_rct"):
        ht_value(T, Y, np.ones(4), p_rct=p)


def test_length_mismatch_is_rejected() -> None:
    with pytest.raises(ValueError, match="same length"):
        ht_value(T, Y, np.ones(3), p_rct=0.5)
