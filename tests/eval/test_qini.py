import numpy as np
import pytest

from cde.data.synthetic import make_synthetic
from cde.eval.qini import auuc, qini_curve


def test_hand_computed_curve() -> None:
    # Ranked order: (t=1,y=1) (t=0,y=0) (t=1,y=0) (t=0,y=1)
    # q(k) = Y_T(k) - Y_C(k) * N_T(k) / N_C(k), with the correction 0 while N_C(k) = 0:
    # k=1: 1 - 0 = 1; k=2: 1 - 0*1/1 = 1; k=3: 1 - 0*2/1 = 1; k=4: 1 - 1*2/2 = 0. Divided by n = 4.
    scores = np.array([0.9, 0.8, 0.7, 0.6])
    t = np.array([1, 0, 1, 0])
    y = np.array([1, 0, 0, 1])
    frac, q = qini_curve(scores, t, y, np.arange(4), seed=0)
    assert frac.tolist() == [0.0, 0.25, 0.5, 0.75, 1.0]
    assert q.tolist() == pytest.approx([0.0, 0.25, 0.25, 0.25, 0.0])


def test_curve_ignores_input_order() -> None:
    rng = np.random.default_rng(0)
    scores, t, y = rng.random(200), rng.integers(0, 2, 200), rng.integers(0, 2, 200)
    ids = np.arange(200)
    perm = rng.permutation(200)
    a = qini_curve(scores, t, y, ids, seed=0)[1]
    b = qini_curve(scores[perm], t[perm], y[perm], ids[perm], seed=0)[1]
    assert np.allclose(a, b)


def test_curve_ends_at_population_uplift() -> None:
    df = make_synthetic(50_000, seed=1, ate=0.05)
    t, y = df["t"].to_numpy(), df["y"].to_numpy()
    _, q = qini_curve(
        np.random.default_rng(0).random(len(t)), t, y, df["row_id"].to_numpy(), seed=0
    )
    expected = (y[t == 1].mean() - y[t == 0].mean()) * (t == 1).mean()
    assert q[-1] == pytest.approx(expected)


def test_perfect_ranking_beats_random_and_random_is_about_zero() -> None:
    perfect, random = [], []
    for seed in range(20):
        df = make_synthetic(20_000, seed=seed, ate=0.05)
        t, y, ids = df["t"].to_numpy(), df["y"].to_numpy(), df["row_id"].to_numpy()
        perfect.append(auuc(df["tau"].to_numpy() + 1e-9 * df["X_0"].to_numpy(), t, y, ids, seed=0))
        random.append(auuc(np.random.default_rng(seed).random(len(t)), t, y, ids, seed=0))
    assert np.mean(perfect) > np.mean(random) + 0.005
    assert np.mean(random) == pytest.approx(0.0, abs=0.01)


def test_unequal_arms_like_criteo() -> None:
    df = make_synthetic(40_000, seed=3, ate=0.05, p=0.85)
    t, y, ids = df["t"].to_numpy(), df["y"].to_numpy(), df["row_id"].to_numpy()
    assert auuc(df["tau"].to_numpy(), t, y, ids, seed=0) > 0.005


def test_length_mismatch() -> None:
    with pytest.raises(ValueError, match="same length"):
        qini_curve(np.zeros(3), np.zeros(3), np.zeros(2), np.arange(3), seed=0)


def test_fully_tied_scores_on_sorted_data_follow_the_random_line() -> None:
    # Regression (D-012): Criteo's file puts treated, high-converting rows first. With all
    # scores tied, ordering ties by row_id made the Qini curve rise far above the random line.
    n = 40_000
    row_id = np.arange(n)
    early = row_id < n // 3
    t = np.where(early, 1, np.arange(n) % 2).astype(np.int8)
    y = np.where(early, (np.arange(n) % 10 == 0), (np.arange(n) % 50 == 0)).astype(np.int8)
    frac, q = qini_curve(np.zeros(n), t, y, row_id, seed=3)
    assert np.max(np.abs(q - frac * q[-1])) < 0.004
