import numpy as np
import pytest

from cde.policy.budget import budget_count, random_policy, top_k_policy


def treated(policy: np.ndarray) -> set[int]:
    return {int(i) for i in np.flatnonzero(policy)}


def test_top_half_by_score() -> None:
    policy = top_k_policy(np.array([0.3, 0.1, 0.2, 0.4]), np.arange(4), budget=0.5, seed=0)
    assert treated(policy) == {0, 3}
    assert policy.dtype == np.int8


def test_ties_are_deterministic_per_seed_and_stay_within_the_tied_block() -> None:
    row_id = np.array([7, 3, 5, 1])
    scores = np.array([0.2, 0.2, 0.2, 0.1])
    picks = [frozenset(row_id[top_k_policy(scores, row_id, 0.5, seed=s) == 1]) for s in range(20)]
    assert all(len(p) == 2 and 1 not in p for p in picks)  # never the lower-scored row
    assert picks[0] == frozenset(row_id[top_k_policy(scores, row_id, 0.5, seed=0) == 1])
    assert len(set(picks)) > 1  # the seed, not row_id order, decides among tied rows


def test_tied_rows_are_not_picked_by_file_order() -> None:
    # Criteo-like: a file sorted so that early row_ids differ from late ones. With every
    # score tied, a 30 % budget must pick row_ids spread over the whole file.
    row_id = np.arange(100_000)
    chosen = row_id[top_k_policy(np.zeros(len(row_id)), row_id, 0.3, seed=1) == 1]
    assert abs(chosen.mean() / len(row_id) - 0.5) < 0.01
    early_share = (chosen < 35_000).mean()
    assert abs(early_share - 0.35) < 0.01


def test_tie_break_ignores_input_order() -> None:
    scores = np.array([0.2, 0.2, 0.2, 0.1])
    row_id = np.array([7, 3, 5, 1])
    perm = np.array([2, 0, 3, 1])
    a = row_id[top_k_policy(scores, row_id, 0.5, seed=0) == 1]
    b = row_id[perm][top_k_policy(scores[perm], row_id[perm], 0.5, seed=0) == 1]
    assert set(a) == set(b)


@pytest.mark.parametrize(("budget", "expected"), [(0.0, 0), (1.0, 4), (0.33, 1), (0.25, 1)])
def test_budget_edges(budget: float, expected: int) -> None:
    assert (
        int(top_k_policy(np.array([0.1, 0.2, 0.3, 0.4]), np.arange(4), budget, seed=0).sum())
        == expected
    )


def test_float_budget_is_not_floored_down_by_rounding() -> None:
    assert 0.29 * 100 < 29  # the trap: 28.999999999999996
    assert budget_count(0.29, 100) == 29
    assert budget_count(0.7, 10) == 7


@pytest.mark.parametrize("budget", [-0.1, 1.1])
def test_budget_out_of_range(budget: float) -> None:
    with pytest.raises(ValueError, match="budget"):
        top_k_policy(np.zeros(4), np.arange(4), budget, seed=0)


def test_random_policy_size_and_seed() -> None:
    a = random_policy(np.arange(100), 0.3, seed=0)
    b = random_policy(np.arange(100), 0.3, seed=0)
    c = random_policy(np.arange(100), 0.3, seed=1)
    assert int(a.sum()) == 30
    assert np.array_equal(a, b)
    assert not np.array_equal(a, c)


def test_random_policy_depends_on_row_ids_not_order() -> None:
    ids = np.arange(50) * 2
    perm = np.random.default_rng(9).permutation(50)
    a = set(ids[random_policy(ids, 0.4, seed=3) == 1])
    b = set(ids[perm][random_policy(ids[perm], 0.4, seed=3) == 1])
    assert a == b


def test_score_and_row_id_length_mismatch() -> None:
    with pytest.raises(ValueError, match="same length"):
        top_k_policy(np.zeros(4), np.arange(3), 0.5, seed=0)
