import numpy as np
import pytest

from cde.policy.budget import budget_count, random_policy, top_k_policy


def treated(policy: np.ndarray) -> set[int]:
    return {int(i) for i in np.flatnonzero(policy)}


def test_top_half_by_score() -> None:
    policy = top_k_policy(np.array([0.3, 0.1, 0.2, 0.4]), np.arange(4), budget=0.5)
    assert treated(policy) == {0, 3}
    assert policy.dtype == np.int8


def test_ties_broken_by_row_id() -> None:
    row_id = np.array([7, 3, 5, 1])
    policy = top_k_policy(np.array([0.2, 0.2, 0.2, 0.1]), row_id, budget=0.5)
    assert {int(r) for r in row_id[policy == 1]} == {3, 5}


def test_tie_break_ignores_input_order() -> None:
    scores = np.array([0.2, 0.2, 0.2, 0.1])
    row_id = np.array([7, 3, 5, 1])
    perm = np.array([2, 0, 3, 1])
    a = row_id[top_k_policy(scores, row_id, 0.5) == 1]
    b = row_id[perm][top_k_policy(scores[perm], row_id[perm], 0.5) == 1]
    assert set(a) == set(b)


@pytest.mark.parametrize(("budget", "expected"), [(0.0, 0), (1.0, 4), (0.33, 1), (0.25, 1)])
def test_budget_edges(budget: float, expected: int) -> None:
    assert int(top_k_policy(np.array([0.1, 0.2, 0.3, 0.4]), np.arange(4), budget).sum()) == expected


def test_float_budget_is_not_floored_down_by_rounding() -> None:
    assert 0.29 * 100 < 29  # the trap: 28.999999999999996
    assert budget_count(0.29, 100) == 29
    assert budget_count(0.7, 10) == 7


@pytest.mark.parametrize("budget", [-0.1, 1.1])
def test_budget_out_of_range(budget: float) -> None:
    with pytest.raises(ValueError, match="budget"):
        top_k_policy(np.zeros(4), np.arange(4), budget)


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
        top_k_policy(np.zeros(4), np.arange(3), 0.5)
