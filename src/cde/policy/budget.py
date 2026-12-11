"""Budget-constrained targeting (SPEC AC-9, D-008): treat the floor(b * n) highest-scoring rows.

Scores are predicted uplift for the learners, predicted P(y=1 | x, t=1) for the "likely
converters" baseline, and the true tau for the semi-synthetic oracle. Ties are broken by a
seeded hash of row_id (D-012), so a policy depends only on (scores, row_id, budget, seed),
never on row order, and tied rows are picked independently of file order: Criteo's file is
sorted by treatment and outcome, so breaking ties by row_id itself biased the truth.
"""

import math

import numpy as np

# Absorbs float error such as 0.29 * 100 = 28.999999999999996 before flooring.
_FLOOR_TOLERANCE = 1e-9


def budget_count(budget: float, n: int) -> int:
    if not 0.0 <= budget <= 1.0:
        raise ValueError(f"budget must be in [0, 1], got {budget}")
    return min(n, math.floor(budget * n + _FLOOR_TOLERANCE))


_MASK64 = (1 << 64) - 1


def tie_key(row_id: np.ndarray, seed: int) -> np.ndarray:
    """A seeded pseudo-random uint64 per row_id (splitmix64 finalizer), used to order ties."""
    offset = np.uint64((seed * 0x9E3779B97F4A7C15 + 0x632BE59BD9B4E019) & _MASK64)
    z = np.asarray(row_id).astype(np.uint64) + offset
    z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
    z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
    key: np.ndarray = z ^ (z >> np.uint64(31))
    return key


def rank_order(scores: np.ndarray, row_id: np.ndarray, seed: int) -> np.ndarray:
    """Indices by score descending; ties by tie_key, then row_id (fully deterministic)."""
    order: np.ndarray = np.lexsort((row_id, tie_key(row_id, seed), -scores))
    return order


def top_k_policy(scores: np.ndarray, row_id: np.ndarray, budget: float, *, seed: int) -> np.ndarray:
    if len(scores) != len(row_id):
        raise ValueError("scores and row_id must have the same length")
    k = budget_count(budget, len(scores))
    order = rank_order(scores, row_id, seed)
    policy = np.zeros(len(scores), dtype=np.int8)
    policy[order[:k]] = 1
    return policy


def random_policy(row_id: np.ndarray, budget: float, seed: int) -> np.ndarray:
    """Treat a random floor(b * n) rows; the draw is keyed on sorted row_ids, not on row order."""
    k = budget_count(budget, len(row_id))
    order = np.argsort(row_id, kind="stable")
    chosen = np.random.default_rng(seed).choice(len(row_id), size=k, replace=False)
    policy = np.zeros(len(row_id), dtype=np.int8)
    policy[order[chosen]] = 1
    return policy
