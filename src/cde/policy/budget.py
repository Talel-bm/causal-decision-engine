"""Budget-constrained targeting (SPEC AC-9, D-008): treat the floor(b * n) highest-scoring rows.

Scores are predicted uplift for the learners, predicted P(y=1 | x, t=1) for the "likely
converters" baseline, and the true tau for the semi-synthetic oracle. Ties are broken by
ascending row_id, so a policy depends only on (scores, row_id, budget), never on row order.
"""

import math

import numpy as np

# Absorbs float error such as 0.29 * 100 = 28.999999999999996 before flooring.
_FLOOR_TOLERANCE = 1e-9


def budget_count(budget: float, n: int) -> int:
    if not 0.0 <= budget <= 1.0:
        raise ValueError(f"budget must be in [0, 1], got {budget}")
    return min(n, math.floor(budget * n + _FLOOR_TOLERANCE))


def top_k_policy(scores: np.ndarray, row_id: np.ndarray, budget: float) -> np.ndarray:
    if len(scores) != len(row_id):
        raise ValueError("scores and row_id must have the same length")
    k = budget_count(budget, len(scores))
    order = np.lexsort((row_id, -scores))  # primary: score desc; secondary: row_id asc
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
