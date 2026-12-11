"""Qini curve and AUUC on a randomized sample (SPEC AC-10, D-008: own implementation).

Rank rows by score (descending; ties in seeded random order, like the budget policy, D-012). For the
top k rows: q(k) = Y_T(k) - Y_C(k) * N_T(k) / N_C(k) (Radcliffe 2007), with the control
term 0 while N_C(k) = 0. The curve is reported per customer: x = k / n, q = q(k) / n.
AUUC = area between the curve and the random-targeting line from (0, 0) to (1, q(n)/n),
so random scores give AUUC = 0 in expectation, and better rankings give larger AUUC.
"""

import numpy as np

from cde.policy.budget import rank_order


def qini_curve(
    scores: np.ndarray, t: np.ndarray, y: np.ndarray, row_id: np.ndarray, *, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    if not len(scores) == len(t) == len(y) == len(row_id):
        raise ValueError("scores, t, y and row_id must have the same length")
    order = rank_order(scores, row_id, seed)
    t_sorted, y_sorted = t[order], y[order]
    n_t = np.cumsum(t_sorted == 1)
    n_c = np.cumsum(t_sorted == 0)
    y_t = np.cumsum(y_sorted * (t_sorted == 1))
    y_c = np.cumsum(y_sorted * (t_sorted == 0))
    ratio = np.divide(n_t, n_c, out=np.zeros(len(n_t)), where=n_c > 0)
    q = y_t - y_c * ratio
    n = len(scores)
    frac = np.arange(n + 1) / n
    values = np.concatenate([[0.0], q / n])
    return frac, values


def auuc(
    scores: np.ndarray, t: np.ndarray, y: np.ndarray, row_id: np.ndarray, *, seed: int
) -> float:
    frac, q = qini_curve(scores, t, y, row_id, seed=seed)
    gain = q - frac * q[-1]
    widths = np.diff(frac)
    return float(np.sum(widths * (gain[1:] + gain[:-1]) / 2))
