"""Fold assignment for cross-fitting (RED ZONE R3: a row's nuisance models never train on it)."""

import numpy as np
from sklearn.model_selection import StratifiedKFold


def fold_ids(t: np.ndarray, k: int, seed: int) -> np.ndarray:
    """Fold index per row, stratified by treatment arm and shuffled with `seed`."""
    folds = np.empty(len(t), dtype=np.int64)
    splitter = StratifiedKFold(n_splits=k, shuffle=True, random_state=seed)
    for fold, (_, held_out) in enumerate(splitter.split(np.zeros(len(t)), t)):
        folds[held_out] = fold
    return folds
