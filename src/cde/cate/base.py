"""Shared interface and base model for the CATE learners (SPEC AC-7)."""

from abc import ABC, abstractmethod
from typing import Any, Self

import numpy as np
from lightgbm import LGBMClassifier, LGBMRegressor
from sklearn.exceptions import NotFittedError

# Fixed threads + deterministic mode keep a seed's results identical across runs (AC-11).
N_THREADS = 2


def make_classifier(seed: int) -> LGBMClassifier:
    """Base outcome/propensity model. Conservative leaves for rare binary outcomes."""
    return LGBMClassifier(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=N_THREADS,
        deterministic=True,
        force_row_wise=True,
        verbose=-1,
    )


def make_regressor(seed: int) -> LGBMRegressor:
    """Second-stage model for imputed effects (X) and pseudo-outcomes (DR)."""
    return LGBMRegressor(
        n_estimators=200,
        learning_rate=0.05,
        num_leaves=15,
        min_child_samples=100,
        subsample=0.8,
        subsample_freq=1,
        colsample_bytree=0.8,
        random_state=seed,
        n_jobs=N_THREADS,
        deterministic=True,
        force_row_wise=True,
        verbose=-1,
    )


def proba(model: Any, x: np.ndarray) -> np.ndarray:
    p: np.ndarray = np.asarray(model.predict_proba(x))[:, 1]
    return p


def check_arms(t: np.ndarray, where: str) -> None:
    for arm, name in ((1, "treated"), (0, "control")):
        if not np.any(t == arm):
            raise ValueError(f"no {name} rows in {where}")


class CateLearner(ABC):
    """fit(X, t, y) then predict(X) -> tau_hat of shape (n,)."""

    def __init__(self, seed: int = 0) -> None:
        self.seed = seed
        self._fitted = False

    @abstractmethod
    def _fit(self, x: np.ndarray, t: np.ndarray, y: np.ndarray) -> None: ...

    @abstractmethod
    def _predict(self, x: np.ndarray) -> np.ndarray: ...

    def fit(self, x: np.ndarray, t: np.ndarray, y: np.ndarray) -> Self:
        if not len(x) == len(t) == len(y):
            raise ValueError("X, t and y must have the same length")
        self._fit(x, t, y)
        self._fitted = True
        return self

    def predict(self, x: np.ndarray) -> np.ndarray:
        if not self._fitted:
            raise NotFittedError(f"{type(self).__name__} must be fit before predict")
        return self._predict(x)
