"""DR-learner (Kennedy 2023) with K-fold cross-fitting (RED ZONE R3).

For each fold k, nuisance models mu0, mu1, e are trained on the other folds only and
used to build the doubly robust pseudo-outcome on fold k:
    phi = mu1 - mu0 + t * (y - mu1) / e - (1 - t) * (y - mu0) / (1 - e),
with e clipped to [clip, 1 - clip]. A final regressor of phi on X gives tau_hat.
"""

from collections.abc import Callable
from typing import Any

import numpy as np

from cde.cate.base import CateLearner, make_classifier, make_regressor, proba
from cde.cate.crossfit import fold_ids


class DRLearner(CateLearner):
    def __init__(
        self,
        seed: int = 0,
        folds: int = 5,
        clip: float = 0.01,
        model_factory: Callable[[int], Any] = make_classifier,
    ) -> None:
        super().__init__(seed)
        self.folds = folds
        self.clip = clip
        self.model_factory = model_factory

    def _fit(self, x: np.ndarray, t: np.ndarray, y: np.ndarray) -> None:
        self.fold_ids_ = fold_ids(t, self.folds, self.seed)
        self.nuisance_train_rows_: dict[int, np.ndarray] = {}
        phi = np.empty(len(x))
        self.residuals_ = np.empty(len(x))  # y - mu_t(x), exposed for the leak test
        for fold in range(self.folds):
            own = self.fold_ids_ == fold
            train = np.flatnonzero(~own)
            t_train = t[train]
            for arm, name in ((1, "treated"), (0, "control")):
                if not np.any(t_train == arm):
                    raise ValueError(f"no {name} rows in training data of fold {fold}")
            self.nuisance_train_rows_[fold] = train
            x_tr, y_tr = x[train], y[train]
            mu0 = self.model_factory(self.seed).fit(x_tr[t_train == 0], y_tr[t_train == 0])
            mu1 = self.model_factory(self.seed).fit(x_tr[t_train == 1], y_tr[t_train == 1])
            prop = self.model_factory(self.seed).fit(x_tr, t_train)

            x_own, t_own, y_own = x[own], t[own], y[own]
            m0, m1 = proba(mu0, x_own), proba(mu1, x_own)
            e = np.clip(proba(prop, x_own), self.clip, 1 - self.clip)
            phi[own] = m1 - m0 + t_own * (y_own - m1) / e - (1 - t_own) * (y_own - m0) / (1 - e)
            self.residuals_[own] = y_own - np.where(t_own == 1, m1, m0)
        self.final = make_regressor(self.seed).fit(x, phi)

    def _predict(self, x: np.ndarray) -> np.ndarray:
        tau: np.ndarray = np.asarray(self.final.predict(x))
        return tau
