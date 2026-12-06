"""S- and T-learners on LightGBM classifiers (probability-scale uplift)."""

import numpy as np

from cde.cate.base import CateLearner, check_arms, make_classifier, proba


class SLearner(CateLearner):
    """One model on [X, t]; tau_hat(x) = mu(x, 1) - mu(x, 0)."""

    def _fit(self, x: np.ndarray, t: np.ndarray, y: np.ndarray) -> None:
        check_arms(t, "S-learner training data")
        self.model = make_classifier(self.seed).fit(np.column_stack([x, t]), y)

    def predict_outcomes(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        ones, zeros = np.ones(len(x)), np.zeros(len(x))
        return proba(self.model, np.column_stack([x, zeros])), proba(
            self.model, np.column_stack([x, ones])
        )

    def _predict(self, x: np.ndarray) -> np.ndarray:
        mu0, mu1 = self.predict_outcomes(x)
        tau: np.ndarray = mu1 - mu0
        return tau


class TLearner(CateLearner):
    """Separate models per arm; tau_hat(x) = mu1(x) - mu0(x)."""

    def _fit(self, x: np.ndarray, t: np.ndarray, y: np.ndarray) -> None:
        check_arms(t, "T-learner training data")
        self.model0 = make_classifier(self.seed).fit(x[t == 0], y[t == 0])
        self.model1 = make_classifier(self.seed).fit(x[t == 1], y[t == 1])

    def predict_outcomes(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        return proba(self.model0, x), proba(self.model1, x)

    def _predict(self, x: np.ndarray) -> np.ndarray:
        mu0, mu1 = self.predict_outcomes(x)
        tau: np.ndarray = mu1 - mu0
        return tau
