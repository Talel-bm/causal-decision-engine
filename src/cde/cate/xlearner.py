"""X-learner (Kunzel et al. 2019) on LightGBM.

Stage 1: mu0, mu1 per arm. Imputed effects: D1 = y - mu0(x) on treated rows,
D0 = mu1(x) - y on control rows. Stage 2: tau1 fit on D1, tau0 fit on D0.
tau_hat(x) = e(x) * tau0(x) + (1 - e(x)) * tau1(x), with e(x) an estimated propensity.
"""

import numpy as np

from cde.cate.base import CateLearner, check_arms, make_classifier, make_regressor, proba


class XLearner(CateLearner):
    def _fit(self, x: np.ndarray, t: np.ndarray, y: np.ndarray) -> None:
        check_arms(t, "X-learner training data")
        treated, control = t == 1, t == 0
        mu0 = make_classifier(self.seed).fit(x[control], y[control])
        mu1 = make_classifier(self.seed).fit(x[treated], y[treated])
        d1 = y[treated] - proba(mu0, x[treated])
        d0 = proba(mu1, x[control]) - y[control]
        self.tau1 = make_regressor(self.seed).fit(x[treated], d1)
        self.tau0 = make_regressor(self.seed).fit(x[control], d0)
        self.propensity = make_classifier(self.seed).fit(x, t)

    def _predict(self, x: np.ndarray) -> np.ndarray:
        e = proba(self.propensity, x)
        tau: np.ndarray = e * self.tau0.predict(x) + (1 - e) * self.tau1.predict(x)
        return tau
