import numpy as np
import pytest
from sklearn.exceptions import NotFittedError

from cde.cate.base import CateLearner
from cde.cate.meta import SLearner, TLearner

from .helpers import arrays, constant_effect, step_effect

LEARNERS: list[type[CateLearner]] = [SLearner, TLearner]


@pytest.mark.parametrize("cls", LEARNERS)
def test_constant_effect_mean_recovered(cls: type[CateLearner]) -> None:
    x, t, y = arrays(constant_effect())
    tau_hat = cls(seed=0).fit(x, t, y).predict(x)
    assert tau_hat.shape == (len(x),)
    assert tau_hat.mean() == pytest.approx(0.05, abs=0.01)


def test_t_learner_ranks_step_effect() -> None:
    df = step_effect()
    x, t, y = arrays(df)
    tau_hat = TLearner(seed=0).fit(x, t, y).predict(x)
    top = np.argsort(-tau_hat)[: len(x) // 10]
    assert (df["X_0"].to_numpy()[top] > 0).mean() >= 0.8


@pytest.mark.parametrize("cls", LEARNERS)
def test_predict_before_fit(cls: type[CateLearner]) -> None:
    with pytest.raises(NotFittedError):
        cls().predict(np.zeros((3, 5)))


@pytest.mark.parametrize("cls", LEARNERS)
def test_no_treated_rows(cls: type[CateLearner]) -> None:
    x, _, y = arrays(constant_effect(500))
    with pytest.raises(ValueError, match="no treated rows"):
        cls().fit(x, np.zeros(len(x), dtype=np.int8), y)


@pytest.mark.parametrize("cls", LEARNERS)
def test_same_seed_same_predictions(cls: type[CateLearner]) -> None:
    x, t, y = arrays(constant_effect(3000))
    a = cls(seed=1).fit(x, t, y).predict(x)
    b = cls(seed=1).fit(x, t, y).predict(x)
    assert np.array_equal(a, b)


def test_t_learner_outcomes_feed_likely_converter_baseline() -> None:
    x, t, y = arrays(constant_effect(5000))
    mu0, mu1 = TLearner(seed=0).fit(x, t, y).predict_outcomes(x)
    assert mu1.mean() == pytest.approx(y[t == 1].mean(), abs=0.01)
    assert mu0.mean() == pytest.approx(y[t == 0].mean(), abs=0.01)


def test_length_mismatch() -> None:
    x, t, y = arrays(constant_effect(500))
    with pytest.raises(ValueError, match="same length"):
        SLearner().fit(x, t[:-1], y)
