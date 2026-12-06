import warnings

import numpy as np
import pytest
from sklearn.exceptions import NotFittedError
from sklearn.neighbors import KNeighborsClassifier

from cde.cate.base import CateLearner
from cde.cate.crossfit import fold_ids
from cde.cate.drlearner import DRLearner
from cde.cate.xlearner import XLearner
from cde.sim.logging_policy import simulate_logging

from .helpers import arrays, constant_effect, step_effect

LEARNERS: list[type[CateLearner]] = [XLearner, DRLearner]


@pytest.mark.parametrize("cls", LEARNERS)
def test_constant_effect_mean_recovered(cls: type[CateLearner]) -> None:
    x, t, y = arrays(constant_effect())
    assert cls(seed=0).fit(x, t, y).predict(x).mean() == pytest.approx(0.05, abs=0.01)


@pytest.mark.parametrize("cls", LEARNERS)
def test_step_effect_top_decile_is_mostly_the_effect_half(cls: type[CateLearner]) -> None:
    df = step_effect()
    x, t, y = arrays(df)
    tau_hat = cls(seed=0).fit(x, t, y).predict(x)
    top = np.argsort(-tau_hat)[: len(x) // 10]
    assert (df["X_0"].to_numpy()[top] > 0).mean() >= 0.8


def test_fold_ids_are_stratified_and_seeded() -> None:
    t = np.array([1] * 30 + [0] * 70)
    folds = fold_ids(t, k=5, seed=0)
    assert sorted(set(folds.tolist())) == [0, 1, 2, 3, 4]
    for f in range(5):
        assert (t[folds == f] == 1).sum() == 6
    assert np.array_equal(folds, fold_ids(t, k=5, seed=0))
    assert not np.array_equal(folds, fold_ids(t, k=5, seed=1))


def test_dr_nuisance_models_never_see_their_own_rows() -> None:
    x, t, y = arrays(constant_effect(2000))
    learner = DRLearner(seed=0, folds=4).fit(x, t, y)
    for fold, train_rows in learner.nuisance_train_rows_.items():
        own_rows = np.flatnonzero(learner.fold_ids_ == fold)
        assert np.intersect1d(train_rows, own_rows).size == 0
        assert len(train_rows) + len(own_rows) == len(x)


def test_dr_cross_fitting_defeats_a_memorizing_model() -> None:
    # A 1-NN classifier reproduces each training row's label exactly. If the nuisance model had
    # seen the row (no cross-fitting), every residual y - mu_t(x) would be 0.
    x, t, y = arrays(constant_effect(2000))
    learner = DRLearner(seed=0, folds=4, model_factory=lambda seed: KNeighborsClassifier(1))
    learner.fit(x, t, y)
    residuals = learner.residuals_
    assert np.mean(residuals != 0) > 0.05


def test_dr_training_fold_without_treated_rows_names_fold_and_arm() -> None:
    x, _, y = arrays(constant_effect(300))
    t = np.zeros(len(x), dtype=np.int8)
    t[0] = 1  # the only treated row: its fold's training set has none
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)  # sklearn: class smaller than n_splits
        with pytest.raises(ValueError, match=r"no treated rows in training data of fold \d"):
            DRLearner(seed=0, folds=3).fit(x, t, y)


@pytest.mark.parametrize("cls", LEARNERS)
def test_predict_before_fit(cls: type[CateLearner]) -> None:
    with pytest.raises(NotFittedError):
        cls().predict(np.zeros((3, 5)))


@pytest.mark.parametrize("cls", LEARNERS)
def test_same_seed_same_predictions(cls: type[CateLearner]) -> None:
    x, t, y = arrays(constant_effect(3000))
    assert np.array_equal(cls(seed=2).fit(x, t, y).predict(x), cls(seed=2).fit(x, t, y).predict(x))


def test_dr_beats_naive_difference_under_confounding() -> None:
    pool = constant_effect(40_000, seed=3)
    logged = simulate_logging(pool, 0.5, 2.0, {"X_0": 1.0}, seed=3).data
    x, t, y = arrays(logged.drop("e"))
    naive_error = abs(y[t == 1].mean() - y[t == 0].mean() - 0.05)
    dr_error = abs(DRLearner(seed=0).fit(x, t, y).predict(x).mean() - 0.05)
    assert naive_error > 0.03
    assert dr_error < naive_error / 2
