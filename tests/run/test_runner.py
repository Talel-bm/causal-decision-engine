from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from cde.cate.base import CateLearner
from cde.config import ExperimentConfig, load_config
from cde.run import runner
from cde.run.runner import run_experiment

SMOKE = Path(__file__).parents[2] / "configs" / "smoke.yaml"


def tiny(**changes: object) -> ExperimentConfig:
    cfg = load_config(SMOKE)
    small = replace(
        cfg,
        dataset=replace(cfg.dataset, n_rows=3000),
        ope=replace(cfg.ope, bootstrap=20),
        crossfit_folds=2,
        modes=("real",),
    )
    return replace(small, **changes)  # type: ignore[arg-type]


def quiet(_: str) -> None:
    pass


@pytest.fixture(scope="module")
def real_run() -> runner.RunResult:
    return run_experiment(tiny(), Path("unused"), log=quiet)


def test_row_counts_match_the_grid(real_run: runner.RunResult) -> None:
    m = real_run.metrics
    learner_rows = m.filter(pl.col("policy_kind") == "learner")
    # 2 gammas x 4 learners x 3 budgets x 3 estimators (SPEC AC-10 example)
    assert learner_rows.height == 72
    baselines = m.filter(pl.col("policy_kind") == "baseline")
    assert set(baselines["policy"]) == {"likely_converters", "random"}
    assert baselines.height == 2 * 2 * 3 * 3
    assert set(m["status"]) == {"ok"}
    assert not real_run.failed


def test_metric_columns_and_values_are_sane(real_run: runner.RunResult) -> None:
    m = real_run.metrics
    for col in (
        "truth",
        "truth_low",
        "truth_high",
        "estimate",
        "est_low",
        "est_high",
        "error_abs",
        "ess",
        "e_min",
        "e_max",
        "share_clipped",
        "n_logged",
    ):
        assert col in m.columns, col
    assert (m["truth_low"] <= m["truth"]).all()
    assert (m["truth"] <= m["truth_high"]).all()
    assert (m["error_abs"] >= 0).all()
    gamma0 = m.filter(pl.col("gamma") == 0.0)
    assert gamma0["e_min"].min() == pytest.approx(0.5)
    assert gamma0["e_max"].max() == pytest.approx(0.5)


def test_same_budget_same_truth_across_estimators(real_run: runner.RunResult) -> None:
    per_cell = real_run.metrics.group_by("gamma", "policy", "budget").agg(
        pl.col("truth").n_unique()
    )
    assert (per_cell["truth"] == 1).all()


def test_qini_curves_per_scored_policy(real_run: runner.RunResult) -> None:
    q = real_run.qini
    assert set(q["policy"]) == {"s", "t", "x", "dr", "likely_converters"}
    counts = q.group_by("gamma", "policy").len()
    assert (counts["len"] == 101).all()
    assert q["frac"].min() == 0.0
    assert q["frac"].max() == 1.0


def test_holdout_size_caps_the_truth_set() -> None:
    base = tiny()
    lines: list[str] = []
    cfg = replace(base, split=replace(base.split, holdout_size=300))
    result = run_experiment(cfg, Path("unused"), log=lines.append)
    assert any("hold-out 300" in line for line in lines)
    uncapped: list[str] = []
    run_experiment(base, Path("unused"), log=uncapped.append)
    assert not any("hold-out 300" in line for line in uncapped)
    assert result.metrics.height > 0


def test_semisynthetic_mode_has_exact_truth_and_oracle() -> None:
    result = run_experiment(tiny(modes=("semisynthetic",)), Path("unused"), log=quiet)
    m = result.metrics
    assert "oracle" in set(m["policy"])
    assert (m["truth_low"] == m["truth"]).all()
    oracle = m.filter((pl.col("policy") == "oracle") & (pl.col("budget") == 0.5))
    random = m.filter((pl.col("policy") == "random") & (pl.col("budget") == 0.5))
    assert oracle["truth"].to_numpy().mean() > random["truth"].to_numpy().mean()


class Broken(CateLearner):
    def _fit(self, x: np.ndarray, t: np.ndarray, y: np.ndarray) -> None:
        raise RuntimeError("boom")

    def _predict(self, x: np.ndarray) -> np.ndarray:
        raise AssertionError("unreachable")


def test_failed_learner_is_recorded_and_others_finish(monkeypatch: pytest.MonkeyPatch) -> None:
    original = runner.make_learner

    def patched(name: str, cfg: ExperimentConfig, seed: int) -> CateLearner:
        return Broken(seed) if name == "x" else original(name, cfg, seed)

    monkeypatch.setattr(runner, "make_learner", patched)
    result = run_experiment(tiny(), Path("unused"), log=quiet)
    m = result.metrics
    failed = m.filter(pl.col("status") == "failed")
    assert set(failed["policy"]) == {"x"}
    assert failed.height == 2 * 3 * 3
    assert all("boom" in e for e in failed["error"])
    assert m.filter((pl.col("policy") == "dr") & (pl.col("status") == "ok")).height == 18
    assert result.failed


class Memorizer(CateLearner):
    """Scores 1 exactly the treated converters it was trained on, 0 for any other row."""

    def _fit(self, x: np.ndarray, t: np.ndarray, y: np.ndarray) -> None:
        self.seen = {row.tobytes() for row in x[(t == 1) & (y == 1)]}

    def _predict(self, x: np.ndarray) -> np.ndarray:
        return np.array([float(row.tobytes() in self.seen) for row in x])


def test_ope_scores_policies_on_rows_the_learners_never_saw(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # Regression: OPE used the learners' own training rows, so a learner that memorizes its
    # training converters looked far better off-policy than on the hold-out.
    monkeypatch.setattr(runner, "make_learner", lambda name, cfg, seed: Memorizer(seed))
    cfg = tiny(learners=("s",), estimators=("ips",), seeds=tuple(range(6)))  # SE ~0.007
    m = run_experiment(cfg, Path("unused"), log=quiet).metrics.filter(pl.col("policy") == "s")
    bias = (m["estimate"] - m["truth"]).to_numpy()
    assert abs(bias.mean()) < 0.02, bias


def test_same_config_same_metrics() -> None:
    cfg = tiny(learners=("t",), simulator=replace(tiny().simulator, gammas=(2.0,)))
    a = run_experiment(cfg, Path("unused"), log=quiet).metrics
    b = run_experiment(cfg, Path("unused"), log=quiet).metrics
    assert a.equals(b)


def test_truth_nobody_and_propensity_histogram(real_run: runner.RunResult) -> None:
    m = real_run.metrics.filter(pl.col("status") == "ok")
    zero_budget = m.filter(pl.col("budget") == 0.1)
    assert zero_budget["truth_nobody"].n_unique() == 1  # H does not depend on gamma
    hist = real_run.propensity
    assert hist.group_by("gamma").len()["len"].to_list() == [20, 20]
    logged = m.group_by("gamma").agg(pl.col("n_logged").first()).sort("gamma")
    totals = hist.group_by("gamma").agg(pl.col("count").sum()).sort("gamma")
    assert totals["count"].to_list() == logged["n_logged"].to_list()
