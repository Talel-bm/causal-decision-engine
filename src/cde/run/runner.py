"""Run one experiment config end to end (SPEC F2, AC-10).

For each seed and mode: load → balance check → split into pool P and randomized hold-out H →
for each gamma: confounded logs L(gamma) from P → fit learners on L → policies (top-b by score)
→ OPE estimates on L vs ground truth on H → one metrics row per
(mode, gamma, policy, budget, estimator, seed), plus Qini curves on H.

A policy "treat the top b fraction by score" is applied separately on L (for OPE) and on H
(for truth). This is valid because L keeps the pool's covariate distribution (T-007).
"""

import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl

from cde.cate.base import CateLearner, make_classifier, proba
from cde.cate.drlearner import DRLearner
from cde.cate.meta import SLearner, TLearner
from cde.cate.xlearner import XLearner
from cde.config import ExperimentConfig
from cde.data.criteo import load_criteo
from cde.data.hillstrom import load_hillstrom
from cde.data.schema import feature_columns
from cde.data.synthetic import make_synthetic
from cde.design.balance import check_balance
from cde.design.split import split_fraction, split_pool
from cde.eval.qini import auuc, qini_curve
from cde.eval.truth import exact_value, ht_value
from cde.ope.dr import crossfit_outcomes, dr
from cde.ope.ips import OpeEstimate, ips, snips
from cde.policy.budget import random_policy, top_k_policy
from cde.sim.logging_policy import simulate_logging
from cde.sim.semisynthetic import make_semisynthetic

# Randomization probability by design (T-002): Hillstrom arms are equal-sized; Criteo is 85/15.
P_RCT = {"hillstrom": 0.5, "criteo": 0.85, "synthetic": 0.5}
QINI_POINTS = 101
PROPENSITY_BINS = 20

Log = Callable[[str], None]


@dataclass(frozen=True)
class RunResult:
    metrics: pl.DataFrame
    qini: pl.DataFrame
    propensity: pl.DataFrame  # histogram of logged e(x) per (seed, mode, gamma)
    failed: bool


def load_dataset(cfg: ExperimentConfig, data_root: Path) -> pl.DataFrame:
    d = cfg.dataset
    if d.name == "hillstrom":
        path = d.path or data_root / "raw" / "hillstrom" / "hillstrom.csv"
        return load_hillstrom(path, d.treatment, d.outcome)
    if d.name == "criteo":
        return load_criteo(d.path or data_root / "processed" / "criteo.parquet", d.outcome)
    return make_synthetic(d.n_rows, seed=0).drop("mu0", "tau")


LOG_EVAL_FRAC = 0.5  # share of the logged rows held out from fitting, for OPE (D-013)


def make_learner(name: str, cfg: ExperimentConfig, seed: int) -> CateLearner:
    if name == "dr":
        return DRLearner(seed=seed, folds=cfg.crossfit_folds)
    learners: dict[str, type[CateLearner]] = {"s": SLearner, "t": TLearner, "x": XLearner}
    return learners[name](seed=seed)


def _estimate(
    name: str, logged: dict[str, np.ndarray], pi: np.ndarray, cfg: ExperimentConfig, seed: int
) -> OpeEstimate:
    t, y, e = logged["t"], logged["y"], logged["e"]
    kw: dict[str, Any] = {"clip": cfg.ope.clip, "n_boot": cfg.ope.bootstrap, "seed": seed}
    if name == "ips":
        return ips(t, y, e, pi, **kw)
    if name == "snips":
        return snips(t, y, e, pi, **kw)
    return dr(t, y, e, pi, logged["mu0"], logged["mu1"], **kw)


def run_experiment(cfg: ExperimentConfig, data_root: Path, log: Log = print) -> RunResult:
    base = load_dataset(cfg, data_root)
    balance = check_balance(base)
    worst = f"max |SMD| {balance.max_abs_smd:.4f} on {balance.worst_feature}"
    log(f"balance: {balance.status} ({worst})")
    if balance.status != "balanced":
        log("WARNING: randomization check failed; hold-out truth may be biased")
    rows: list[dict[str, Any]] = []
    qini_rows: list[dict[str, Any]] = []
    prop_rows: list[dict[str, Any]] = []
    failed = False
    p_rct = P_RCT[cfg.dataset.name]
    for seed in cfg.seeds:
        for mode in cfg.modes:
            data = base
            if mode == "semisynthetic":
                assert cfg.semisynthetic is not None  # guaranteed by config validation
                s = cfg.semisynthetic
                data = make_semisynthetic(
                    base, s.target_ate, s.tau_feature, seed, base_rate=s.base_rate
                )
            if cfg.split.pool_size is not None:
                pool, hold = split_pool(data, cfg.split.pool_size, seed)
            else:
                assert cfg.split.holdout_frac is not None
                pool, hold = split_fraction(data, cfg.split.holdout_frac, seed)
            cap = cfg.split.holdout_size
            if cap is not None and cap < hold.height:  # stratified subsample of the truth set
                hold, _ = split_pool(hold, cap, seed)
            for gamma in cfg.simulator.gammas:
                ctx = {"dataset": cfg.dataset.name, "mode": mode, "gamma": gamma, "seed": seed}
                sizes = f"pool {pool.height}, hold-out {hold.height}"
                log(f"seed={seed} mode={mode} gamma={gamma}: {sizes}")
                tables = (rows, qini_rows, prop_rows)
                failed |= _run_gamma(cfg, pool, hold, p_rct, ctx, tables, log)
    return RunResult(pl.DataFrame(rows), pl.DataFrame(qini_rows), pl.DataFrame(prop_rows), failed)


def _run_gamma(
    cfg: ExperimentConfig,
    pool: pl.DataFrame,
    hold: pl.DataFrame,
    p_rct: float,
    ctx: dict[str, Any],
    tables: tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]],
    log: Log,
) -> bool:
    rows, qini_rows, prop_rows = tables
    seed, sim = ctx["seed"], cfg.simulator
    clock = time.perf_counter()

    def lap(stage: str) -> None:
        nonlocal clock
        now = time.perf_counter()
        log(f"  {stage}: {now - clock:.1f} s")
        clock = now

    logged_df = simulate_logging(
        pool,
        p_rct,
        ctx["gamma"],
        sim.engagement,
        seed,
        eps=sim.eps,
        log1p=sim.log1p,
        min_rows=sim.min_rows,
    ).data
    # Learners fit on one half of the logs; OPE scores their policies on the other half, so
    # no learner is evaluated on rows it was trained on (D-013).
    fit_df, eval_df = split_fraction(logged_df, LOG_EVAL_FRAC, seed)
    features = feature_columns(pool)
    x_fit = fit_df.select(features).to_numpy()
    t_fit, y_fit = fit_df["t"].to_numpy(), fit_df["y"].to_numpy()
    x_l = eval_df.select(features).to_numpy()
    x_h = hold.select(features).to_numpy()
    logged = {c: eval_df[c].to_numpy() for c in ("t", "y", "e", "row_id")}
    lap(f"simulate logging ({len(logged_df)} rows: fit {fit_df.height}, OPE {eval_df.height})")
    logged["mu0"], logged["mu1"] = crossfit_outcomes(
        x_l, logged["t"], logged["y"], cfg.crossfit_folds, seed
    )
    lap("cross-fitted outcome model for DR")
    t_h, y_h, id_h = hold["t"].to_numpy(), hold["y"].to_numpy(), hold["row_id"].to_numpy()
    semi = "tau" in hold.columns
    nobody = np.zeros(len(id_h), dtype=np.int8)
    if semi:
        truth_nobody = exact_value(hold["mu0"].to_numpy(), hold["tau"].to_numpy(), nobody)
    else:
        truth_nobody = ht_value(t_h, y_h, nobody, p_rct).value
    counts, edges = np.histogram(logged_df["e"].to_numpy(), bins=PROPENSITY_BINS, range=(0, 1))
    for count, low, high in zip(counts, edges[:-1], edges[1:], strict=True):
        prop_rows.append(
            ctx | {"bin_low": float(low), "bin_high": float(high), "count": int(count)}
        )
    e = logged_df["e"].to_numpy()
    overlap = {
        "n_logged": len(e),
        "e_min": float(e.min()),
        "e_max": float(e.max()),
        "share_clipped": float(np.mean((e <= sim.eps) | (e >= 1 - sim.eps)))
        if ctx["gamma"] > 0
        else 0.0,
    }

    # Scores per policy, on the logs (for OPE) and on the hold-out (for truth).
    scores: dict[str, tuple[str, np.ndarray, np.ndarray] | Exception] = {}
    for name in cfg.learners:
        try:
            learner = make_learner(name, cfg, seed).fit(x_fit, t_fit, y_fit)
            lap(f"fit {name}")
            scores[name] = ("learner", learner.predict(x_l), learner.predict(x_h))
            lap(f"predict {name} on logs + hold-out")
        except Exception as exc:  # a failing learner must not stop the others (AC-10)
            log(f"FAILED learner {name} at {ctx}: {exc!r}")
            scores[name] = exc
    treated = t_fit == 1
    converters = make_classifier(seed).fit(x_fit[treated], y_fit[treated])
    scores["likely_converters"] = ("baseline", proba(converters, x_l), proba(converters, x_h))
    if semi:
        tau_l = eval_df["tau"].to_numpy()
        scores["oracle"] = ("baseline", tau_l, hold["tau"].to_numpy())

    lap("baselines")
    failed = False
    for policy_name, entry in [*scores.items(), ("random", None)]:
        if isinstance(entry, Exception):
            failed = True
            for budget in cfg.budgets:
                for failed_est in cfg.estimators:
                    rows.append(
                        ctx
                        | {
                            "policy": policy_name,
                            "policy_kind": "learner",
                            "budget": budget,
                            "estimator": failed_est,
                            "status": "failed",
                            "error": repr(entry),
                        }
                    )
            continue
        kind = "baseline" if entry is None else entry[0]
        for budget in cfg.budgets:
            if entry is None:
                pi_l = random_policy(logged["row_id"], budget, seed)
                pi_h = random_policy(id_h, budget, seed)
            else:
                pi_l = top_k_policy(entry[1], logged["row_id"], budget, seed=seed)
                pi_h = top_k_policy(entry[2], id_h, budget, seed=seed)
            if semi:
                v = exact_value(hold["mu0"].to_numpy(), hold["tau"].to_numpy(), pi_h)
                truth = (v, v, v)
            else:
                h = ht_value(t_h, y_h, pi_h, p_rct)
                truth = (h.value, h.low, h.high)
            for est_name in cfg.estimators:
                est = _estimate(est_name, logged, pi_l, cfg, seed)
                rows.append(
                    ctx
                    | overlap
                    | {
                        "policy": policy_name,
                        "policy_kind": kind,
                        "budget": budget,
                        "estimator": est_name,
                        "status": "ok",
                        "error": None,
                        "truth": truth[0],
                        "truth_low": truth[1],
                        "truth_high": truth[2],
                        "truth_nobody": truth_nobody,
                        "estimate": est.value,
                        "est_low": est.low,
                        "est_high": est.high,
                        "error_abs": abs(est.value - truth[0]),
                        "ess": est.ess,
                    }
                )
        if entry is not None:
            frac, q = qini_curve(entry[2], t_h, y_h, id_h, seed=seed)
            idx = np.linspace(0, len(frac) - 1, QINI_POINTS).round().astype(int)
            area = auuc(entry[2], t_h, y_h, id_h, seed=seed)
            for f, value in zip(frac[idx], q[idx], strict=True):
                qini_rows.append(
                    ctx
                    | {"policy": policy_name, "frac": float(f), "qini": float(value), "auuc": area}
                )
    lap("policies, truth, OPE and Qini")
    return failed
