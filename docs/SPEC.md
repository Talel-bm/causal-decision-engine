# SPEC: Causal decision engine ("Who should get the offer?")

<!-- Claude drafts this with /spec; the human approves it. Change it only through an explicit
     spec change, not in passing. The acceptance examples become the tests, so make them concrete. -->

Status: DRAFT v0.1 (2026-12-06). Source idea: `next-github-project-2026-12-05.txt`, sections 3 and 5.
Interview answers so far: v1 = core test bed; truth = semi-synthetic + real randomized hold-out;
data = Hillstrom + Criteo sample; Claude writes the estimators and you review every line;
Hillstrom = Womens email vs No email, primary outcome conversion; simulator = RCT rejection sampling;
interface = CLI + config + report; no fixed deadline.

## Problem
Banks and insurers decide who gets a retention or marketing offer using logs that a previous,
biased targeting policy produced. Causal models fit on those logs usually can't be checked,
because the counterfactual is never seen. So teams ship uplift models and offline policy
estimates with no idea how wrong they are, and they often fall back on "target the most likely
to convert", which wastes offers on people who would convert anyway.
Personal angle: you can't credibly claim causal inference or experimentation today. This project
gives you validated work you can describe honestly.

## Users and their top jobs
- **You (author and operator).** (1) Generate confounded logs of known strength from a real RCT.
  (2) Fit CATE learners and off-policy estimators on them. (3) Score each against ground truth.
  (4) Pick a budget-constrained policy and defend it.
- **Reader (interviewer or hiring manager).** Reads the README in about 5 minutes: the problem,
  the headline chart (estimator error vs confounding strength), policy value vs budget, and limits.
  They can reproduce the results with one command.

## Goals (v1)
1. A reproducible test bed: real RCT data → randomized hold-out (truth) + simulated biased logs
   (training/evaluation input) with a "confounding strength" knob and logging propensities known exactly.
2. A semi-synthetic mode: real covariates, simulated outcomes with a known per-unit effect τ(x).
3. CATE learners: S-, T- and X-learner (LightGBM base models) and a DR-learner with cross-fitting.
4. Off-policy estimators: IPS, SNIPS and DR, each with bootstrap confidence intervals and propensity clipping.
5. A budget-constrained targeting policy (top-k by predicted uplift) compared with a
   "likely converters" baseline, a "treat at random" baseline and an oracle (semi-synthetic only).
6. Evaluation: Qini/uplift curves, policy value vs budget, estimator error vs confounding strength,
   overlap diagnostics.
7. A CLI that runs one YAML config end to end and writes tables and figures. A README with the
   headline chart and an honest limits section.

## Non-goals (explicitly out of scope for v1)
- Neural CATE (TARNet/DragonNet), causal forest, DML/EconML references → v2.
- Sensitivity analysis for unobserved confounding → v2.
- Fairness/proxy analysis: **dropped**, not deferred, unless a dataset with protected attributes is
  added. Criteo features are anonymized (f0–f11) and Hillstrom has no protected attributes, so any
  "fairness" result would be invented.
- A deployed demo (Streamlit/HF Space) → v2.
- Multi-arm treatment (Hillstrom Mens arm) → v2. v1 is binary treatment only.
- Spend/revenue outcomes, offer costs and profit optimization (v1 value = incremental conversions; see D-6).
- Online learning, bandits, real-time serving, any API, auth, multiple users.
- Notebooks as the primary surface.

## Flows
**F1 Prepare data.** `cde data fetch <hillstrom|criteo>` downloads to a local cache, verifies the
checksum and writes a standard Parquet file. Criteo: `cde data sample criteo --n <rows> --seed <s>`
writes a deterministic sample.

**F2 Run an experiment.** `cde run configs/<name>.yaml`:
1. Load the standard dataset, choose the treatment/outcome columns and drop the other arms.
2. Randomization check (balance table).
3. Split, stratified by treatment: randomized hold-out H (truth) and pool P.
4. Mode `real`: from P, rejection-sample a logged dataset L(γ) for each confounding strength γ.
   Mode `semisynthetic`: replace outcomes with draws from the known τ(x) model, then do the same.
5. Split L(γ) 50/50 by arm (spec change 2026-12-11, D-013). Fit each CATE learner on the fit half. Build policies: top-k by predicted uplift, for each budget b.
6. For each policy: OPE estimates (IPS/SNIPS/DR) from the other half of L(γ), rows the learners never saw; truth from H (real) or exact (semi-synthetic).
7. Write `results/<run_id>/`: `config.yaml` (resolved), `metrics.parquet`, `figures/*.png`, `run.log`.

**F3 Build the report.** `cde report results/<run_id>` regenerates the README figures from the saved metrics, with no refitting.

## Acceptance criteria
<!-- All examples are (draft) until you confirm them. Numeric tolerances are proposals. -->

- **AC-1 Dataset loading.** Each dataset loads into one standard schema: `X_*` feature columns,
  `t` (0/1), `y` (0/1), `row_id`. The dataset must exist locally; if it doesn't, the command fails
  with a clear message.
  - Example (draft): Hillstrom with `treatment: womens`, `outcome: conversion` → ~42.7k rows
    (Womens + No email arms only), `t` share ≈ 0.50, no NaN in `t`/`y`.
  - Example: `cde data fetch criteo` → verified download, converted once to `data/processed/criteo.parquet` (13,979,592 rows).
    (The deterministic 1M sample moved to AC-3's pool split after D-003.)
  - Edge (draft): dataset file missing → exit code 2, message names `cde data fetch hillstrom`, no traceback.
  - Edge (draft): downloaded file checksum mismatch → file deleted from cache, exit code 2, "checksum mismatch".
  - Rule (from T-002): Criteo's `exposure` is post-treatment and is never a feature. Criteo `t` is assignment
    (intent-to-treat; only 3.6% of treated rows were exposed).
  - Verified by: unit (tiny fixture CSV in `tests/fixtures/`); integration marked `@data` (real files, not run in CI).

- **AC-2 Randomization check.** The run reports a balance table: the standardized mean difference
  (SMD) of every feature between arms, plus treatment share.
  - Example (draft): fixture with treatment assigned by a coin flip, 10k rows → all |SMD| < 0.1, status `balanced`.
  - Edge (draft): fixture where `t = 1` iff `X_0 > 0` → |SMD(X_0)| > 1, status `IMBALANCED`, run
    continues with a warning in `run.log` (it does not abort).
  - Verified by: unit.

- **AC-3 Hold-out split.** The data splits into disjoint hold-out H and pool P, stratified by `t`,
  with fraction `holdout_frac` (default 0.3). The split is fully determined by `seed`.
  Criteo (D-003): instead of a fraction, a stratified pool of `pool_size` rows (default 1,000,000) is drawn and
  **H = all remaining rows** (~13M).
  - Example (draft): 1,000 rows, 400 treated, `pool_size = 100` → |P| = 100 with 40 ± 1 treated, |H| = 900, H ∩ P = ∅.
  - Edge (draft): `pool_size` ≥ number of rows → config validation error.
  - Example (draft): 1,000 rows, 400 treated, frac 0.3 → |H| = 300, treated in H = 120 ± 1, H ∩ P = ∅.
  - Example (draft): same data + same seed twice → identical H.
  - Edge (draft): `holdout_frac = 0` or `1` → config validation error before any work.
  - Verified by: unit.

- **AC-4 Confounded logging simulator (rejection sampling).** Given pool P (randomized, with known
  RCT treatment probability p_rct) and strength γ ≥ 0, it returns logged data L(γ) and each row's
  logging propensity e(x) = P(T=1 | x) in L. The propensities are bounded in [ε, 1−ε].
  **The exact formula is a RED ZONE you design (D-3).** The ACs below test properties, not a formula.
  - Example (draft): γ = 0 → mean of e(x) over L equals the treated share of L (±0.01), and the
    naive difference in means on L is within the 95% CI of the RCT difference on P.
  - Example (draft): semi-synthetic fixture with a positive confounder, γ ∈ {0, 1, 2, 4} → the
    naive-estimate bias |naive − true ATE| increases monotonically with γ (averaged over 20 seeds).
  - Example (draft): IPS-weighted mean of `y` in L using the returned e(x) recovers the RCT treated
    mean on P within its 95% CI (this checks that the reported propensities are the true ones).
  - Edge (draft): γ large enough that e(x) would leave [ε, 1−ε] → clipped to the bounds, and the
    count of clipped rows is reported in `run.log`.
  - Edge (draft): γ that keeps fewer than `min_rows` (default 1,000) rows → run aborts with a "too few rows" error naming γ.
  - Verified by: unit (property tests on synthetic data where the truth is known).

- **AC-5 Semi-synthetic outcomes.** With real covariates X, it draws `y` from a known model with a
  known per-unit effect τ(x), and exposes τ(x) for every row. **The τ(x) and baseline design is a RED ZONE (D-4).**
  - Example (draft): fixed seed → identical `y` and τ across runs.
  - Example (draft): mean of τ over the data ≈ the configured `target_ate` (±0.002); base rate ≈ `target_base_rate` (±0.002).
  - Edge (draft): configured τ that would push P(y=1) outside [0,1] for some x → validation error before sampling.
  - Verified by: unit.

- **AC-6 Ground-truth policy value.** For a policy π (0/1 per row, or a top-k rule), truth is:
  - real mode: V̂(π) on H with known p_rct (Horvitz–Thompson), plus a 95% CI. **Spec change (T-009):** normal
    approximation instead of bootstrap. V̂ is a mean of independent terms, and bootstrapping the 13M-row Criteo hold-out
    for ~500 policies is not feasible on 2 cores. Coverage is tested (92–98% over 300 seeds);
  - semi-synthetic mode: exact V(π) = mean of E[y | x, π(x)] from the known model, with no CI.
  - Example (draft): fixture where H has 4 rows, p_rct = 0.5, (t,y) = (1,1),(1,0),(0,1),(0,0), π = treat
    all → V̂ = (1/4)·(1/0.5 + 0) = 0.5.
  - Example (draft): π = treat nobody on the same fixture → V̂ = (1/4)·(0 + 1/0.5) = 0.5.
  - Edge (draft): π treats nobody on a hold-out where no control row has y = 1 → V̂ = 0 (not NaN).
  - Verified by: unit.

- **AC-7 CATE learners.** S, T, X and DR learners share the interface `fit(X, t, y) → self`,
  `predict(X) → τ̂ (n,)`. The DR-learner uses K-fold cross-fitting (default K = 5): the nuisance
  models that produce a row's pseudo-outcome are never trained on that row.
  - Example (draft): semi-synthetic, 20k rows, constant τ = 0.05, no confounding → mean τ̂ within ±0.01 for every learner.
  - Example (draft): semi-synthetic, heterogeneous τ(x) = 0.1·1[X_0 > 0] → T/X/DR rank the top decile
    by τ̂ with ≥ 80% of its rows having X_0 > 0.
  - Example (draft): cross-fitting leak test → for each row, the IDs of the nuisance models used for
    its pseudo-outcome do not include its own fold (checked via an exposed fold assignment).
  - Edge (draft): a training fold has zero treated rows → `ValueError` naming the fold and arm.
  - Edge (draft): `predict` before `fit` → `NotFittedError`.
  - Verified by: unit.

- **AC-8 Off-policy estimators.** IPS, SNIPS and DR estimate V(π) from logged (x, t, y, e(x)) and
  return the estimate, a 95% bootstrap CI and the effective sample size. Propensities are clipped to `[clip, 1−clip]`.
  - Example (draft): 4 logged rows (t,y,e) = (1,1,0.5),(1,0,0.5),(0,1,0.5),(0,0,0.5), π = treat all →
    IPS = (1/4)·(1/0.5) = 0.5; SNIPS = 1/(1/0.5 + 1/0.5) · (1/0.5) = 0.5.
  - Example (draft): same rows but e = 0.8 for the treated rows, π = treat all → IPS = (1/4)·(1/0.8) =
    0.3125; SNIPS = (1/0.8)/(2/0.8) = 0.5.
  - Example (draft): DR with a perfect outcome model μ(x,a) = E[y|x,a] → estimate = mean of μ(x, π(x)) regardless of e.
  - Example (draft): 10k synthetic rows, known logging policy, 200 seeds → the 95% CI covers the true V(π) in 90–98% of seeds for each estimator.
  - Edge (draft): any e(x) ≤ 0 or ≥ 1 before clipping → `ValueError` ("propensity out of (0,1)").
  - Edge (draft): π selects only actions that never appear in the logs → IPS = 0 and SNIPS = NaN with a
    warning "no support", never a ZeroDivisionError.
  - Verified by: unit.

- **AC-9 Budget-constrained policy.** Given scores s(x) and budget fraction b ∈ [0,1], it treats the
  ⌊b·n⌋ rows with the highest scores. Ties are broken in a seeded pseudo-random order keyed on `row_id`, so the result is deterministic for a seed and independent of file order (spec change 2026-12-10, D-012; was: by `row_id`).
  Baselines: rank by P̂(y=1 | x, t=1) ("likely converters"), treat a random b·n rows, and the oracle (rank by true τ, semi-synthetic only).
  - Example (draft): s = [0.3, 0.1, 0.2, 0.4], b = 0.5 → treat rows {0, 3}.
  - Example (draft): s = [0.2, 0.2, 0.2, 0.1], row_id = [7, 3, 5, 1], b = 0.5 → treat 2 of row_ids {7, 3, 5}, never 1; the same 2 for the same seed.
  - Edge (draft): all scores tied on a file sorted by treatment → the treated row_ids are spread over the whole file, not the first ⌊b·n⌋.
  - Edge (draft): b = 0 → treat nobody; b = 1 → treat everyone; b = 0.33 with n = 4 → treat 1 row.
  - Edge (draft): b < 0 or b > 1 → config validation error.
  - Verified by: unit.

- **AC-10 Evaluation outputs.** For each (dataset, mode, γ, learner, budget, estimator) the run writes one row to `metrics.parquet`:
  truth value, OPE estimate, CI, error, ESS and overlap stats (min/max e(x), share clipped).
  Figures: (a) OPE |error| vs γ per estimator (headline); (b) policy value vs budget per learner and
  baseline, with oracle; (c) Qini curves on H; (d) propensity histogram per γ.
  - Example (draft): config with 2 γ × 4 learners × 3 budgets × 3 estimators → 72 metric rows, 4 figure files.
  - Example (draft): Qini curve on a fixture where a perfect ranking is known → AUUC(perfect) > AUUC(random) and AUUC(random) ≈ 0 (±0.01).
  - Edge (draft): a learner fails to fit → its rows are written with `status = "failed"` and the error
    text, the other learners still finish, and the CLI exits 1 at the end.
  - Verified by: unit (metrics/Qini) + integration (tiny config end to end on fixtures).

- **AC-11 CLI and reproducibility.** `cde run <config>` validates the config, writes
  `results/<run_id>/` and never overwrites an existing run directory. The same config, seed and
  machine give identical `metrics.parquet`.
  - Example (draft): `cde run configs/smoke.yaml` on fixtures twice → byte-identical metric values (run_ids differ).
  - Example (draft): `cde report results/<run_id>` → regenerates figures without refitting (no LightGBM fit in the log).
  - Edge (draft): unknown config key `gama:` → exit 2, error names the key and suggests `gamma`.
  - Edge (draft): an output dir that already exists → exit 2, nothing is written.
  - Verified by: integration (subprocess on fixture data).

- **AC-12 Performance budget.** The v1 headline experiment finishes in ≤ 60 min on your laptop:
  Hillstrom's full grid (5 γ, 5 seeds) plus Criteo per D-011 (200k pool, 1M-row hold-out, γ ∈ {0, 1, 4}, 3 seeds),
  all learners, budgets and both modes (spec change 2026-12-10/11; the overnight full grid of D-009 was stopped by low memory).
  Measured 2026-12-11: 46.7 min. The smoke config finishes in ≤ 60 s in CI.
  - Example (draft): `cde run configs/smoke.yaml` in CI → wall time < 60 s.
  - Edge (draft): if the full run exceeds 60 min → recorded as a finding with a timing breakdown per stage, and seeds or sample size are reduced via D-7.
  - Verified by: manual (timed run, number in PROGRESS.md) + CI timing on smoke.

- **AC-13 README report.** The README contains: the problem, the method (simulator diagram), the
  headline figure, policy value vs budget, a table of estimator error vs γ with CIs, limits
  (including the noise of the real-mode truth), and the command to reproduce. Every number is copied
  from a committed `metrics.parquet` run id.
  - Example (draft): each number in the README cites a run id that exists in `results/` (or in a release asset).
  - Edge (draft): if the real-mode truth CIs overlap for all learners, the README says so explicitly and does not rank them.
  - Verified by: manual review checklist.

## Constraints
- **Stack (proposed, each dependency needs your approval):** Python 3.12, uv, LightGBM,
  scikit-learn, numpy, a dataframe library (D-2), PyYAML or pydantic for config, matplotlib, pytest, ruff, a type checker.
  No EconML/PyTorch in v1.
- **Hardware:** your laptop CPU only. RAM assumed to be 16 GB (unconfirmed).
- **CI:** GitHub Actions `ubuntu-latest`, 30 min timeout. **CI never downloads datasets**: it runs on committed
  synthetic fixtures (< 1 MB). The real-data tests are marked and run locally.
- **CI diff budget:** 600 changed lines per PR (from `ci.yml`), which matches tasks of ≤ ~300 non-test lines.
- **Data licences:** Criteo Uplift is (as far as I know) CC BY-NC-SA 4.0: non-commercial use with attribution in
  the README. Hillstrom's licence is unclear (MineThatData blog). Check both before publishing. Raw data is never committed (`data/` is gitignored).
- **Deadline:** none fixed. Proposed milestones in Open questions.
- **Determinism:** fixed seeds everywhere. LightGBM with `deterministic=True` and a fixed `num_threads` where it matters for AC-11.

## Red zones
- **R1 Confounded logging simulator (AC-4).** A novel algorithm, and every result depends on it. You design the
  propensity formula, the features driving it, γ's scale and ε. If it's wrong, every score is meaningless.
- **R2 Semi-synthetic outcome model (AC-5).** A novel algorithm. The τ(x) shape decides which learner "wins".
  A τ designed to suit tree models is the classic way to fool yourself.
- **R3 Cross-fitting in the DR-learner and DR OPE (AC-7, AC-8).** Leakage gives over-optimistic estimates
  silently. Claude writes it (your choice), but treat it as amber+: read every line and the leak test.
- **R4 Performance limit (AC-12).** 1M+ rows × K folds × learners × γ × seeds. Measure; don't guess.
- Not applicable: auth, crypto, payments, concurrency, migrations, data deletion (the only deletion is a cache file on checksum failure).

## Decisions needed
<!-- Claude does not choose. You decide and record each one in DECISIONS.md. -->
Decided 2026-12-06: D-1 → DECISIONS D-001 (uv); D-2 → D-002 (polars + numpy); D-5 and D-7 → D-003 (Criteo from
Criteo's HF account, truth on all remaining rows; D-7 option A no longer exists, the official link returns 404).
Open question 1 → D-004 (Womens + conversion, Hillstrom = sanity check). D-3 → D-006, D-4 → D-007, D-6 and D-8 → D-008. Dependencies → D-005. All v1 decisions are made.

**D-1 Environment and package manager.** Cost to reverse: low (half a day).
- A: uv + `pyproject.toml` + `uv.lock`. Fast, lockfile, used in your notes. Drawback: a newer tool, and the CI step needs `astral-sh/setup-uv`.
- B: pip + venv + `requirements.txt` (pip-tools). Universal. Drawback: no first-class lock, slower installs.
- C: Poetry. Mature lock. Drawback: slower and heavier; mixed experience on Windows.
- Read: https://docs.astral.sh/uv/guides/projects/

**D-2 Dataframe layer.** Cost to reverse: medium (it touches every module).
- A: pandas. sklearn/LightGBM-native, everyone knows it. Drawback: memory and speed at 3M+ rows.
- B: polars for I/O and transforms, numpy arrays into the models. Fast and lazy. Drawback: conversion at the model boundary.
- C: DuckDB for sampling and SQL, then numpy. Great for the Criteo sample. Drawback: another paradigm for small data.
- Read: https://docs.pola.rs/user-guide/migration/pandas/

**D-3 Simulator propensity design (RED ZONE R1).** Cost to reverse: high (it invalidates all results).
- A: logistic: e(x) = clip(σ(γ·z(x)), ε, 1−ε), with z = a standardized "engagement" score built from chosen
  real features (e.g. Hillstrom `recency`, `history`). Interpretable bank story. Drawback: overlap collapses quickly as γ grows.
- B: the same, but z is a random projection of all features. Domain-neutral and works on anonymized Criteo. Drawback: no business story.
- C: z = a model's prediction of the outcome (the "send to likely converters" logging policy). The most realistic
  confounding. Drawback: it uses outcome information to build the propensity, so it must be fit on a separate slice to avoid leakage.
- Also decide: ε (e.g. 0.01 or 0.05), the γ grid, and how the RCT's own p_rct (Criteo ≈ 0.85) enters the acceptance probability.
- Read: Gentzel, Pruthi, Jensen, "How and Why to Use Experimental Data to Evaluate Methods for Observational Causal Inference", ICML 2021 (PMLR 139).

**D-4 Semi-synthetic τ(x) design (RED ZONE R2).** Cost to reverse: medium (rerun).
- A: baseline = a model fit on real control rows; τ(x) = a hand-specified function of 1–2 features. Realistic base rates and a known, simple τ. Drawback: simple τ suits tree learners.
- B: τ(x) = the real T-learner estimate on full RCT data, smoothed (a "plausible" τ). Drawback: circular, because a learner shaped the truth.
- C: several τ families (constant, step, smooth, sparse-interaction) and report all of them. The most honest. Drawback: more runs and figures.
- Read: Dorie et al., "Automated versus do-it-yourself methods for causal inference: Lessons learned from a data analysis competition", Statistical Science 2019.

**D-5 Real-mode truth and noise handling.** Cost to reverse: low.
- A: one 30% hold-out, HT estimate with bootstrap CI. Simple. Drawback: very noisy for Hillstrom conversion.
- B: repeated random splits (e.g. 5 seeds) and report the mean ± spread. Better separation. Drawback: 5× compute.
- C: B, and on Hillstrom also report `visit` as a secondary outcome, which has a stronger signal. Drawback: more results to explain.
- Read: https://matheusfacure.github.io/python-causality-handbook/ (chapters on uplift evaluation / policy value).

**D-6 What "value" and "budget" mean.** Cost to reverse: low.
- A: budget = fraction of the population; value = incremental conversions per 1,000 customers vs treat-nobody. Simple. Drawback: ignores offer cost.
- B: budget = absolute offer count; value = the same. Matches "we have B offers". Drawback: not comparable across datasets.
- C: net value = conversions × margin − offers × cost (configurable). The bank story. Drawback: made-up margins.
- Read: Radcliffe & Surry, "Real-World Uplift Modelling with Significance-Based Uplift Trees" (2011) — Qini definition.

**D-7 Criteo source and sample size.** Cost to reverse: low.
- A: the official Criteo AI Lab download, v2.1, 1M-row sample for the full run. Drawback: about a 300 MB download; the URL may change.
- B: 3M-row sample. More statistical power on a 0.3% conversion rate. Drawback: may break AC-12's 60 min.
- C: a mirror (e.g. Hugging Face / scikit-uplift loader). Convenient. Drawback: third-party integrity, so a pinned checksum is mandatory.
- Read: https://ailab.criteo.com/criteo-uplift-prediction-dataset/

**D-8 Qini/uplift metrics: own code vs library.** Cost to reverse: low.
- A: implement Qini/AUUC yourself (~50 lines, tested on known-answer fixtures). Drawback: easy to get the normalization subtly wrong.
- B: scikit-uplift (`sklift.metrics`). Drawback: a new dependency (download stats and maintenance not checked yet), and it brings its own conventions.
- Read: https://www.uplift-modeling.com/en/latest/api/metrics/index.html

## Open questions
1. Hillstrom Womens vs None on **conversion** has an effect of roughly +0.3 pt (about 0.57% → 0.88%, from memory;
   T-002 will verify). The real-mode truth likely can't separate learners on Hillstrom. Do you accept that
   Hillstrom is a "noisy sanity check" in v1 and that real-mode conclusions come from Criteo + semi-synthetic? Or switch to Mens, or add `visit` (D-5 C)?
2. The "likely converters" baseline ranks by P̂(y=1 | x, t=1). Should it be P̂(y=1 | x) on all rows instead (closer to what a bank's response model does)?
3. No deadline: OK to plan around three milestones? M1 test bed (AC-1..6), M2 learners + OPE (AC-7..9), M3 evaluation + report (AC-10..13).
4. Laptop RAM and cores? This sets the Criteo sample size (D-7) and AC-12.
5. Should the results of the committed headline run live in the repo (small parquet) or in a GitHub release asset?
