# TASKS

<!-- Claude drafts this (/spec, then "tasks"). The human orders and approves it.
     Claude changes only the status, through the skills. The human changes scope and order.
     Size: one fresh session, no compaction, non-test diff of about 300 lines or less.
     Status: [todo] [in-progress] [review] [done] [blocked]
     Risk: green (Claude implements) | amber (plan mode, you read every line) | red (you design / write the core) -->

Draft 2026-12-06 from docs/SPEC.md v0.1. "Needs" lists the decisions (D-n) and dependency approvals a task waits on.
Milestones (proposed, SPEC Open question 3): M1 = T-001..T-009 · M2 = T-010..T-015 · M3 = T-016..T-021.

## T-001 Walking skeleton [review]
Goal: thinnest end-to-end path: uv project, `cde --version` CLI, one unit test, one integration test (CLI subprocess), ruff, mypy, the check command, CI green.
Covers: infra · Files: pyproject.toml, uv.lock, .python-version, src/cde/{__init__,cli,__main__}.py, tests/{test_version,test_cli_integration}.py, .claude/gates.json, .github/workflows/ci.yml, AGENTS.md, .gitignore · Depends: D-1 (uv), approval of pytest/ruff/mypy · Check: `uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest -q` passes locally; CI `check` job green · Risk: green · Plan: docs/plans/T-001-walking-skeleton.md

## T-002 SPIKE: verify the datasets (timebox 2 h) [review]
Goal: download Hillstrom and Criteo v2.1 by hand; measure row counts, arm shares and outcome rates per arm; record SHA-256, sizes and licence terms; time a 1M-row sample. Ends in: answers to SPEC Open question 1 and inputs for D-5/D-7. No product code.
Covers: SPEC Open questions 1 and 4, D-5, D-7 · Files: docs/plans/T-002-datasets-findings.md · Depends: - · Check: findings doc with a measured number for each item · Risk: green

## T-003 Standard schema + Hillstrom loader [review]
Goal: load a local Hillstrom file into the standard schema (`X_*`, `t`, `y`, `row_id`), select arms/outcome, clear error if the file is missing.
Covers: AC-1 (loading, missing-file edge) · Files: src/cde/data/{schema,hillstrom}.py, tests/fixtures/hillstrom_tiny.csv, tests/data/test_hillstrom.py · Depends: T-001, T-002, D-2 + dataframe dep approval · Check: `pytest tests/data` · Risk: green

## T-004 Fetch with checksum + Criteo Parquet [review]
Goal: `cde data fetch` (cache, SHA-256 verify, delete on mismatch) and `cde data sample criteo --n --seed` (deterministic).
Covers: AC-1 (checksum edge, Criteo sample example) · Files: src/cde/data/{fetch,criteo}.py, src/cde/cli.py, tests/data/test_fetch.py, tests/data/test_criteo.py · Depends: T-003, D-7 · Check: `pytest tests/data` (network mocked; real download marked `@data`) · Risk: green

## T-005 Balance check + hold-out split [review]
Goal: SMD balance table with a `balanced`/`IMBALANCED` status; stratified, seeded, disjoint split.
Covers: AC-2, AC-3 · Files: src/cde/design/{balance,split}.py, tests/design/test_balance.py, tests/design/test_split.py · Depends: T-003 · Check: `pytest tests/design` · Risk: green

## T-006 Config schema + validation [review]
Goal: typed experiment config, validated before any work (unknown key + suggestion, bounds on holdout_frac/budget/γ).
Covers: AC-3 edge, AC-9 edge, AC-11 edge (unknown key) · Files: src/cde/config.py, configs/smoke.yaml, tests/test_config.py · Depends: T-001, config lib approval (PyYAML/pydantic, or stdlib TOML: needs a spec change) · Check: `pytest tests/test_config.py` · Risk: green

## T-007 Confounded logging simulator [review]
Goal: rejection-sample L(γ) from pool P with known e(x), clipping report, min_rows abort. YOU design the formula (D-3); Claude writes the property tests first, then implements your design.
Covers: AC-4 · Files: src/cde/sim/logging_policy.py, tests/sim/test_logging_policy.py · Depends: T-005, D-3 · Check: `pytest tests/sim` (property tests over 20 seeds) · Risk: red (R1)

## T-008 Semi-synthetic outcome generator [review]
Goal: real X, known τ(x) and baseline, seeded draws, validation of P(y) bounds. YOU design τ (D-4).
Covers: AC-5 · Files: src/cde/sim/semisynthetic.py, tests/sim/test_semisynthetic.py · Depends: T-003, D-4 · Check: `pytest tests/sim` · Risk: red (R2)

## T-009 Ground-truth policy value [review]
Goal: Horvitz–Thompson V̂(π) on the hold-out with bootstrap CI (real mode); exact V(π) (semi-synthetic mode).
Covers: AC-6 · Files: src/cde/eval/truth.py, tests/eval/test_truth.py · Depends: T-005, T-008 · Check: `pytest tests/eval/test_truth.py` · Risk: amber

## T-010 Budget policy + baselines [review]
Goal: top-⌊b·n⌋ by score with row_id tie-break; random, likely-converter and oracle baselines.
Covers: AC-9 · Files: src/cde/policy/budget.py, tests/policy/test_budget.py · Depends: T-001 · Check: `pytest tests/policy` · Risk: green

## T-011 CATE interface + S- and T-learners [review]
Goal: shared `fit/predict` interface, NotFittedError; S and T learners on LightGBM.
Covers: AC-7 (S/T examples, predict-before-fit edge) · Files: src/cde/cate/{base,meta}.py, tests/cate/test_st_learners.py · Depends: T-008, LightGBM + scikit-learn approval · Check: `pytest tests/cate` · Risk: amber

## T-012 X-learner + DR-learner with cross-fitting [review]
Goal: X-learner; DR-learner with K-fold cross-fitting, exposed fold assignment, empty-arm fold error.
Covers: AC-7 (heterogeneity example, leak test, empty-fold edge) · Files: src/cde/cate/{xlearner,drlearner,crossfit}.py, tests/cate/test_x_dr_learners.py · Depends: T-011 · Check: `pytest tests/cate` · Risk: amber (R3: read every line)

## T-013 IPS + SNIPS with bootstrap CI and clipping [review]
Goal: IPS/SNIPS estimates, 95% bootstrap CI, ESS, propensity validation and clipping, "no support" handling.
Covers: AC-8 (IPS/SNIPS examples, out-of-range and no-support edges) · Files: src/cde/ope/{ips,bootstrap}.py, tests/ope/test_ips.py · Depends: T-001 · Check: `pytest tests/ope` · Risk: amber

## T-014 DR off-policy estimator + coverage test [review]
Goal: DR estimator (cross-fitted outcome model); coverage test over 200 seeds (marked slow if > 10 s).
Covers: AC-8 (DR example, CI coverage example) · Files: src/cde/ope/dr.py, tests/ope/test_dr.py, tests/ope/test_coverage.py · Depends: T-012, T-013 · Check: `pytest tests/ope` · Risk: amber (R3)

## T-015 Qini / AUUC [review]
Goal: Qini curve and AUUC on the randomized hold-out (own code or sklift, per D-8).
Covers: AC-10 (Qini example) · Files: src/cde/eval/qini.py, tests/eval/test_qini.py · Depends: T-005, D-8 · Check: `pytest tests/eval/test_qini.py` · Risk: amber

## T-016 Experiment runner + metrics table [review]
Goal: run the config grid (dataset × mode × γ × learner × budget × estimator) and write one metrics row per cell, failed-learner rows, exit 1 on failure.
Covers: AC-10 (row count example, failed-learner edge) · Files: src/cde/run/{runner,metrics}.py, tests/run/test_runner.py · Depends: T-006, T-007, T-009..T-015 · Check: `pytest tests/run` · Risk: amber

## T-017 `cde run` CLI, run directory, determinism [review]
Goal: `cde run <config>` writes `results/<run_id>/` (resolved config, metrics, log), refuses to overwrite, same seed gives identical metrics; smoke config in CI under 60 s.
Covers: AC-11 (run, no-overwrite, determinism), AC-12 (smoke timing) · Files: src/cde/cli.py, src/cde/run/rundir.py, tests/test_cli_run.py, .claude/gates.json (add the smoke run to "ci") · Depends: T-016 · Check: `pytest tests/test_cli_run.py` + CI timing · Risk: green

## T-018 Figures + `cde report` [review]
Goal: the 4 figures from metrics.parquet; `cde report` regenerates them without refitting.
Covers: AC-10 (figures), AC-11 (report example) · Files: src/cde/report/figures.py, src/cde/cli.py, tests/report/test_figures.py · Depends: T-017, matplotlib approval · Check: `pytest tests/report` (files exist, no fit in the log) · Risk: green

## T-019 Full-run timing (measurement) [review]
Input from T-012 (2026-12-06, 2 cores, 430k rows): fit S 3.6 s · T 3.5 s · X 11.8 s · DR 38.3 s; predict(430k) S 4.9 s · T 5.1 s · X 8.5 s · DR 2.3 s.
Extrapolated: predicting on the 13M Criteo hold-out costs ~10 min per (γ, seed), so ~4 h for 5 γ × 5 seeds, far over AC-12's 60 min. Options are needed (you decide).
Measured 2026-12-06 (docs/plans/T-019-timing-findings.md): Hillstrom full grid 9.7 min; Criteo 1,243-1,526 s per cell, so the 50-cell grid extrapolates to ~19 h. Decided: keep the full grid as an overnight run (D-009, AC-12 changed).
Goal: run the full v1 config on your laptop and record the wall time per stage; if it is over 60 min, propose a sample or seed reduction (D-7).
Covers: AC-12 (full run) · Files: configs/full.yaml, docs/PROGRESS.md · Depends: T-017 · Check: manual: timed run, numbers recorded · Risk: amber (R4)

## T-020 Headline run + results storage [review]
Final headline runs (after D-012, D-013), measured 2026-12-11: hillstrom-full 395 s + criteo-short 2,407 s = 2,802 s (46.7 min) ≤ AC-12's 60 min.
Storage: in the repo (D-010). The 2026-12-06 full Criteo run was stopped by low memory in cell 13/50; replaced by configs/criteo_short.yaml (D-011), started 2026-12-10. First result: 3,157 s, but ties were broken by row_id on Criteo's sorted file (D-012); fixed. Then the Hillstrom rerun showed OPE CI coverage of 2-22 % for learner policies: OPE used the learners' training rows (D-013); fixed, and both headline runs rerun again.
Goal: produce the committed headline run (small parquet in the repo or a release asset, per SPEC Open question 5).
Covers: AC-13 (run id that exists) · Files: results/<run_id>/ or a release note · Depends: T-018, T-019 · Check: manual: the run id resolves · Risk: green

## T-021 README report [review]
Goal: the problem, method diagram, headline figure, policy value vs budget, error table with CIs, limits, reproduce command.
Covers: AC-13 · Files: README.md · Depends: T-020 · Check: manual review checklist in SPEC AC-13 · Risk: green (you edit the prose)

## Coverage
- Every AC (AC-1..AC-13) is covered by at least one task.
- Verified only manually: AC-12 (full-run part, T-019) and AC-13 (T-021).
- No task yet for: a CI job running the `@data`-marked real-data tests (out of scope by the "CI never downloads datasets" constraint).
