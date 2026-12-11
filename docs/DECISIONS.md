# DECISIONS (architecture decision log)

<!-- Human-owned. Claude may draft the options; YOU write the Decision and Consequences in your own words.
     Never edit an accepted entry. If a decision changes, add a new entry that supersedes the old one.
     If you can enforce a decision mechanically (lint rule, import boundary, type), do that too:
     this file is advice to Claude, the same as CLAUDE.md. -->

## D-000 <title>  (template)
- Date: YYYY-MM-DD · Status: proposed | accepted | superseded by D-NNN
- Context: <forces, constraints, relevant AC ids>
- Options: <A: ... (pros/cons, cost to reverse)>; <B: ...>
- Decision: <what you chose, in your own words>
- Consequences: <what becomes easier or harder; what would make us revisit this>

<!-- Entries below were recorded by Claude on 2026-12-06 from your in-session answers.
     "Decision" quotes the option you picked; "Consequences" is yours to write in your own words. -->

## D-001 Environment: uv + Python 3.12 (SPEC D-1)
- Date: 2026-12-06 · Status: accepted
- Context: walking skeleton T-001; uv 0.13.9 and CPython 3.12.16 already installed.
- Options: A uv; B pip + venv; C Poetry (see SPEC D-1).
- Decision: A, uv with Python pinned to 3.12; dev tools pytest, ruff, mypy (approved with the T-001 plan).
- Consequences: <you write>

## D-002 Dataframe layer: polars + numpy (SPEC D-2)
- Date: 2026-12-06 · Status: accepted
- Context: Criteo is 14M rows (311 MB gzip); models need numpy arrays. Stats at decision time: numpy 282M/wk (2006), polars 20M/wk (2021).
- Options: polars + numpy; pandas + pyarrow + numpy; duckdb + numpy.
- Decision: polars for I/O and transforms, numpy at the model boundary.
- Consequences: <you write>

## D-003 Criteo source and real-mode truth (SPEC D-5, D-7)
- Date: 2026-12-06 · Status: accepted
- Context: T-002 found the official link dead (HTTP 404, storage host NXDOMAIN). Criteo's own HF copy matches its published SHA-256.
  On a 30% hold-out of a 1M sample, the conversion MDE (0.066 pt) is close to the ATE (0.115 pt).
- Options: HF + fit on a 1M pool / truth on all ~13M remaining rows; HF + 30% of 1M; HF + 30% of 3M.
- Decision: HF source (sha256 2716e1bf…f616dc), fit on a sampled pool, real-mode truth on all remaining rows.
- Consequences: <you write>

## D-004 Hillstrom treatment and outcome (SPEC Open question 1)
- Date: 2026-12-06 · Status: accepted
- Context: Womens vs None conversion, ATE +0.31 pt, 30% hold-out MDE 0.42 pt (T-002).
- Options: switch to visit; keep conversion as a sanity check; Mens + conversion.
- Decision: Womens E-Mail vs No E-Mail, outcome conversion; Hillstrom is a noisy sanity check, real-mode conclusions come from Criteo + semi-synthetic.
- Consequences: <you write>

## D-005 Remaining v1 runtime dependencies
- Date: 2026-12-06 · Status: accepted
- Context: CATE base models, cross-fitting, figures, YAML configs. Stats at decision time: lightgbm 6.1M/wk (2017), scikit-learn 58M/wk (2011), matplotlib 50M/wk (2006), pyyaml 347M/wk (2011).
- Options: these four; + pydantic; or TOML (stdlib) instead of pyyaml.
- Decision: lightgbm, scikit-learn, matplotlib, pyyaml. Config validation is hand-written (no pydantic).
- Consequences: <you write>

## D-006 Simulator propensity (SPEC D-3, RED ZONE R1)
- Date: 2026-12-06 · Status: accepted (mechanism); parameters proposed by Claude, see docs/plans/T-007-simulator.md
- Decision: option A, an engagement score: e(x) = clip(σ(a + γ·z(x)), ε, 1−ε) with z = standardized engagement score; RCT rejection sampling.
- Consequences: <you write>

## D-007 Semi-synthetic outcomes (SPEC D-4, RED ZONE R2)
- Date: 2026-12-06 · Status: accepted (mechanism); parameters proposed by Claude, see docs/plans/T-008-semisynthetic.md
- Decision: option A, μ0 = logistic model fit on real control rows; τ(x) = a simple step function of 1–2 features scaled to a target ATE.
- Consequences: <you write>

## D-008 Value, budget, Qini (SPEC D-6, D-8)
- Date: 2026-12-06 · Status: accepted
- Decision: budget = fraction of the population; value = incremental conversions per 1,000 customers vs treat-nobody; Qini/AUUC implemented in this repo (no sklift).
- Consequences: <you write>

## D-009 Performance budget for the full run (AC-12, R4)
- Date: 2026-12-06 · Status: accepted
- Context: measured in T-019 (docs/plans/T-019-timing-findings.md): Hillstrom full grid 9.7 min; Criteo 1,243-1,526 s per cell, mostly scoring the 13M-row hold-out, so the 50-cell grid extrapolates to ~19 h on the 2-core laptop.
- Options: shrink Criteo to fit 60 min (200k pool, 1M hold-out, 18 cells; ~3.6× wider real-mode truth CI); keep the full grid as an overnight run (~19 h); middle ground with a 2M hold-out (~6 h).
- Decision: keep the full v1 grid unchanged (1M pool, full hold-out, 5 seeds, 5 γ, both modes); AC-12's budget becomes an overnight run (~19 h measured/extrapolated). The smoke config's ≤ 60 s CI budget is unchanged.
- Consequences: <you write>

## D-010 Where the headline run's results live (SPEC open question 5)
- Date: 2026-12-06 · Status: accepted
- Options: commit results/<run_id>/ to the repo; or attach a zip to a GitHub release.
- Decision: commit the headline runs (results/hillstrom-full/, results/criteo-full/: config, metrics, qini, propensity, run.log, figures) to the repo. Other runs stay ignored.
- Consequences: <you write>

## D-011 Shorter Criteo headline run (supersedes D-009 for the headline run)
- Date: 2026-12-10 · Status: accepted
- Context: the D-009 overnight run (configs/criteo_full.yaml) was stopped in cell 13 of 50 after ~4.5 h because the machine ran critically low on memory; nothing was saved (results are written at the end).
- Decision: the headline Criteo run is configs/criteo_short.yaml: 200k pool, a stratified random 1M-row truth hold-out (new optional `split.holdout_size`), seeds 0-2, γ {0, 1, 4}, both modes. configs/criteo_full.yaml stays for anyone with a bigger machine. Hillstrom keeps its full grid.
- Consequences: <you write>

## D-012 Tie-breaking in rankings (AC-9, AC-10)
- Date: 2026-12-10 · Status: accepted
- Context: Criteo's file is sorted: its first ~35 % of rows are all treated and convert ~3× more often. Breaking score ties by `row_id` made tied blocks (DR-learner, X-learner, likely converters) pick treated, high-converting rows, so the policy depended on treatment, the true values were inflated and the Qini curves bent. Hillstrom's file order is random.
- Options: seeded random tie order keyed on row_id; shuffle Criteo's row_id once at prepare time; split tie blocks fractionally.
- Decision: seeded random tie order (splitmix64 hash of row_id and the run seed), in both top-k policies and Qini curves. The first criteo-short and hillstrom-full results were discarded and rerun.
- Consequences: <you write>

## D-013 Out-of-sample OPE: split the logs into fit and evaluation halves (fixes a T-016 bug)
- Date: 2026-12-11 · Status: accepted
- Context: the runner fit each learner on the logs and then estimated its policy's value with OPE on the same logged rows. Learners partly recall who converted, so on Hillstrom learner policies were overestimated by 5-7 conversions per 1,000 and the 95 % CIs covered the truth 2-22 % of the time; random and oracle policies (no fitted scores) were close to unbiased. The hold-out truth was not affected.
- Options: split the logs 50/50 (fit half, OPE half); cross-fit learner scores (K fits per learner, ~5× the fitting time).
- Decision: split each logged dataset 50/50, stratified by arm (`split_fraction`, seeded). Learners and the likely-converters model fit on one half; OPE, including the DR outcome model's cross-fitting, uses the other half. The same fitted policy is scored by OPE and by the hold-out truth.
- Consequences: <you write>
