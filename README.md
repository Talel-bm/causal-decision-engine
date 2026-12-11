# Causal decision engine: who should get the offer?

Teams decide who gets a marketing or retention offer from logs that an earlier, biased targeting
policy produced. Uplift models and off-policy estimates fit on those logs usually can't be checked,
because nobody sees what would have happened otherwise. This project builds a test bed where they
*can* be checked: it starts from real randomized experiments, simulates biased logs with a known
amount of confounding, and scores every model and estimator against a randomized ground truth.

## Method

```mermaid
flowchart LR
    RCT["Randomized experiment<br/>(Criteo uplift, Hillstrom email)"] --> S{"Stratified split"}
    S -->|"pool P"| SIM["Biased-logging simulator<br/>rejection sampling, strength γ<br/>e(x) known exactly"]
    S -->|"hold-out H, never logged"| TRUTH["Ground truth<br/>real: Horvitz-Thompson on H<br/>semi-synthetic: exact"]
    SIM --> L["Logged data L(γ)"]
    L -->|"half"| FIT["CATE learners<br/>S, T, X, DR (LightGBM)"]
    L -->|"other half"| OPE["Off-policy estimates<br/>IPS, SNIPS, DR + bootstrap CIs"]
    FIT --> POL["Top-k policy per budget"]
    POL --> OPE
    POL --> TRUTH
    OPE --> CMP(["Estimate vs truth"])
    TRUTH --> CMP
```

- **Simulator.** From the randomized pool, rows are kept by rejection sampling so that
  P(treated | x) = e(x) = clip(σ(logit p + γ·z(x)), 0.05, 0.95), where z is a standardized engagement
  score. γ = 0 reproduces the experiment; larger γ means stronger confounding. Because e(x) is known,
  the estimators get the true propensities (D-006).
- **Two kinds of truth.** *Real mode* keeps the real outcomes and measures each policy's value on the
  randomized hold-out (an unbiased but noisy estimate). *Semi-synthetic mode* replaces outcomes with
  draws from a known model (fitted control-arm base rate plus a step-shaped effect), so the truth is
  exact (D-007).
- **No leakage.** Learners fit on one half of the logs; off-policy estimates use the other half
  (D-013). The hold-out is never part of the logs.
- **Value** is incremental conversions per 1,000 customers compared with offering nobody, for a
  budget given as the share of customers offered (D-008).

## Results

Headline run: [`results/criteo-short/`](results/criteo-short/) (Criteo uplift, conversion; 200k-row
pool, 1M-row randomized hold-out, seeds 0-2, γ ∈ {0, 1, 4}). Sanity check:
[`results/hillstrom-full/`](results/hillstrom-full/) (Hillstrom, Womens email vs none; seeds 0-4,
γ ∈ {0, 0.5, 1, 2, 4}). All numbers below come from those runs' `metrics.parquet`.

### How wrong are off-policy estimates as confounding grows?

![Off-policy estimate error vs confounding strength](results/criteo-short/figures/error_vs_gamma.png)

Criteo, mean |estimate − truth| in conversions per 1,000 (± 95% CI over the 60 policy × budget ×
seed cells), and the share of cells whose 95% estimate CI contains the truth:

| Mode | Estimator | γ = 0 | γ = 1 | γ = 4 | CI coverage at γ = 4 |
|---|---|---|---|---|---|
| real | IPS | 0.17 ± 0.03 | 0.28 ± 0.05 | 0.43 ± 0.10 | 86.7% |
| real | SNIPS | 0.17 ± 0.03 | 0.27 ± 0.04 | 0.43 ± 0.10 | 86.7% |
| real | DR | 0.18 ± 0.03 | 0.27 ± 0.05 | 0.48 ± 0.12 | 85.0% |
| semi-synthetic | IPS | 0.21 ± 0.04 | 0.27 ± 0.05 | 0.33 ± 0.08 | 98.3% |
| semi-synthetic | SNIPS | 0.21 ± 0.04 | 0.27 ± 0.05 | 0.33 ± 0.07 | 98.3% |
| semi-synthetic | DR | 0.26 ± 0.04 | 0.29 ± 0.05 | 0.31 ± 0.07 | 98.3% |

- Error grows with confounding: in real mode IPS error rises from 0.17 to 0.43 per 1,000 (2.5×)
  between γ = 0 and γ = 4.
- No estimator is clearly better: every gap between IPS, SNIPS and DR is inside the CIs. DR did not
  beat the weighting estimators here.
- With exact truth (semi-synthetic), the 95% CIs held: 98-100% coverage at every γ.

### Which policy should get the budget?

![True value of each targeting policy vs budget](results/criteo-short/figures/value_vs_budget.png)

Criteo at γ = 4, true incremental conversions per 1,000 customers (mean over 3 seeds):

| Policy | Mode | 10% budget | 30% budget | 50% budget |
|---|---|---|---|---|
| Likely converters | real | 1.13 | 1.28 | 1.31 |
| T-learner | real | 1.06 | 1.21 | 1.24 |
| S-learner | real | 1.00 | 1.12 | 1.15 |
| DR-learner | real | 0.74 | 0.86 | 0.87 |
| X-learner | real | 0.64 | 0.76 | 0.77 |
| Random | real | 0.15 | 0.38 | 0.67 |
| Oracle (true τ) | semi-synthetic | 0.40 | 1.20 | 2.00 |
| S-learner | semi-synthetic | 0.34 | 1.07 | 1.69 |
| Random | semi-synthetic | 0.20 | 0.60 | 1.00 |

- On Criteo's real outcomes, the "likely converters" baseline delivered the most incremental
  conversions, ahead of every uplift learner; the learners' hold-out CIs do not all overlap
  (they overlap in only 1 of 15 seed × budget cells at γ = 4), so this ranking is not just noise.
  Most of the gain comes from the first 10% of customers.
- With a known effect (semi-synthetic), all learners beat random but stay below the oracle: at a
  50% budget the best learner (S) reaches 1.69 of the oracle's 2.00.
- **Hillstrom:** at γ = 4 the learners' hold-out truth CIs overlap in all 25 seed × budget cells,
  so this README does not rank learners on Hillstrom. Its effect (+3 conversions per 1,000) is too
  small for a 12,808-row hold-out to separate them.

More figures: [Qini curves](results/criteo-short/figures/qini.png) ·
[propensity overlap](results/criteo-short/figures/propensity.png) ·
[Hillstrom figures](results/hillstrom-full/figures/).

## Limits

- **The real-mode truth is noisy.** It is a Horvitz-Thompson estimate on the hold-out, with its own
  CI, so "coverage" in real mode mixes estimator error with truth error. On Hillstrom (12,808-row
  hold-out) coverage ranges 66-86% in real mode. The estimators' own calibration was measured
  separately over 200 seeds: 96% (IPS), 94.5% (SNIPS), 95% (DR) (`tests/ope/test_coverage.py`).
- **Coverage cells are correlated.** Policies and budgets within a seed share the same logs, so the
  coverage shares above rest on few independent draws (3 seeds for Criteo, 5 for Hillstrom).
- **Confounding on Criteo is coarse.** Criteo's features have mass points, so the automatic
  engagement score gives only a few distinct propensities (see the overlap figure); γ changes the
  strength of confounding more than its shape.
- **Smaller Criteo run.** The full grid (1M pool, 13M hold-out, 5 seeds, 5 γ values) would need
  about 19 h on a 2-core laptop (extrapolated from 2 measured cells), and an attempt was stopped by
  low memory; the headline run uses a 200k pool and a
  random 1M-row hold-out (D-011). `configs/criteo_full.yaml` is kept for a bigger machine.
- **Criteo treatment is intent-to-treat.** Only 3.6% of the treated group was actually exposed, so
  effects are small (about 1-2 conversions per 1,000).
- **The semi-synthetic effect is simple.** It is a step function of one feature (`X_f0` on
  Criteo), which flatters learners compared with a realistic effect.
- Hillstrom's licence was not found; Criteo's data is CC BY-NC-SA 4.0.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/). About 47 min on a 2-core laptop.

```sh
uv sync --locked
uv run cde data fetch hillstrom
uv run cde data fetch criteo
uv run cde run configs/hillstrom_full.yaml --out results/hillstrom-full
uv run cde run configs/criteo_short.yaml --out results/criteo-short
uv run cde report results/criteo-short
```

`cde report` rebuilds the figures from a finished run without refitting anything. The 9-second
smoke run: `uv run cde run configs/smoke.yaml`. Decisions behind every choice are in
[`docs/DECISIONS.md`](docs/DECISIONS.md).
