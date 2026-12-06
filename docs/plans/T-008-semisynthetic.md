# Design: T-008 Semi-synthetic outcomes (RED ZONE R2)

Status: IMPLEMENTED FOR REVIEW (2026-12-06). The mechanism is yours (D-007, option A). **The parameters and the
exact τ form are Claude's proposals.**

## Mechanism
Applied to the **whole** dataset before the split, so both the pool and the hold-out have known truth. The real randomized `t` is kept.
1. **Baseline μ0(x).** A logistic regression (scikit-learn, standardized features, default L2 regularization) fit on the real
   **control** rows: μ0(x) = P̂(y=1 | x, t=0). Optional `base_rate`: shift the logit intercept by bisection until
   mean μ0 = base_rate (otherwise the fitted mean ≈ the observed control rate).
2. **Effect τ(x) (proposed: a scaled step).** s(x) = 1[x_k > median(x_k)] for the configured `tau_feature` k;
   τ(x) = target_ate · s(x) / mean(s). So τ = 0 for the lower half, τ is constant on the upper half, and
   **mean τ = target_ate exactly**. The feature must have rows above its median, otherwise it's an error.
3. **Validity.** μ1 = μ0 + τ must lie in [0, 1] for every row. Otherwise it's a validation error before sampling (SPEC AC-5 edge).
4. **Outcome.** y ~ Bernoulli(μ0(x) + t·τ(x)) with a seeded generator. The output keeps `mu0` and `tau` columns, so
   exact policy values are available: V(π) = mean(μ0 + π·τ).

## Why this shape, and its known bias
A step in one feature is easy for tree learners (S/T/X/DR on LightGBM) to find. This flatters them, which is the
risk R2 names. Option C of D-4 (several τ families) is the fix if you want it in v2.

## Proposed configs
Hillstrom: `tau_feature: X_history`, `target_ate: 0.005` (≈ 1.6× the real ATE of 0.31 pt, so effects are detectable).
Criteo: `tau_feature: X_f0`, `target_ate: 0.002`.

## Measured on real data (2026-12-06, seed 0)
- Hillstrom (`X_history`, ATE 0.005): fit < 0.1 s; mean μ0 = 0.572% (real control rate 0.573%); μ0 in [0.09%, 11.1%];
  mean τ = 0.500 pt exactly; randomized difference in means of the drawn y = 0.395 pt (noise at n = 42,693).
- Criteo (`X_f0`, ATE 0.002, all 13,979,592 rows): 7.7 s; mean μ0 = 0.208%; τ = 0.4 pt on exactly 50.0% of rows;
  max μ1 = 0.9974; randomized difference in means = 0.212 pt.
- **My first Criteo proposal (`X_f4`) was rejected by the validity check (237 rows with μ1 > 1).** Cause: 95.7% of
  f4's values sit exactly at its median, so the step hit only 4.3% of rows with τ = 4.6 pt. Most Criteo features
  have such mass points (f1 98.8%, f3/f5/f8/f11 have no rows above the median). Only f0, f2 and f6 split roughly in half.
  The code is correct (mean τ = target), but **a step on a mass-point feature concentrates the effect**. Pick
  `tau_feature` from {f0, f2, f6} for Criteo.
- μ0 is well calibrated in the tail: rows with μ0 > 0.9 convert at 64% in the real data (623 rows); for μ0 > 0.99 it's 53% (34 rows), which is overconfident.
