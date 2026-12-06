# Design: T-007 Confounded logging simulator (RED ZONE R1)

Status: IMPLEMENTED FOR REVIEW (2026-12-06). The mechanism is yours (D-006, option A). **The parameters
below were proposed by Claude and need your review.** Every one of them is configurable.

## Mechanism (RCT rejection sampling)
Input: pool P from a randomized experiment with known treatment probability p (Hillstrom 0.5 within
Womens-vs-None; Criteo 0.85), features X, arm t, outcome y.

1. **Engagement score.** z_raw(x) = Σ_j w_j · std(g_j(x_j)), with g_j = log1p for the features listed in
   `simulator.log1p`, otherwise the identity. std = standardize with P's mean and sd. Then z = std(z_raw).
   - `engagement: auto` (for anonymized Criteo): the 3 features with the largest |corr(x_j, y)| on P's
     control rows, weight = sign(corr). This makes z predictive of the outcome, so it confounds.
     It uses y from P only, never from the hold-out.
2. **Logging propensity.** e(x) = clip(σ(logit(p) + γ·z(x)), ε, 1−ε).
   - **Intercept = logit(p) (proposed):** at γ = 0, e(x) = p for everyone, so the logs *are* the RCT. γ = 0 is a clean "no confounding" anchor.
   - **ε = 0.05 default (proposed).** Clipped rows are counted and reported (SPEC AC-4 edge).
3. **Acceptance.** Keep row i with probability
   - a_i = e(x_i) / (p · M) if t_i = 1, and a_i = (1 − e(x_i)) / ((1 − p) · M) if t_i = 0,
   - where M = max over P of max(e/p, (1−e)/(1−p)), so every a_i ≤ 1.
4. **Why it's right.** P(kept, T=1 | x) = p · e/(pM) = e/M and P(kept, T=0 | x) = (1−e)/M. So
   **P(T=1 | x, kept) = e(x) exactly**, and P(kept | x) = 1/M does not depend on x: **the logged covariate
   distribution equals the pool's**. Each kept row keeps its *real* outcome, and e(x) is the true logging propensity.
5. **Cost.** The expected kept fraction is 1/M. With ε = 0.05 and strong γ: Hillstrom (p = 0.5) keeps ≥ 52%; Criteo
   (p = 0.85) keeps ≥ 15.8%, because few control rows exist to emulate a policy that withholds the offer. A 1M pool → ≥ 158k logged rows.
   Runs abort if fewer than `min_rows` (default 1,000) are kept.

## Proposed γ grids (configs)
[0, 0.5, 1, 2, 4]. At γ = 4 with ε = 0.05 most rows are near the clip bounds, which shows how the estimators fail under weak overlap.

## Hillstrom engagement (proposed)
`{X_recency: -1, X_history: 1}` with `log1p: [X_history]`: "recently active, high-spend customers were mailed more".

## Tests (properties, SPEC AC-4)
- γ = 0 keeps every row with e = p.
- Bias of the naive difference in means grows with γ (20 seeds, known-truth synthetic data).
- The IPS mean of y·t/e on L recovers the pool's treated mean (checks that e is the *true* propensity).
- Calibration: within e-deciles, the treated share matches the mean e.
- Clipping is reported; min_rows aborts with γ named; determinism by seed; auto picks the confounding feature.

## Measured on real data (2026-12-06, seed 0)
Hillstrom pool (70% of Womens vs None, 29,885 rows), engagement `{X_recency: -1, X_history: 1}`, log1p history, p = 0.5:

| γ | kept | share | clipped | naive ATE (truth on pool: 0.352 pt) |
|---|---|---|---|---|
| 0 | 29,885 | 1.000 | 0 | 0.352 pt |
| 0.5 | 18,608 | 0.626 | 0 | 0.343 pt |
| 1 | 15,819 | 0.532 | 0 | 0.428 pt |
| 2 | 15,620 | 0.526 | 2,466 | 0.616 pt |
| 4 | 15,571 | 0.526 | 8,018 | 0.644 pt |

Criteo pool (1M stratified), engagement `auto` → `{X_f11: -1, X_f4: +1, X_f9: +1}`, p = 0.85:

| γ | kept | share | clipped | naive ATE (truth on pool: 0.112 pt) |
|---|---|---|---|---|
| 0 | 1,000,000 | 1.000 | 0 | 0.112 pt |
| 0.5 | 889,619 | 0.889 | 18,704 | 0.233 pt |
| 1 | 793,882 | 0.793 | 39,564 | 0.258 pt |
| 2 | 637,471 | 0.636 | 65,868 | 0.286 pt |
| 4 | 429,228 | 0.428 | 57,188 | 0.348 pt |

Notes for your review:
- At γ = 4 the confounding triples the naive Criteo estimate. Hillstrom's bias is real but small next to its noise (D-004).
- With p = 0.85 the intercept logit(0.85) = 1.73 already sits near the upper clip bound, so Criteo clips from γ = 0.5 on.
  If you want a smoother grid for Criteo, use a smaller ε (e.g. 0.01) or a finer γ grid below 1. Both are config-only changes.
- Mutation testing: two mutants (logged arms ignore e(x); a wrong reported propensity) were each caught by 3–5 tests.
