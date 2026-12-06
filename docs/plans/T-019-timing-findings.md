# T-019 Full-run timing: findings (2026-12-06)

Machine: i7-7500U, 2 cores, 23.9 GB RAM. LightGBM 2 threads, deterministic. Stage times are from `run.log`.

## Measured

| Run | Cells (seed × mode × γ) | Wall time |
|---|---|---|
| `configs/hillstrom_full.yaml` (full v1 grid) | 5 × 2 × 5 = 50 | **579 s (9.7 min)** |
| `configs/criteo_slice.yaml` (seed 0, real, γ 0 and 4) | 2 | **2,779 s (46 min)** |

Criteo stage times per cell (1M pool, 12,979,592-row hold-out):

| Stage | γ = 0 (1M logged rows) | γ = 4 (429k logged rows) |
|---|---|---|
| Cross-fitted outcome model (DR estimator) | 54 s | 25 s |
| Fit S / T / X / DR learners | 10 / 10 / 33 / 101 s | 5 / 4 / 18 / 48 s |
| Predict S / T / X / DR (logs + hold-out) | 182 / 203 / 328 / 111 s | 182 / 215 / 325 / 130 s |
| Baselines (likely-converters model, oracle) | 102 s | 95 s |
| Policies, truth, OPE, Qini | 393 s | 196 s |
| **Cell total** | **1,526 s** | **1,243 s** |

Scoring the 13M-row hold-out is 54-67 % of each cell; it does not shrink with γ. Fitting is 14 %.

## Extrapolated (not measured)

Full Criteo grid: 50 cells × ~1,385 s ≈ **19 h**. Together with Hillstrom: ≈ 19.4 h against AC-12's 60 min.
The ~4 h figure in TASKS.md (from T-012) left out X/T prediction on 13M rows, truth and OPE.

The options and the decision belong to the human (AC-12 edge case; D-7).
