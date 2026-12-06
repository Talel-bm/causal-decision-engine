# T-002 SPIKE findings: datasets (2026-12-06)

Timebox 2 h; used ~25 min. All numbers below were measured in this session with stdlib-only scripts
(not committed: spike code, not product code). Raw files are in `data/raw/` (gitignored).

## 1. Sources, integrity, licences
| | Hillstrom | Criteo Uplift v2.1 |
|---|---|---|
| Source used | http://www.minethatdata.com/Kevin_Hillstrom_MineThatData_E-MailAnalytics_DataMiningChallenge_2008.03.20.csv | https://huggingface.co/datasets/criteo/criteo-uplift (Criteo's own HF account) |
| Size | 3,964,977 B | 311,422,618 B (gzip) |
| SHA-256 | `0e5893329d8b93cefecc571777672028290ab69865718020c78c7284f291aece` | `2716e1bf0fd157a93b5bf86924d9088419dfbac2022c6cd90030220634f616dc` (matches the LFS oid HF publishes) |
| Licence | **Not found.** No licence stated on the file; the blog only describes the challenge. | `cc-by-nc-sa-4.0` (HF dataset card) |
| Download time | < 1 s | 62 s |

- **The official Criteo link is dead.** `https://go.criteo.net/criteo-research-uplift-v2.1.csv.gz` → HTTP 404, and its old
  redirect target `criteostorage.blob.core.windows.net` no longer resolves (DNS NXDOMAIN). This changes D-7: option A no longer exists.

## 2. Hillstrom (64,000 rows, 12 columns, 0 empty cells)
| Arm | n | Visit | Conversion | Spend / customer |
|---|---|---|---|---|
| No E-Mail | 21,306 | 10.62% | 0.573% | 0.653 |
| Womens E-Mail | 21,387 | 15.14% | 0.884% | 1.077 |
| Mens E-Mail | 21,307 | 18.28% | 1.253% | 1.423 |

Effect vs No E-Mail, and power on a 30% randomized hold-out (MDE80% = 2.8 × SE):
| Treatment | Outcome | ATE | z (full) | z (30% hold-out) | MDE80% (hold-out) |
|---|---|---|---|---|---|
| Womens | visit | +4.52 pt | 14.0 | 7.7 | 1.65 pt |
| **Womens** | **conversion** | **+0.311 pt** | 3.8 | **2.1** | **0.42 pt** |
| Mens | visit | +7.66 pt | 22.6 | 12.4 | 1.73 pt |
| Mens | conversion | +0.681 pt | 7.4 | 4.0 | 0.47 pt |

- Randomization holds: Womens vs None, max |SMD| over all features and category levels = **0.014** (threshold 0.1).
- **Answer to SPEC Open question 1:** with the chosen setting (Womens, conversion), the hold-out MDE (0.42 pt) is
  **larger than the whole ATE (0.31 pt)**. The real-mode truth on Hillstrom cannot tell any two targeting policies apart.
  Hillstrom conversion can only be a pipeline sanity check. Mens conversion is barely better (z = 4.0 for the full ATE).
  Womens **visit** is the only Hillstrom setting where policy differences of ~1.7 pt are detectable.

## 3. Criteo v2.1 (13,979,592 rows)
- Columns: `f0..f11` (anonymized floats), `treatment`, `conversion`, `visit`, `exposure`.
- Treated share **0.8500**.
- **Only 3.60% of treated users were exposed.** `treatment` is assignment (intent-to-treat), so every effect is an ITT
  effect diluted ~28×. The README must say "effect of being assigned to the campaign", not "effect of the ad".
  `exposure` must never be used as a feature (it is post-treatment).

| Outcome | Treated | Control | ATE | z full | z 30% of 1M | MDE80% 30% of 1M | MDE80% 30% of 3M |
|---|---|---|---|---|---|---|---|
| visit | 4.854% | 3.820% | +1.034 pt | 70.7 | 10.4 | 0.280 pt | 0.162 pt |
| conversion | 0.309% | 0.194% | +0.115 pt | 33.5 | 4.9 | 0.066 pt | 0.038 pt |

- Streaming all 14M rows through stdlib `csv` + gzip and Bernoulli-sampling 1M rows took **68.7 s** (sample = 1,000,404 rows).
  A columnar reader will be faster. Sampling cost is not a concern for AC-12.

## 4. Machine (SPEC Open question 4)
- **Intel i7-7500U: 2 physical cores / 4 threads, 23.9 GB RAM.**
- Memory is fine: 1M × 12 float64 is about 100 MB, so even the full 14M rows (~1.3 GB) fit.
- CPU is the bottleneck. AC-12 (full run ≤ 60 min with K-fold DR, 4 learners, a γ grid, 2 modes and 5 seeds) is at risk on 2 cores. Measure it in T-019 before promising it.

## 5. What this means for the open decisions (options only; you decide)
- **D-5 (truth noise).** A new option the measurements suggest:
  **D: fit on a small pool, score truth on a huge hold-out.** Truth is a Horvitz–Thompson mean, so it is cheap. Only fitting is expensive.
  For example, sample a 1M-row pool for the simulator and fitting, and keep **all remaining ~13M Criteo rows** as the randomized hold-out.
  Truth SE then approaches the "full" column (conversion MDE ≈ 0.01 pt vs 0.066 pt). The cost is predicting τ̂ on 13M rows per learner and seed, which is not yet measured.
  Drawback: it doesn't help Hillstrom, which has no extra rows.
- **D-7 (Criteo source/size).** Option A, the official download, is gone. The remaining choices are Criteo's HF account (measured above, hash-pinned) or a third-party mirror.
  For sample size, 1M vs 3M matters less if D-5 D is chosen, because the pool size then affects fitting only, not the truth.
- **SPEC Open question 1 (Hillstrom outcome).** The measurements support switching the Hillstrom primary outcome to **visit**, or
  keeping conversion and labelling Hillstrom a "noisy sanity check". It's a spec change, so you decide.
- **Licence.** Hillstrom has no stated licence. Options: (a) don't redistribute it, only download it in `cde data fetch` with attribution; (b) ask the author; (c) drop Hillstrom from the published results.
