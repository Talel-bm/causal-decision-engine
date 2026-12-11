# MISTAKES (incident log, append-only)

<!-- /learn appends here. Never auto-loaded into context. Reviewed in the weekly retro.
     Class: (a) missing info Claude could not see  (b) "done" without real verification
            (c) must/never rule not enforced  (d) bad plan/spec  (e) task too big / context degraded
            (f) model weakness in this domain
     Fix type, preferring the highest rung that works: test > lint/type rule > hook/deny > skill > AGENTS.md line -->

| # | Date | What happened | Class | Fix (type + link) | Promote to kit? |
|---|------|---------------|-------|-------------------|-----------------|
| 1 | 2026-12-06 | Unanchored `data/` in .gitignore (T-001) also ignored `src/cde/data/` and `tests/data/`. The T-003 commit missed the code, and ruff (which honours .gitignore) skipped those files, so the local check was green while a fresh clone failed lint. Caught by a clean-clone check before handoff. | (b) | Anchored to `/data/`, `/results/` (91cac5e). Proposed: run the check in a fresh clone before reporting a task done; a test or CI step asserting that every `src/**/*.py` is tracked. | yes: clean-clone check |
| 2 | 2026-12-06 | T-007 was committed (the first T-007 commit) while the check failed: `stop-gate.mjs --ci 2>&1 \| tail -3 && git commit` takes the exit code of `tail`, not the gate. Fixed in 016da1f. | (b) | From now on: run the gate to a log file, test `$?`, and commit only if it is 0. Proposed for the kit: a pre-commit hook that runs the check (blocks red commits mechanically). | yes: pre-commit check |

## #3 OPE evaluated learner policies on the learners' own training rows (2026-12-11)
- What: the runner (T-016) fit each learner on the logs and then ran IPS/SNIPS/DR on the same rows. Learner policies were overestimated by 5-7 conversions per 1,000 on Hillstrom; CI coverage 2-22 %.
- Why it slipped: the estimators were tested alone (coverage 0.95 over 200 seeds), never through the runner with a fitted policy; the smoke run's large errors looked like small-data noise.
- Fix: D-013 (fit half / OPE half) and a memorizing-learner test that fails on the old runner.
- Lesson: test the end-to-end estimate against the truth with a learner that can overfit, not only the parts.

## #4 Ties broken by row_id on a sorted file (2026-12-10)
- What: top-k and Qini broke score ties by row_id; Criteo's file is sorted by treatment and outcome, so tied blocks picked treated converters. Found by looking at the Qini figure (a V-shaped dip).
- Fix: D-012 (seeded hash order) and tests on sorted data.
- Lesson: never let file order carry meaning into a tie-break; check a dataset's order before relying on row ids.
