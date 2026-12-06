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
