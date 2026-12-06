# MISTAKES (incident log, append-only)

<!-- /learn appends here. Never auto-loaded into context. Reviewed in the weekly retro.
     Class: (a) missing info Claude could not see  (b) "done" without real verification
            (c) must/never rule not enforced  (d) bad plan/spec  (e) task too big / context degraded
            (f) model weakness in this domain
     Fix type, preferring the highest rung that works: test > lint/type rule > hook/deny > skill > AGENTS.md line -->

| # | Date | What happened | Class | Fix (type + link) | Promote to kit? |
|---|------|---------------|-------|-------------------|-----------------|
| 1 | 2026-12-06 | Unanchored `data/` in .gitignore (T-001) also ignored `src/cde/data/` and `tests/data/`. The T-003 commit missed the code, and ruff (which honours .gitignore) skipped those files, so the local check was green while a fresh clone failed lint. Caught by a clean-clone check before handoff. | (b) | Anchored to `/data/`, `/results/` (91cac5e). Proposed: run the check in a fresh clone before reporting a task done; a test or CI step asserting that every `src/**/*.py` is tracked. | yes: clean-clone check |
