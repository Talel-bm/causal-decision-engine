# AGENTS.md: <project name>

<!-- Human-owned. Keep under ~80 lines. Every line must prevent a real mistake that an engineer
     could not avoid by reading the code. No architecture tour, no directory listing,
     no style rules that a linter already enforces. Shared by Claude Code, Codex, Cursor, etc. -->

## Commands (each one verified by running it)
- Check (typecheck + lint + fast tests; this is the definition of done): `uv run ruff check . && uv run ruff format --check . && uv run mypy && uv run pytest -q`
- Full test suite: `uv run pytest`
- Run one test: `uv run pytest tests/test_version.py -k "name"`
- CLI: `uv run cde --version`
- Install dependencies: `uv sync --locked`

## Red zones (propose a design and wait for the human)
- <src/auth/**: authentication and permissions>
- <migrations/: schema changes; applied migrations are immutable>

## Do not touch without asking
- <src/generated/**: produced by `npm run codegen`>

## Canonical examples (copy these patterns)
- <New API endpoint: copy src/api/users.ts (validate, then service, then repository)>
- <Errors: throw AppError from src/lib/errors.ts; never return null for failures>

## Gotchas (non-discoverable; add the date and the docs/MISTAKES.md entry)
- <Tests need DATABASE_URL from .env.test, not .env (2026-12-09, MISTAKES #3)>

## State files
Spec: docs/SPEC.md · Tasks: docs/TASKS.md · Plans: docs/plans/ · Handoff: docs/PROGRESS.md ·
Decisions: docs/DECISIONS.md (the human owns it; add new entries, never edit old ones) · Incidents: docs/MISTAKES.md
