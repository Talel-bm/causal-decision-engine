# Plan: T-003 Standard schema + Hillstrom loader

Status: APPROVED (2026-12-06). Branch: `feat/t-003-hillstrom-loader` (off T-002).
Covers: AC-1 (loading, schema, missing-file edge). Depends: D-002 (polars + numpy, approved).

## Design
- `cde.data.schema`
  - Standard columns: features `X_<name>` (Float64), `t` (Int8, 0/1), `y` (Int8, 0/1), `row_id` (Int64, unique).
  - `validate_standard(df) -> None` raises `SchemaError` naming the first problem: a missing column, a null,
    a value outside {0,1}, a duplicate `row_id`, or no `X_` columns.
  - `DatasetNotFoundError(FileNotFoundError)`: the message names the expected path and the command `cde data fetch <name>`.
- `cde.data.hillstrom`
  - `load_hillstrom(path, treatment: "womens" | "mens" = "womens", outcome: "conversion" | "visit" = "conversion") -> pl.DataFrame`.
    The defaults follow D-004.
  - Keeps the chosen arm (t=1) and "No E-Mail" (t=0), and drops the third arm.
  - `row_id` = 0-based row index in the original file, taken **before** filtering, so it is stable across arm choices.
  - Features: `recency`, `history`, `mens`, `womens`, `newbie` (numeric) + one-hot `zip_code` {Rural, Surburban, Urban}
    and `channel` {Multichannel, Phone, Web} with a fixed level order, so the columns are deterministic.
    `history_segment` is dropped because it's a binned copy of `history`. `spend` and the unused outcome are dropped (post-treatment).
  - An unknown category level → `SchemaError` (no silent new column).
  - Output passes `validate_standard`.
- `pyproject.toml`: add runtime deps `polars`, `numpy`; register a pytest marker `data` (needs real files) and
  deselect it by default (`-m "not data"`), so the check and CI never need downloads. Run it locally with `uv run pytest -m data`.

## Tests (written first)
- `tests/fixtures/hillstrom_tiny.csv`: 12 hand-made rows covering all 3 arms and every category level.
- `tests/data/test_schema.py`: valid frame passes; each failure mode raises `SchemaError` with the column named.
- `tests/data/test_hillstrom.py`:
  - womens/conversion on the fixture → exact row count, `t` and `y` values, `row_id`s match the original line positions.
  - mens/visit → a different arm selected, and `row_id`s of No-E-Mail rows identical to the womens run.
  - feature columns exactly equal the expected ordered list; one-hot rows sum to 1 per group.
  - missing file → `DatasetNotFoundError` mentioning `cde data fetch hillstrom`.
  - fixture with an unseen `channel` value → `SchemaError`.
  - `@pytest.mark.data` real file: 42,693 rows, treated share 21,387 / 42,693, conversion rate per arm 0.884% / 0.573% (T-002).

About 120 non-test lines. Files: `pyproject.toml`, `uv.lock`, `src/cde/data/{__init__,schema,hillstrom}.py`, tests + fixture.

## Not in this task
Download/checksum (T-004), CLI exit codes for a missing file (wired when a CLI command first loads data: T-004/T-017).
