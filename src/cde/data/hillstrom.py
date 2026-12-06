"""Hillstrom MineThatData e-mail challenge (64,000 customers, 3 randomized arms)."""

from pathlib import Path
from typing import Literal

import polars as pl

from cde.data.schema import DatasetNotFoundError, SchemaError, validate_standard

Treatment = Literal["womens", "mens"]
Outcome = Literal["conversion", "visit"]

ARMS: dict[Treatment, str] = {"womens": "Womens E-Mail", "mens": "Mens E-Mail"}
CONTROL_ARM = "No E-Mail"
NUMERIC = ["recency", "history", "mens", "womens", "newbie"]
# Fixed level order keeps the feature columns identical across files and samples.
CATEGORICAL = {
    "zip_code": ["Rural", "Surburban", "Urban"],
    "channel": ["Multichannel", "Phone", "Web"],
}
# Declared, not inferred: inference reads only the first rows and mistypes `spend` (T-003).
RAW_SCHEMA = {
    "recency": pl.Int64,
    "history_segment": pl.String,
    "history": pl.Float64,
    "mens": pl.Int64,
    "womens": pl.Int64,
    "zip_code": pl.String,
    "newbie": pl.Int64,
    "channel": pl.String,
    "segment": pl.String,
    "visit": pl.Int64,
    "conversion": pl.Int64,
    "spend": pl.Float64,
}
FEATURE_COLUMNS = [f"X_{c}" for c in NUMERIC] + [
    f"X_{col}_{level}" for col, levels in CATEGORICAL.items() for level in levels
]


def load_hillstrom(
    path: Path, treatment: Treatment = "womens", outcome: Outcome = "conversion"
) -> pl.DataFrame:
    """Load one treatment arm vs "No E-Mail" in the standard schema.

    `row_id` is the 0-based row position in the original file, so it is the same
    whichever arm is selected. `history_segment` (a binned copy of `history`),
    `spend` and the unused outcome are dropped.
    """
    if not path.exists():
        raise DatasetNotFoundError("hillstrom", path)
    raw = pl.read_csv(path, schema=RAW_SCHEMA, row_index_name="row_id")
    for column, levels in CATEGORICAL.items():
        unknown = sorted(set(raw[column].unique().to_list()) - set(levels))
        if unknown:
            raise SchemaError(f"unknown {column} level '{unknown[0]}'")

    arm = ARMS[treatment]
    selected = raw.filter(pl.col("segment").is_in([arm, CONTROL_ARM]))
    df = selected.select(
        *[pl.col(c).cast(pl.Float64).alias(f"X_{c}") for c in NUMERIC],
        *[
            (pl.col(col) == level).cast(pl.Float64).alias(f"X_{col}_{level}")
            for col, levels in CATEGORICAL.items()
            for level in levels
        ],
        (pl.col("segment") == arm).cast(pl.Int8).alias("t"),
        pl.col(outcome).cast(pl.Int8).alias("y"),
        pl.col("row_id").cast(pl.Int64),
    )
    validate_standard(df)
    return df
