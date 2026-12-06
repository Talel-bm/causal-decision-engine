"""Criteo Uplift v2.1 (13,979,592 rows, randomized, treated share 0.85)."""

from pathlib import Path
from typing import Literal

import polars as pl

from cde.data.schema import DatasetNotFoundError, validate_standard

Outcome = Literal["conversion", "visit"]

RAW_FEATURES = [f"f{i}" for i in range(12)]
RAW_SCHEMA: dict[str, type[pl.DataType]] = {
    **{c: pl.Float64 for c in RAW_FEATURES},
    "treatment": pl.Int8,
    "conversion": pl.Int8,
    "visit": pl.Int8,
    "exposure": pl.Int8,
}
FEATURE_COLUMNS = [f"X_{c}" for c in RAW_FEATURES]


def prepare_criteo(csv_gz: Path, parquet: Path) -> Path:
    """Convert the raw gzip CSV once into Parquet with a stable `row_id` (file order)."""
    df = pl.read_csv(csv_gz, schema=RAW_SCHEMA, row_index_name="row_id")
    parquet.parent.mkdir(parents=True, exist_ok=True)
    df.with_columns(pl.col("row_id").cast(pl.Int64)).write_parquet(parquet)
    return parquet


def load_criteo(parquet: Path, outcome: Outcome = "conversion") -> pl.DataFrame:
    """Load the prepared Parquet in the standard schema.

    `treatment` is assignment (intent-to-treat). `exposure` is post-treatment and is
    never returned (SPEC AC-1).
    """
    if not parquet.exists():
        raise DatasetNotFoundError("criteo", parquet)
    df = pl.read_parquet(parquet).select(
        *[pl.col(c).cast(pl.Float64).alias(f"X_{c}") for c in RAW_FEATURES],
        pl.col("treatment").cast(pl.Int8).alias("t"),
        pl.col(outcome).cast(pl.Int8).alias("y"),
        pl.col("row_id").cast(pl.Int64),
    )
    validate_standard(df)
    return df
