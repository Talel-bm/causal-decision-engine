"""The standard dataset schema shared by every loader, and its validator."""

from pathlib import Path

import polars as pl

FEATURE_PREFIX = "X_"
REQUIRED_COLUMNS = ("t", "y", "row_id")
BINARY_COLUMNS = ("t", "y")


class SchemaError(ValueError):
    """A dataset does not match the standard schema."""


class DatasetNotFoundError(FileNotFoundError):
    """A dataset file is not in the local cache."""

    def __init__(self, name: str, path: Path) -> None:
        super().__init__(
            f"dataset '{name}' not found at {path}. Run `cde data fetch {name}` to download it."
        )
        self.name = name
        self.path = path


def feature_columns(df: pl.DataFrame) -> list[str]:
    return [c for c in df.columns if c.startswith(FEATURE_PREFIX)]


def validate_standard(df: pl.DataFrame) -> None:
    """Raise SchemaError naming the first way `df` breaks the standard schema."""
    for column in REQUIRED_COLUMNS:
        if column not in df.columns:
            raise SchemaError(f"missing column '{column}'")
    features = feature_columns(df)
    if not features:
        raise SchemaError(f"no feature columns (expected names starting with '{FEATURE_PREFIX}')")
    for column in [*features, *REQUIRED_COLUMNS]:
        if df[column].null_count() > 0:
            raise SchemaError(f"null values in '{column}'")
    for column in BINARY_COLUMNS:
        if not df[column].is_in([0, 1]).all():
            raise SchemaError(f"'{column}' must be 0/1")
    if df["row_id"].is_duplicated().any():
        raise SchemaError("duplicate row_id values")
