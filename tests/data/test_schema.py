import polars as pl
import pytest

from cde.data.schema import SchemaError, validate_standard


def valid_frame() -> pl.DataFrame:
    return pl.DataFrame(
        {
            "X_a": [0.1, 0.2, 0.3],
            "t": pl.Series([0, 1, 1], dtype=pl.Int8),
            "y": pl.Series([1, 0, 1], dtype=pl.Int8),
            "row_id": pl.Series([0, 5, 9], dtype=pl.Int64),
        }
    )


def test_valid_frame_passes() -> None:
    validate_standard(valid_frame())


@pytest.mark.parametrize("column", ["t", "y", "row_id"])
def test_missing_required_column_is_named(column: str) -> None:
    with pytest.raises(SchemaError, match=f"missing column '{column}'"):
        validate_standard(valid_frame().drop(column))


def test_no_feature_columns() -> None:
    with pytest.raises(SchemaError, match="no feature columns"):
        validate_standard(valid_frame().drop("X_a"))


@pytest.mark.parametrize("column", ["X_a", "t", "y"])
def test_null_is_rejected_and_named(column: str) -> None:
    df = valid_frame().with_columns(
        pl.when(pl.col("row_id") == 5).then(None).otherwise(pl.col(column)).alias(column)
    )
    with pytest.raises(SchemaError, match=f"null values in '{column}'"):
        validate_standard(df)


@pytest.mark.parametrize("column", ["t", "y"])
def test_non_binary_value_is_rejected(column: str) -> None:
    df = valid_frame().with_columns(pl.Series(column, [0, 2, 1], dtype=pl.Int8))
    with pytest.raises(SchemaError, match=f"'{column}' must be 0/1"):
        validate_standard(df)


def test_duplicate_row_id_is_rejected() -> None:
    df = valid_frame().with_columns(pl.Series("row_id", [0, 5, 5], dtype=pl.Int64))
    with pytest.raises(SchemaError, match="duplicate row_id"):
        validate_standard(df)
