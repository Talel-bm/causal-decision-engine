import gzip
from pathlib import Path

import polars as pl
import pytest

from cde.data.criteo import FEATURE_COLUMNS, load_criteo, prepare_criteo
from cde.data.schema import DatasetNotFoundError, validate_standard

HEADER = "f0,f1,f2,f3,f4,f5,f6,f7,f8,f9,f10,f11,treatment,conversion,visit,exposure"
ROWS = [
    # 12 features, treatment, conversion, visit, exposure
    "1.0,2,3,4,5,6,7,8,9,10,11,12,1,0,1,1",
    "1.5,2,3,4,5,6,7,8,9,10,11,12,0,0,0,0",
    "2.5,2,3,4,5,6,7,8,9,10,11,12,1,1,1,0",
]
REAL_PARQUET = Path(__file__).parents[2] / "data" / "processed" / "criteo.parquet"


def write_gz(tmp_path: Path) -> Path:
    path = tmp_path / "criteo.csv.gz"
    with gzip.open(path, "wt", encoding="utf-8") as f:
        f.write("\n".join([HEADER, *ROWS]) + "\n")
    return path


def test_prepare_then_load_conversion(tmp_path: Path) -> None:
    parquet = prepare_criteo(write_gz(tmp_path), tmp_path / "criteo.parquet")
    df = load_criteo(parquet)  # default outcome: conversion
    validate_standard(df)
    assert df.columns == [*FEATURE_COLUMNS, "t", "y", "row_id"]
    assert df["row_id"].to_list() == [0, 1, 2]
    assert df["t"].to_list() == [1, 0, 1]
    assert df["y"].to_list() == [0, 0, 1]
    assert df["X_f0"].to_list() == [1.0, 1.5, 2.5]


def test_load_visit_outcome(tmp_path: Path) -> None:
    parquet = prepare_criteo(write_gz(tmp_path), tmp_path / "criteo.parquet")
    assert load_criteo(parquet, outcome="visit")["y"].to_list() == [1, 0, 1]


def test_exposure_is_never_a_feature(tmp_path: Path) -> None:
    parquet = prepare_criteo(write_gz(tmp_path), tmp_path / "criteo.parquet")
    df = load_criteo(parquet)
    assert not [c for c in df.columns if "exposure" in c]
    assert [f"X_f{i}" for i in range(12)] == FEATURE_COLUMNS


def test_missing_parquet_names_fetch_command(tmp_path: Path) -> None:
    with pytest.raises(DatasetNotFoundError, match="cde data fetch criteo"):
        load_criteo(tmp_path / "missing.parquet")


@pytest.mark.data
def test_real_criteo_matches_t002_measurements() -> None:
    if not REAL_PARQUET.exists():
        pytest.fail(f"run `cde data fetch criteo` first ({REAL_PARQUET} missing)")
    df = load_criteo(REAL_PARQUET)
    assert df.height == 13_979_592
    assert df["t"].mean() == pytest.approx(0.85, abs=1e-4)
    treated = df.filter(pl.col("t") == 1)["y"].mean()
    control = df.filter(pl.col("t") == 0)["y"].mean()
    assert treated == pytest.approx(0.003089, abs=1e-6)
    assert control == pytest.approx(0.001938, abs=1e-6)
