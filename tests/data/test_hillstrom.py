from pathlib import Path

import polars as pl
import pytest

from cde.data.hillstrom import FEATURE_COLUMNS, load_hillstrom
from cde.data.schema import DatasetNotFoundError, SchemaError, validate_standard

FIXTURE = Path(__file__).parent.parent / "fixtures" / "hillstrom_tiny.csv"
REAL_FILE = Path(__file__).parents[2] / "data" / "raw" / "hillstrom" / "hillstrom.csv"

# Fixture lines (0-based, header excluded):
# Womens = 0,2,4,9 · No E-Mail = 1,5,8,10 · Mens = 3,6,7,11
WOMENS_ROWS = [0, 2, 4, 9]
CONTROL_ROWS = [1, 5, 8, 10]
MENS_ROWS = [3, 6, 7, 11]


def test_womens_conversion_selects_arms_and_outcome() -> None:
    df = load_hillstrom(FIXTURE)  # defaults: womens / conversion (D-004)
    validate_standard(df)
    assert df["row_id"].to_list() == sorted(WOMENS_ROWS + CONTROL_ROWS)
    t_by_row = dict(zip(df["row_id"].to_list(), df["t"].to_list(), strict=True))
    assert all(t_by_row[r] == 1 for r in WOMENS_ROWS)
    assert all(t_by_row[r] == 0 for r in CONTROL_ROWS)
    y_by_row = dict(zip(df["row_id"].to_list(), df["y"].to_list(), strict=True))
    assert [r for r, y in y_by_row.items() if y == 1] == [2, 5]  # conversion = 1 on lines 2 and 5


def test_mens_visit_and_control_row_ids_are_stable() -> None:
    womens = load_hillstrom(FIXTURE, treatment="womens", outcome="conversion")
    mens = load_hillstrom(FIXTURE, treatment="mens", outcome="visit")
    assert mens.filter(pl.col("t") == 1)["row_id"].to_list() == MENS_ROWS
    assert (
        mens.filter(pl.col("t") == 0)["row_id"].to_list()
        == womens.filter(pl.col("t") == 0)["row_id"].to_list()
        == CONTROL_ROWS
    )
    y_by_row = dict(zip(mens["row_id"].to_list(), mens["y"].to_list(), strict=True))
    assert [r for r, y in y_by_row.items() if y == 1] == [3, 5, 7]  # visit = 1 on lines 3, 5, 7


def test_feature_columns_are_fixed_and_ordered() -> None:
    df = load_hillstrom(FIXTURE)
    assert FEATURE_COLUMNS == [
        "X_recency",
        "X_history",
        "X_mens",
        "X_womens",
        "X_newbie",
        "X_zip_code_Rural",
        "X_zip_code_Surburban",
        "X_zip_code_Urban",
        "X_channel_Multichannel",
        "X_channel_Phone",
        "X_channel_Web",
    ]
    assert df.columns == [*FEATURE_COLUMNS, "t", "y", "row_id"]
    assert all(df[c].dtype == pl.Float64 for c in FEATURE_COLUMNS)


def test_one_hot_groups_sum_to_one_and_match_source() -> None:
    df = load_hillstrom(FIXTURE)
    zips = df.select(pl.sum_horizontal(pl.col("^X_zip_code_.*$")))
    channels = df.select(pl.sum_horizontal(pl.col("^X_channel_.*$")))
    assert zips.to_series().to_list() == [1.0] * df.height
    assert channels.to_series().to_list() == [1.0] * df.height
    row0 = df.filter(pl.col("row_id") == 0).row(0, named=True)  # Surburban, Phone, history 142.44
    assert row0["X_zip_code_Surburban"] == 1.0
    assert row0["X_channel_Phone"] == 1.0
    assert row0["X_history"] == pytest.approx(142.44)


def test_post_treatment_and_redundant_columns_are_dropped() -> None:
    df = load_hillstrom(FIXTURE)
    for dropped in ["spend", "visit", "conversion", "segment"]:
        assert not [c for c in df.columns if dropped in c], dropped


def test_missing_file_names_fetch_command(tmp_path: Path) -> None:
    missing = tmp_path / "nope.csv"
    with pytest.raises(DatasetNotFoundError, match="cde data fetch hillstrom") as info:
        load_hillstrom(missing)
    assert str(missing) in str(info.value)


def test_unknown_category_level_is_rejected(tmp_path: Path) -> None:
    text = FIXTURE.read_text(encoding="utf-8")
    text = text.replace(",Phone,Womens E-Mail", ",Fax,Womens E-Mail", 1)
    bad = tmp_path / "bad.csv"
    bad.write_text(text, encoding="utf-8")
    with pytest.raises(SchemaError, match="unknown channel level 'Fax'"):
        load_hillstrom(bad)


def test_float_spend_after_many_integer_rows_parses(tmp_path: Path) -> None:
    # Regression: schema inference saw only integer spend values and failed on 60.62 later on.
    lines = FIXTURE.read_text(encoding="utf-8").splitlines()
    header, first = lines[0], lines[1]  # first data row has spend = 0
    late = first.removesuffix(",0") + ",60.62"
    path = tmp_path / "late_float.csv"
    path.write_text("\n".join([header, *[first] * 500, late]) + "\n", encoding="utf-8")
    df = load_hillstrom(path)
    assert df.height == 501


@pytest.mark.data
def test_real_file_matches_t002_measurements() -> None:
    if not REAL_FILE.exists():
        pytest.fail(f"real data missing at {REAL_FILE}; run the download from T-002 first")
    df = load_hillstrom(REAL_FILE)
    validate_standard(df)
    assert df.height == 42_693
    assert int(df["t"].sum()) == 21_387
    treated_rate = df.filter(pl.col("t") == 1)["y"].mean()
    control_rate = df.filter(pl.col("t") == 0)["y"].mean()
    assert treated_rate == pytest.approx(0.008837, abs=1e-6)
    assert control_rate == pytest.approx(0.005726, abs=1e-6)
