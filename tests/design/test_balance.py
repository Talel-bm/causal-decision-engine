import numpy as np
import polars as pl
import pytest

from cde.design.balance import check_balance


def frame(x0: np.ndarray, x1: np.ndarray, t: np.ndarray) -> pl.DataFrame:
    return pl.DataFrame(
        {
            "X_0": x0,
            "X_1": x1,
            "t": t.astype(np.int8),
            "y": np.zeros(len(t), dtype=np.int8),
            "row_id": np.arange(len(t)),
        }
    )


def test_coin_flip_assignment_is_balanced() -> None:
    rng = np.random.default_rng(0)
    x0, x1 = rng.normal(size=10_000), rng.exponential(size=10_000)
    report = check_balance(frame(x0, x1, rng.integers(0, 2, size=10_000)))
    assert report.status == "balanced"
    assert report.max_abs_smd < 0.1
    assert set(report.table["feature"].to_list()) == {"X_0", "X_1"}
    assert report.treated_share == pytest.approx(0.5, abs=0.02)


def test_threshold_assignment_is_imbalanced_and_names_feature() -> None:
    rng = np.random.default_rng(1)
    x0, x1 = rng.normal(size=10_000), rng.normal(size=10_000)
    report = check_balance(frame(x0, x1, (x0 > 0).astype(int)))
    assert report.status == "IMBALANCED"
    smd = dict(zip(report.table["feature"], report.table["smd"], strict=True))
    assert abs(smd["X_0"]) > 1
    assert abs(smd["X_1"]) < 0.1
    assert report.worst_feature == "X_0"


def test_known_smd_value() -> None:
    # treated X_0 = [1, 3] (mean 2, var 2); control X_0 = [0, 0] (mean 0, var 0)
    # SMD = (2 - 0) / sqrt((2 + 0) / 2) = 2
    df = frame(np.array([1.0, 3.0, 0.0, 0.0]), np.zeros(4), np.array([1, 1, 0, 0]))
    smd = dict(zip(*check_balance(df).table.select("feature", "smd"), strict=True))
    assert smd["X_0"] == pytest.approx(2.0)
    assert smd["X_1"] == 0.0  # constant feature in both arms


def test_constant_but_different_feature_is_infinite_imbalance() -> None:
    df = frame(np.array([1.0, 1.0, 0.0, 0.0]), np.zeros(4), np.array([1, 1, 0, 0]))
    report = check_balance(df)
    assert report.status == "IMBALANCED"
    assert report.max_abs_smd == float("inf")


def test_one_empty_arm_is_an_error() -> None:
    df = frame(np.zeros(3), np.zeros(3), np.array([1, 1, 1]))
    with pytest.raises(ValueError, match="no control rows"):
        check_balance(df)


@pytest.mark.data
def test_real_datasets_are_balanced() -> None:
    from pathlib import Path

    from cde.data.criteo import load_criteo
    from cde.data.hillstrom import load_hillstrom

    root = Path(__file__).parents[2] / "data"
    hillstrom = check_balance(load_hillstrom(root / "raw" / "hillstrom" / "hillstrom.csv"))
    assert hillstrom.status == "balanced"
    assert hillstrom.max_abs_smd == pytest.approx(0.0086, abs=1e-4)
    criteo = check_balance(load_criteo(root / "processed" / "criteo.parquet"))
    assert criteo.status == "balanced"
    assert criteo.worst_feature == "X_f3"
    assert criteo.max_abs_smd == pytest.approx(0.0488, abs=1e-4)
