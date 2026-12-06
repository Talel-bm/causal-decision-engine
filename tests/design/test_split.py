import numpy as np
import polars as pl
import pytest

from cde.design.split import split_fraction, split_pool


def data(n: int = 1000, treated: int = 400) -> pl.DataFrame:
    t = np.zeros(n, dtype=np.int8)
    t[:treated] = 1
    return pl.DataFrame(
        {"X_0": np.arange(n, dtype=float), "t": t, "y": np.zeros(n, dtype=np.int8)}
    ).with_columns(pl.Series("row_id", np.arange(n) * 3 + 7))  # non-contiguous ids


def test_fraction_split_sizes_and_strata() -> None:
    pool, holdout = split_fraction(data(), holdout_frac=0.3, seed=0)
    assert holdout.height == 300
    assert abs(int(holdout["t"].sum()) - 120) <= 1
    assert pool.height == 700
    assert set(pool["row_id"]).isdisjoint(set(holdout["row_id"]))
    assert set(pool["row_id"]) | set(holdout["row_id"]) == set(data()["row_id"])


def test_fraction_split_is_deterministic_and_seed_dependent() -> None:
    a = split_fraction(data(), 0.3, seed=0)[1]["row_id"].to_list()
    b = split_fraction(data(), 0.3, seed=0)[1]["row_id"].to_list()
    c = split_fraction(data(), 0.3, seed=1)[1]["row_id"].to_list()
    assert a == b
    assert a != c


def test_fraction_split_ignores_input_row_order() -> None:
    shuffled = data().sample(fraction=1.0, shuffle=True, seed=5)
    assert (
        split_fraction(shuffled, 0.3, seed=0)[1]["row_id"].to_list()
        == split_fraction(data(), 0.3, seed=0)[1]["row_id"].to_list()
    )


@pytest.mark.parametrize("frac", [0.0, 1.0, -0.1, 1.5])
def test_fraction_out_of_range_is_rejected(frac: float) -> None:
    with pytest.raises(ValueError, match="holdout_frac"):
        split_fraction(data(), frac, seed=0)


def test_pool_split_sizes_and_strata() -> None:
    pool, holdout = split_pool(data(), pool_size=100, seed=0)
    assert pool.height == 100
    assert abs(int(pool["t"].sum()) - 40) <= 1
    assert holdout.height == 900
    assert set(pool["row_id"]).isdisjoint(set(holdout["row_id"]))


def test_pool_split_exact_size_with_awkward_strata() -> None:
    pool, holdout = split_pool(data(n=7, treated=3), pool_size=5, seed=0)
    assert pool.height == 5
    assert holdout.height == 2


@pytest.mark.parametrize("size", [0, 1000, 5000])
def test_pool_size_out_of_range_is_rejected(size: int) -> None:
    with pytest.raises(ValueError, match="pool_size"):
        split_pool(data(), size, seed=0)
