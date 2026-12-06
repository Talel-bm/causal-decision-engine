import subprocess
import sys
import time
from pathlib import Path

import polars as pl
import pytest
import yaml

from cde.cli import main
from cde.config import load_config

ROOT = Path(__file__).parents[1]
SMOKE = ROOT / "configs" / "smoke.yaml"


def tiny_config(tmp_path: Path, **overrides: object) -> Path:
    raw = yaml.safe_load(SMOKE.read_text(encoding="utf-8"))
    raw |= {"modes": ["real"], "learners": ["t"], "crossfit_folds": 2}
    raw["dataset"]["n_rows"] = 2000
    raw["simulator"]["gammas"] = [2.0]
    raw["simulator"]["min_rows"] = 200  # 2000 rows keep ~700 logged rows at gamma=2
    raw["ope"]["bootstrap"] = 20
    raw |= overrides
    path = tmp_path / "tiny.yaml"
    path.write_text(yaml.safe_dump(raw), encoding="utf-8")
    return path


def test_run_writes_all_outputs(tmp_path: Path) -> None:
    out = tmp_path / "run1"
    assert main(["run", str(tiny_config(tmp_path)), "--out", str(out)]) == 0
    assert {p.name for p in out.iterdir()} == {
        "config.yaml",
        "metrics.parquet",
        "qini.parquet",
        "propensity.parquet",
        "run.log",
    }
    metrics = pl.read_parquet(out / "metrics.parquet")
    assert metrics.height > 0
    assert "balance: balanced" in (out / "run.log").read_text(encoding="utf-8")


def test_resolved_config_round_trips(tmp_path: Path) -> None:
    config = tiny_config(tmp_path)
    out = tmp_path / "run"
    assert main(["run", str(config), "--out", str(out)]) == 0
    assert load_config(out / "config.yaml") == load_config(config)


def test_same_config_identical_metrics(tmp_path: Path) -> None:
    config = tiny_config(tmp_path)
    assert main(["run", str(config), "--out", str(tmp_path / "a")]) == 0
    assert main(["run", str(config), "--out", str(tmp_path / "b")]) == 0
    a = pl.read_parquet(tmp_path / "a" / "metrics.parquet")
    b = pl.read_parquet(tmp_path / "b" / "metrics.parquet")
    assert a.equals(b)


def test_unknown_key_exits_2_with_suggestion(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = yaml.safe_load(tiny_config(tmp_path).read_text(encoding="utf-8"))
    raw["simulator"]["gama"] = raw["simulator"].pop("gammas")
    bad = tmp_path / "bad.yaml"
    bad.write_text(yaml.safe_dump(raw), encoding="utf-8")
    assert main(["run", str(bad), "--out", str(tmp_path / "never")]) == 2
    err = capsys.readouterr().err
    assert "simulator.gama" in err
    assert "gammas" in err
    assert not (tmp_path / "never").exists()


def test_existing_output_dir_exits_2_and_writes_nothing(tmp_path: Path) -> None:
    out = tmp_path / "taken"
    out.mkdir()
    (out / "keep.txt").write_text("mine", encoding="utf-8")
    assert main(["run", str(tiny_config(tmp_path)), "--out", str(out)]) == 2
    assert [p.name for p in out.iterdir()] == ["keep.txt"]


def test_missing_dataset_exits_2_naming_fetch(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config = tiny_config(tmp_path, dataset={"name": "hillstrom", "path": str(tmp_path / "no.csv")})
    assert main(["run", str(config), "--out", str(tmp_path / "r")]) == 2
    err = capsys.readouterr().err
    assert "cde data fetch hillstrom" in err
    assert "Traceback" not in err


@pytest.mark.slow
def test_smoke_config_in_a_subprocess_under_60_seconds(tmp_path: Path) -> None:
    start = time.perf_counter()
    result = subprocess.run(
        [sys.executable, "-m", "cde", "run", str(SMOKE), "--out", str(tmp_path / "smoke")],
        capture_output=True,
        text=True,
        timeout=120,
        check=False,
        cwd=ROOT,
    )
    elapsed = time.perf_counter() - start
    assert result.returncode == 0, result.stderr
    assert elapsed < 60, f"smoke run took {elapsed:.1f} s (SPEC AC-12)"
    print(f"smoke run: {elapsed:.1f} s")
