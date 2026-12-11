import subprocess
import sys
from pathlib import Path

import pytest
import yaml

from cde.cli import main

ROOT = Path(__file__).parents[2]
SMOKE = ROOT / "configs" / "smoke.yaml"
FIGURES = {"error_vs_gamma.png", "value_vs_budget.png", "qini.png", "propensity.png"}


@pytest.fixture(scope="module")
def finished_run(tmp_path_factory: pytest.TempPathFactory) -> Path:
    tmp = tmp_path_factory.mktemp("report")
    raw = yaml.safe_load(SMOKE.read_text(encoding="utf-8"))
    raw["dataset"]["n_rows"] = 3000
    raw["ope"]["bootstrap"] = 20
    raw["crossfit_folds"] = 2
    raw["simulator"]["min_rows"] = 300
    config = tmp / "c.yaml"
    config.write_text(yaml.safe_dump(raw), encoding="utf-8")
    out = tmp / "run"
    assert main(["run", str(config), "--out", str(out)]) == 0
    return out


def test_report_writes_four_png_figures(finished_run: Path) -> None:
    assert main(["report", str(finished_run)]) == 0
    figures = finished_run / "figures"
    assert {p.name for p in figures.iterdir()} == FIGURES
    for name in FIGURES:
        assert (figures / name).read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"
        assert (figures / name).stat().st_size > 10_000


def test_report_never_fits_or_imports_a_model(finished_run: Path) -> None:
    code = (
        "import sys; from pathlib import Path; from cde.report.figures import build_report; "
        f"build_report(Path(r'{finished_run}')); "
        "print(sorted(m for m in sys.modules if m.split('.')[0] in ('lightgbm', 'sklearn')))"
    )
    result = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True, timeout=120
    )
    assert result.stdout.strip() == "[]"


def test_report_on_a_folder_without_results_exits_2(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    assert main(["report", str(tmp_path)]) == 2
    assert "metrics.parquet" in capsys.readouterr().err


def test_many_panels_wrap_into_rows_of_three(tmp_path: Path) -> None:
    import matplotlib.image as mpimg
    import polars as pl

    from cde.report.figures import propensity_histograms

    gammas = [0.0, 0.5, 1.0, 2.0, 4.0]
    rows = [
        {
            "mode": "real",
            "seed": 0,
            "gamma": g,
            "bin_low": b / 20,
            "bin_high": (b + 1) / 20,
            "count": 1,
        }
        for g in gammas
        for b in range(20)
    ]
    path = propensity_histograms(pl.DataFrame(rows), tmp_path / "p.png")
    height, width = mpimg.imread(path).shape[:2]
    assert width < 3.5 * 5.2 * 150  # at most 3 panels side by side (5.2 in per panel, 150 dpi)
    assert height > 2 * 4 * 150 * 0.9  # the 5 panels need 2 rows
