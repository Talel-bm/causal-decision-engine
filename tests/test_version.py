import pytest

from cde import __version__
from cde.cli import main


def test_version_flag_prints_version_and_returns_zero(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == f"cde {__version__}"


def test_package_version_is_0_1_0() -> None:
    assert __version__ == "0.1.0"
