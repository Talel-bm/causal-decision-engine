import subprocess
import sys


def run_cde(*args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [sys.executable, "-m", "cde", *args],
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )


def test_cli_version_in_subprocess() -> None:
    result = run_cde("--version")
    assert result.returncode == 0
    assert result.stdout.strip() == "cde 0.1.0"


def test_cli_unknown_flag_exits_2_with_usage() -> None:
    result = run_cde("--no-such-flag")
    assert result.returncode == 2
    assert "usage: cde" in result.stderr
