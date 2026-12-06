import hashlib
from pathlib import Path

import pytest

from cde.cli import main
from cde.data import fetch as fetch_mod
from cde.data.fetch import ChecksumError, fetch
from cde.data.registry import DATASETS, DatasetSpec

PAYLOAD = b"recency,visit\n1,0\n"
GOOD = DatasetSpec(
    url="https://example.invalid/tiny.csv",
    filename="tiny.csv",
    sha256=hashlib.sha256(PAYLOAD).hexdigest(),
)


def writer(payload: bytes, calls: list[str]) -> fetch_mod.Downloader:
    def download(url: str, dest: Path) -> None:
        calls.append(url)
        dest.write_bytes(payload)

    return download


def test_registry_pins_both_datasets() -> None:
    assert DATASETS["hillstrom"].sha256.startswith("0e5893329d8b")
    assert DATASETS["criteo"].sha256.startswith("2716e1bf0fd1")
    assert "huggingface.co/datasets/criteo/criteo-uplift" in DATASETS["criteo"].url


def test_fetch_downloads_verifies_and_caches(tmp_path: Path) -> None:
    calls: list[str] = []
    path = fetch("tiny", tmp_path, spec=GOOD, download=writer(PAYLOAD, calls))
    assert path == tmp_path / "raw" / "tiny" / "tiny.csv"
    assert path.read_bytes() == PAYLOAD
    again = fetch("tiny", tmp_path, spec=GOOD, download=writer(PAYLOAD, calls))
    assert again == path
    assert calls == [GOOD.url]  # second call served from cache


def test_checksum_mismatch_deletes_file_and_raises(tmp_path: Path) -> None:
    with pytest.raises(ChecksumError, match="checksum mismatch"):
        fetch("tiny", tmp_path, spec=GOOD, download=writer(b"tampered", []))
    assert list((tmp_path / "raw" / "tiny").iterdir()) == []


def test_corrupt_cached_file_is_downloaded_again(tmp_path: Path) -> None:
    cached = tmp_path / "raw" / "tiny" / "tiny.csv"
    cached.parent.mkdir(parents=True)
    cached.write_bytes(b"corrupt")
    calls: list[str] = []
    fetch("tiny", tmp_path, spec=GOOD, download=writer(PAYLOAD, calls))
    assert calls == [GOOD.url]
    assert cached.read_bytes() == PAYLOAD


def test_cli_fetch_checksum_mismatch_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(DATASETS, "hillstrom", GOOD)
    monkeypatch.setattr(fetch_mod, "http_download", writer(b"tampered", []))
    code = main(["data", "fetch", "hillstrom", "--root", str(tmp_path)])
    assert code == 2
    err = capsys.readouterr().err
    assert "checksum mismatch" in err
    assert "Traceback" not in err


def test_cli_fetch_network_error_exits_2(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    def offline(url: str, dest: Path) -> None:
        raise OSError("could not resolve host")

    monkeypatch.setitem(DATASETS, "hillstrom", GOOD)
    monkeypatch.setattr(fetch_mod, "http_download", offline)
    assert main(["data", "fetch", "hillstrom", "--root", str(tmp_path)]) == 2
    assert "could not resolve host" in capsys.readouterr().err


def test_cli_fetch_ok_prints_path(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setitem(DATASETS, "hillstrom", GOOD)
    monkeypatch.setattr(fetch_mod, "http_download", writer(PAYLOAD, []))
    assert main(["data", "fetch", "hillstrom", "--root", str(tmp_path)]) == 0
    assert "tiny.csv" in capsys.readouterr().out
