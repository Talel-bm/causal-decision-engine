"""Download a pinned dataset into the local cache and verify its SHA-256."""

import hashlib
import shutil
import urllib.request
from collections.abc import Callable
from pathlib import Path

from cde.data.registry import DATASETS, DatasetSpec

Downloader = Callable[[str, Path], None]


class ChecksumError(OSError):
    """A downloaded file does not match its pinned SHA-256."""


def sha256_of(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def http_download(url: str, dest: Path) -> None:
    request = urllib.request.Request(url, headers={"User-Agent": "cde-dataset-fetch"})
    with urllib.request.urlopen(request, timeout=60) as response, dest.open("wb") as out:
        shutil.copyfileobj(response, out, length=1 << 20)


def raw_path(name: str, root: Path, spec: DatasetSpec | None = None) -> Path:
    spec = spec or DATASETS[name]
    return root / "raw" / name / spec.filename


def fetch(
    name: str,
    root: Path,
    *,
    spec: DatasetSpec | None = None,
    download: Downloader | None = None,
) -> Path:
    """Return the verified local file for `name`, downloading it if absent or corrupt."""
    spec = spec or DATASETS[name]
    target = raw_path(name, root, spec)
    if target.exists() and sha256_of(target) == spec.sha256:
        return target
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".part")
    try:
        (download or http_download)(spec.url, partial)
        actual = sha256_of(partial)
        if actual != spec.sha256:
            raise ChecksumError(
                f"checksum mismatch for {name}: expected {spec.sha256}, got {actual}. "
                "The download was deleted."
            )
        partial.replace(target)
    finally:
        partial.unlink(missing_ok=True)
    return target
