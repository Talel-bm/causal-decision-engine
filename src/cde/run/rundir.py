"""Run directories: results/<run_id>/ with the resolved config, metrics, Qini curves and log."""

import dataclasses
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from cde.config import ExperimentConfig


class RunDirExistsError(FileExistsError):
    """Refuse to overwrite an existing run (SPEC AC-11)."""


def default_run_dir(results_root: Path, name: str) -> Path:
    stamp = datetime.now(UTC).strftime("%Y%m%d-%H%M%S")
    return results_root / f"{name}-{stamp}"


def create_run_dir(path: Path) -> Path:
    if path.exists():
        raise RunDirExistsError(f"run directory {path} already exists; nothing was written")
    path.mkdir(parents=True)
    return path


def _plain(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, list | tuple):
        return [_plain(v) for v in value]
    if isinstance(value, Path):
        return str(value)
    return value


def resolved_config_yaml(cfg: ExperimentConfig) -> str:
    """The config with every default filled in, loadable again by `load_config`."""
    data = _plain(dataclasses.asdict(cfg))
    if data["semisynthetic"] is None:
        del data["semisynthetic"]
    for key in ("holdout_frac", "pool_size"):
        if data["split"][key] is None:
            del data["split"][key]
    if data["dataset"]["path"] is None:
        del data["dataset"]["path"]
    text: str = yaml.safe_dump(data, sort_keys=False)
    return text
