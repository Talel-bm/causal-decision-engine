"""Command-line entry point for `cde`."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from cde import __version__
from cde.config import ConfigError, load_config
from cde.data import fetch as fetch_mod
from cde.data.criteo import prepare_criteo
from cde.data.registry import DATASETS
from cde.data.schema import DatasetNotFoundError
from cde.run.rundir import (
    RunDirExistsError,
    create_run_dir,
    default_run_dir,
    resolved_config_yaml,
)
from cde.run.runner import run_experiment
from cde.sim.logging_policy import SimulatorError
from cde.sim.semisynthetic import SemisyntheticError

EXIT_USAGE = 2


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cde",
        description="Causal decision engine: uplift models and off-policy evaluation.",
    )
    parser.add_argument("--version", action="version", version=f"cde {__version__}")
    commands = parser.add_subparsers(dest="command")

    data = commands.add_parser("data", help="download and prepare datasets")
    data_commands = data.add_subparsers(dest="data_command", required=True)
    fetch = data_commands.add_parser("fetch", help="download a dataset and verify its SHA-256")
    fetch.add_argument("name", choices=sorted(DATASETS))
    fetch.add_argument("--root", type=Path, default=Path("data"), help="data folder")

    run = commands.add_parser("run", help="run one experiment config end to end")
    run.add_argument("config", type=Path)
    run.add_argument("--data-root", type=Path, default=Path("data"))
    run.add_argument("--results", type=Path, default=Path("results"), help="results folder")
    run.add_argument("--out", type=Path, help="run directory (default: results/<name>-<time>)")

    report = commands.add_parser("report", help="rebuild the figures of a finished run")
    report.add_argument("run_dir", type=Path)
    return parser


def run_report(run_dir: Path) -> int:
    from cde.report.figures import build_report  # matplotlib only when reporting

    try:
        paths = build_report(run_dir)
    except FileNotFoundError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    for path in paths:
        print(path)
    return 0


def run_config(config: Path, data_root: Path, results: Path, out: Path | None) -> int:
    """Exit 0 when every learner ran, 1 when some failed, 2 for bad input (nothing run)."""
    try:
        cfg = load_config(config)
        run_dir = create_run_dir(out or default_run_dir(results, cfg.name))
    except (ConfigError, RunDirExistsError, OSError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    (run_dir / "config.yaml").write_text(resolved_config_yaml(cfg), encoding="utf-8")
    with (run_dir / "run.log").open("w", encoding="utf-8") as log_file:

        def log(line: str) -> None:
            print(line)
            log_file.write(line + "\n")
            log_file.flush()

        try:
            result = run_experiment(cfg, data_root, log=log)
        except (DatasetNotFoundError, SimulatorError, SemisyntheticError) as exc:
            log(f"error: {exc}")
            print(f"error: {exc}", file=sys.stderr)
            return EXIT_USAGE
        result.metrics.write_parquet(run_dir / "metrics.parquet")
        result.qini.write_parquet(run_dir / "qini.parquet")
        result.propensity.write_parquet(run_dir / "propensity.parquet")
        log(f"wrote {run_dir}")
    return 1 if result.failed else 0


def run_fetch(name: str, root: Path) -> int:
    try:
        path = fetch_mod.fetch(name, root, download=fetch_mod.http_download)
        if name == "criteo":
            path = prepare_criteo(path, root / "processed" / "criteo.parquet")
    except OSError as exc:  # includes ChecksumError and network errors
        print(f"error: {exc}", file=sys.stderr)
        return EXIT_USAGE
    print(path)
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:  # argparse exits for --version, --help and usage errors
        return exc.code if isinstance(exc.code, int) else 0
    if args.command == "data" and args.data_command == "fetch":
        return run_fetch(args.name, args.root)
    if args.command == "run":
        return run_config(args.config, args.data_root, args.results, args.out)
    if args.command == "report":
        return run_report(args.run_dir)
    parser.print_help()
    return 0
