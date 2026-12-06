"""Command-line entry point for `cde`."""

import argparse
import sys
from collections.abc import Sequence
from pathlib import Path

from cde import __version__
from cde.data import fetch as fetch_mod
from cde.data.criteo import prepare_criteo
from cde.data.registry import DATASETS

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
    return parser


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
    parser.print_help()
    return 0
