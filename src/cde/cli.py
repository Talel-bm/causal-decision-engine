"""Command-line entry point for `cde`."""

import argparse
from collections.abc import Sequence

from cde import __version__


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="cde",
        description="Causal decision engine: uplift models and off-policy evaluation.",
    )
    parser.add_argument("--version", action="version", version=f"cde {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the CLI and return a process exit code."""
    parser = build_parser()
    try:
        parser.parse_args(argv)
    except SystemExit as exc:  # argparse exits for --version, --help and usage errors
        return exc.code if isinstance(exc.code, int) else 0
    parser.print_help()
    return 0
