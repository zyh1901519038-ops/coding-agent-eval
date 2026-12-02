"""Command-line entry point for the mini-agent package."""

import argparse
from collections.abc import Sequence

from mini_agent import __version__


def main(argv: Sequence[str] | None = None) -> int:
    """Print package information and return the process exit code."""
    parser = argparse.ArgumentParser(prog="mini-agent", description="B1 coding agent")
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.parse_args(argv)
    parser.print_help()
    return 0
