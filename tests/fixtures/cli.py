"""Parsed arguments of a command, as the one argparse tree gives them."""

import argparse
from collections.abc import Sequence

from e2e_devkit.cli import build_parser


def parse(command: str, argv: Sequence[str]) -> argparse.Namespace:
    """The arguments `argv` give `command`."""
    return build_parser().parse_args([command, *argv])


def datalist_args(argv: Sequence[str]) -> argparse.Namespace:
    """`datalist` arguments, serial unless ``--workers`` says otherwise.

    A spawned pool costs seconds of imports that a three-scene build never earns back.
    """
    return parse("datalist", ["--workers", "1", *argv])
