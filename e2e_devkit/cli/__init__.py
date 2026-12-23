"""Select windows of recorded drives, and evaluate and simulate planners on them.

Every command is the module (or package) in this package named after it, ``-`` read as ``_``,
with two functions: ``add_arguments(parser)`` declares its options and ``run(args)`` does the
work and returns the exit code. The first line of the module's docstring is the command's help;
the rest is its description. ``COMMANDS`` names them; ``--help`` at any level lists what is
actually there, and a smoke test walks the tree, so a command that stops working stops the suite.
A command translates its options into one library call; what it computes lives in the library.

Command modules import what they need inside ``run``, so building the tree pays for importing
nothing heavy and needs no optional extra; a command that needs an extra says which when it runs.
"""

from __future__ import annotations

import argparse
import logging
import sys
from importlib import import_module
from typing import Optional, Sequence

from e2e_devkit.cli.options import exit_with
from e2e_devkit.common.errors import DevkitError
from e2e_devkit.common.extras import MissingExtra

__all__ = ["COMMANDS", "build_parser", "main"]

#: Every command, in the order ``--help`` lists them.
COMMANDS = (
    "database",
    "datalist",
    "evaluate-scene-open-loop",
    "evaluate",
    "evaluate-closed-loop",
    "evaluate-carla",
    "evaluate-executed-scenes",
    "closed-loop-report",
    "store-executed-scenes",
    "measure-latency",
    "visualize",
)


def command_module(name: str) -> str:
    """The module of this package that implements command `name`."""
    return f"{__name__}.{name.replace('-', '_')}"


def build_parser() -> argparse.ArgumentParser:
    """:return: the whole command tree."""

    parser = argparse.ArgumentParser(prog="t4e2e", description=__doc__.splitlines()[0])
    parser.add_argument("-v", "--verbose", action="store_true", help="log at DEBUG (default INFO)")
    parser.add_argument("-q", "--quiet", action="store_true", help="log warnings and errors only")
    subs = parser.add_subparsers(dest="command", metavar="COMMAND")
    for name in COMMANDS:
        command = import_module(command_module(name))
        doc = (command.__doc__ or name).strip()
        sub = subs.add_parser(
            name,
            help=doc.splitlines()[0],
            description=doc,
            formatter_class=argparse.RawDescriptionHelpFormatter,
        )
        command.add_arguments(sub)
        sub.set_defaults(handler=command.run)
    _no_abbreviations(parser)
    return parser


def _no_abbreviations(parser: argparse.ArgumentParser) -> None:
    """Refuse abbreviated long options in ``parser`` and every subcommand.

    Each option has one spelling, so a prefix of an option's name is refused, not matched.
    """
    parser.allow_abbrev = False
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for sub in action.choices.values():
                _no_abbreviations(sub)


def _configure_logging(raw: Sequence[str]) -> tuple[list[str], list[str]]:
    """Configure logging from the `-v` and `-q` anywhere in `raw`.

    Return `raw` without them, and the flags that were given, which a relaunch passes on.
    """
    flags = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    flags.add_argument("-v", "--verbose", action="store_true")
    flags.add_argument("-q", "--quiet", action="store_true")
    known, rest = flags.parse_known_args(raw)
    logging.basicConfig(
        level=logging.WARNING if known.quiet else logging.DEBUG if known.verbose else logging.INFO,
        format="%(asctime)s %(levelname)s %(name)s: %(message)s",
    )
    return rest, [flag for flag, given in (("-v", known.verbose), ("-q", known.quiet)) if given]


def main(argv: Optional[Sequence[str]] = None) -> int:
    """Entry point. :return: the process exit code."""

    raw, log_flags = _configure_logging(list(argv) if argv is not None else sys.argv[1:])
    try:
        parser = build_parser()
        args = parser.parse_args(raw)
        handler = getattr(args, "handler", None)
        if handler is None:
            parser.print_help()
            return 0
        args.log_flags = log_flags
        args.argv = raw  # a command that relaunches itself (`--launch-ranks`) or records its command line reads it
        return int(handler(args) or 0)
    except DevkitError as error:
        return exit_with(error)
    except MissingExtra as missing:
        print(missing, file=sys.stderr)
        return 2
