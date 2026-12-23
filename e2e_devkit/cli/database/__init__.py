"""Manage the Parquet catalog of T4 scenes and the SQLite store of audits on them."""

import argparse
import sqlite3

from e2e_devkit.cli.database.audits import add_audits_commands
from e2e_devkit.cli.database.catalog import add_catalog_commands
from e2e_devkit.cli.options import CliError


def run(args: argparse.Namespace) -> int:
    try:
        return int(args.database_handler(args))
    except (OSError, RuntimeError, sqlite3.Error) as error:
        raise CliError(str(error)) from error


def add_arguments(parser: argparse.ArgumentParser) -> None:
    commands = parser.add_subparsers(dest="database_command", metavar="COMMAND", required=True)
    catalog = commands.add_parser("catalog", help="build and query the Parquet catalog of scenes")
    add_catalog_commands(catalog)
    audits = commands.add_parser("audits", help="manage the store of audits on scenes")
    add_audits_commands(audits)
