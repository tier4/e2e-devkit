"""Manage the SQLite audit store of audits on scenes.

Every command takes an explicit ``--db`` path. Commands joining the store
to the Parquet catalog also require ``--catalog``.
"""

from __future__ import annotations

import argparse
import logging
import sqlite3
from pathlib import Path
from typing import Any, Dict

from e2e_devkit.cli.options import CliError, at_least, output_path, print_json
from e2e_devkit.database.annotation_audits import (
    DEFAULT_MAX_DISTANCE_M,
    DEFAULT_MAX_EXTENT_M,
    DEFAULT_MIN_EXTENT_M,
)

logger = logging.getLogger(__name__)


def _add_db_argument(parser: argparse.ArgumentParser) -> None:
    """Add the ``--db`` flag every subcommand takes."""
    parser.add_argument(
        "--db",
        type=Path,
        required=True,
        help="SQLite audit store",
    )


# --------------------------------------------------------------------------- #
# Writing
# --------------------------------------------------------------------------- #


def _cmd_init(args: argparse.Namespace) -> int:
    """Create an empty store, or verify the one that is already there."""

    from e2e_devkit.database.audits.connection import init_audits
    from e2e_devkit.database.audits.schema import DDL_DIGEST, SCHEMA_VERSION

    path = args.db
    existed = path.exists()
    init_audits(path)
    logger.info("%s audit store at %s", "verified" if existed else "created", path)
    _emit(
        {
            "db": str(path),
            "created": not existed,
            "schema_version": SCHEMA_VERSION,
            "ddl_digest": DDL_DIGEST,
        }
    )
    return 0


def _cmd_backup(args: argparse.Namespace) -> int:
    """Copy the store, without stopping whoever is writing to it."""

    from e2e_devkit.common.provenance import build_provenance
    from e2e_devkit.database.audits.connection import backup_audits

    path = args.db
    out = backup_audits(path, args.output)
    logger.info("backed up %s to %s", path, out)
    _emit(
        {
            "db": str(path),
            "out": str(out),
            "bytes": out.stat().st_size,
            "integrity_check": "ok",
            "provenance": build_provenance(
                tool="t4e2e database audits backup", argv=getattr(args, "argv", None)
            ),
        }
    )
    return 0


# --------------------------------------------------------------------------- #
# Reading
# --------------------------------------------------------------------------- #


def _cmd_stats(args: argparse.Namespace) -> int:
    """Report row counts and the batches behind them."""

    from e2e_devkit.database.audits.read import audits_summary

    _emit(audits_summary(args.db))
    return 0


def _cmd_sql(args: argparse.Namespace) -> int:
    """Run one read-only statement and print TSV."""

    from e2e_devkit.database.audits.connection import open_audits

    conn = open_audits(args.db)
    try:
        rows = conn.execute(args.statement, args.params).fetchall()
    except sqlite3.Error as error:
        # A rejected write and a misspelled column are both user errors, and a
        # traceback here would read like a devkit bug.
        raise CliError(f"{type(error).__name__}: {error}") from error
    finally:
        conn.close()
    from e2e_devkit.cli.database.tsv import print_tsv

    print_tsv(rows, None if args.no_header or not rows else rows[0].keys())
    return 0


def _cmd_reconcile(args: argparse.Namespace) -> int:
    """Report the authored rows one catalog can no longer resolve."""

    from e2e_devkit.database.reconcile import reconcile_audits

    report = reconcile_audits(args.db, args.catalog)
    if args.json:
        _emit(report)
    else:
        _print_reconciliation(report)
    # Default reports rather than fails: someone reading the store's health wants
    # the numbers, and a CI gate says --strict.
    return 1 if (args.strict and report["orphaned"]) else 0


#: Orphans printed before the report says how many it is not printing.
_MAX_SHOWN = 20


def _print_reconciliation(report: Dict[str, Any]) -> None:
    """Print the report human-first."""
    print(f"{report['db']} vs {report['catalog']} (catalog built {report['catalog_built_at']})")
    print(
        f"  scene_audit   {report['rows']} rows, {report['resolved']} resolved, "
        f"{report['orphaned']} on paths this catalog does not hold"
    )
    for orphan in report["orphans"][:_MAX_SHOWN]:
        print(
            f"  {orphan['scene_dir']}\n    {orphan['rows']} audit row(s): "
            f"{', '.join(orphan['kinds'])}"
        )
    if len(report["orphans"]) > _MAX_SHOWN:
        print(f"  ... and {len(report['orphans']) - _MAX_SHOWN} more; --json for all of them")
    if not report["orphaned"]:
        print("  every verdict's scene_dir resolves in this catalog")


# --------------------------------------------------------------------------- #
# Dispatch
# --------------------------------------------------------------------------- #


def _emit(summary: Dict[str, Any]) -> None:
    """Print the JSON summary object every command ends with."""
    print_json(summary)


def _cmd_audit_geometry(args: argparse.Namespace) -> int:
    """Flag scenes whose annotation boxes sit implausibly far from the ego."""

    from e2e_devkit.database.annotation_audits import (
        DEFAULT_MAX_DISTANCE_M,
        audit_annotation_geometry,
    )

    limit = DEFAULT_MAX_DISTANCE_M if args.max_distance_m is None else args.max_distance_m
    summary = audit_annotation_geometry(args.db, args.catalog, max_distance_m=limit)
    if not args.json:  # the listing; --json keeps every flagged scene in the summary
        scenes = summary.pop("scenes")
        print(
            f"{summary['boxes_flagged']:,} of {summary['boxes_checked']:,} boxes sit more than "
            f"{limit:g} m from their ego pose, across {summary['scenes_flagged']} scene(s)"
        )
        for row in sorted(scenes, key=lambda r: -float(r["worst_m"]))[:20]:
            print(
                f"  {row['scene_dir']}\n"
                f"    {row['n_implausible']:,} of {row['n_boxes']:,} boxes, "
                f"{row['n_tracks']} track(s), worst {float(row['worst_m']):.3g} m"
            )
        if len(scenes) > 20:
            print(f"  ... and {len(scenes) - 20} more; --json for all of them")
        if not scenes:
            print("  nothing flagged")
    _emit(summary)
    return 0


def _cmd_audit_extent(args: argparse.Namespace) -> int:
    """Flag scenes with boxes no object could be that size."""

    from e2e_devkit.database.annotation_audits import (
        DEFAULT_MAX_EXTENT_M,
        DEFAULT_MIN_EXTENT_M,
        audit_annotation_extent,
    )

    summary = audit_annotation_extent(
        args.db,
        args.catalog,
        max_extent_m=DEFAULT_MAX_EXTENT_M if args.max_extent_m is None else args.max_extent_m,
        min_extent_m=DEFAULT_MIN_EXTENT_M if args.min_extent_m is None else args.min_extent_m,
    )
    if not args.json:  # the listing; --json keeps every flagged scene in the summary
        scenes = summary.pop("scenes")
        print(
            f"{summary['boxes_flagged']:,} of {summary['boxes_checked']:,} boxes are outside a "
            f"plausible size, across {summary['scenes_flagged']} scene(s)"
        )
        for row in sorted(scenes, key=lambda r: -int(r["n_implausible"]))[:20]:
            print(
                f"  {row['scene_dir']}\n"
                f"    {row['n_implausible']:,} of {row['n_boxes']:,} boxes, "
                f"largest {float(row['largest_m']):.3g} m, smallest {float(row['smallest_m']):.3g} m"
            )
        if len(scenes) > 20:
            print(f"  ... and {len(scenes) - 20} more; --json for all of them")
        if not scenes:
            print("  nothing flagged")
    _emit(summary)
    return 0


def add_audits_commands(parser: argparse.ArgumentParser) -> None:
    """Register commands for the authored SQLite store."""
    commands = parser.add_subparsers(dest="audits_command", metavar="COMMAND", required=True)

    parser = commands.add_parser(
        "extent",
        help="flag boxes no object could be that size",
        description=(
            "Record which scenes carry boxes outside any plausible size. "
            "Independent of the distance check: a box can fail either one alone."
        ),
    )
    _add_db_argument(parser)
    parser.add_argument("--catalog", required=True, type=Path, help="published Parquet catalog")
    parser.add_argument(
        "--max-extent-m",
        type=at_least(0, float),
        default=None,
        help=f"longest side; default {DEFAULT_MAX_EXTENT_M:g}",
    )
    parser.add_argument(
        "--min-extent-m",
        type=at_least(0, float),
        default=None,
        help=f"shortest side; default {DEFAULT_MIN_EXTENT_M:g}",
    )
    parser.add_argument("--json", action="store_true", help="print the summary alone")
    parser.set_defaults(database_handler=_cmd_audit_extent)

    parser = commands.add_parser(
        "geometry",
        help="flag boxes implausibly far from the ego",
        description=(
            "Record which scenes carry annotation boxes too far from the ego that "
            "observed them. Reads the catalog, writes verdicts to the store; it "
            "never rewrites or drops a box, because the catalog's job is to report "
            "what the source says and this one's is to say somebody checked."
        ),
    )
    _add_db_argument(parser)
    parser.add_argument("--catalog", required=True, type=Path, help="published Parquet catalog")
    parser.add_argument(
        "--max-distance-m",
        type=at_least(0, float),
        default=None,
        help=f"how far a box may sit from its ego pose; default {DEFAULT_MAX_DISTANCE_M:g} (LiDAR reaches ~100-200 m)",
    )
    parser.add_argument("--json", action="store_true", help="print the summary alone")
    parser.set_defaults(database_handler=_cmd_audit_geometry)

    parser = commands.add_parser(
        "backup",
        help="online snapshot of the store, integrity-checked",
        description=(
            "Take a consistent online snapshot of the store and integrity_check "
            "it. Safe to run while an import is committing."
        ),
    )
    _add_db_argument(parser)
    parser.add_argument("--output", required=True, type=output_path, help="where to write the copy")
    parser.set_defaults(database_handler=_cmd_backup)

    parser = commands.add_parser(
        "init",
        help="create the store, or verify an existing one",
        description=(
            "Create the authoritative audit store. Idempotent: an existing "
            "store is verified and left exactly as it is."
        ),
    )
    _add_db_argument(parser)
    parser.set_defaults(database_handler=_cmd_init)

    parser = commands.add_parser(
        "reconcile",
        help="verdicts on scenes the catalog no longer holds",
        description=(
            "Report verdicts whose scene_dir the catalog does not hold: a verdict on a "
            "path that was renamed or removed goes on applying to nothing, silently. "
            "Reports only."
        ),
    )
    _add_db_argument(parser)
    parser.add_argument("--catalog", required=True, type=Path, help="published Parquet catalog")
    parser.add_argument(
        "--strict", action="store_true", help="exit 1 on any orphan instead of reporting it"
    )
    parser.add_argument("--json", action="store_true", help="print the summary as JSON only")
    parser.set_defaults(database_handler=_cmd_reconcile)

    parser = commands.add_parser(
        "sql",
        help="run one read-only query, TSV to stdout",
        description=(
            "Run one read-only query against the store and print TSV. The "
            "connection has query_only = 1 forced on: writes go through the "
            "write API, which is what makes every row name its source."
        ),
    )
    parser.add_argument("statement", help="the SQL to run")
    parser.add_argument("params", nargs="*", help="values for the statement's ? placeholders")
    _add_db_argument(parser)
    parser.add_argument("--no-header", action="store_true", help="omit the column-name row")
    parser.set_defaults(database_handler=_cmd_sql)

    parser = commands.add_parser(
        "stats",
        help="row counts and the batches behind them",
        description="Row counts per table, and one line per tool that wrote batches.",
    )
    _add_db_argument(parser)
    parser.set_defaults(database_handler=_cmd_stats)
