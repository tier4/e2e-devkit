"""Commands for building and querying the T4 catalog."""

from __future__ import annotations

import argparse
from pathlib import Path

from e2e_devkit.cli.options import add_workers_option, output_path, print_json
from e2e_devkit.database.catalog.publish import DEFAULT_KEEP, DEFAULT_RETENTION_DAYS


def _refuse_dirty(artifact: str) -> None:
    """Refuse, at the command boundary, to build from a dirty working tree.

    Here rather than inside ``catalog.build`` or the list builder: those are
    library calls, and a library has no business judging the caller's working
    tree -- every test that builds a catalog runs in one that is dirty by
    definition. What is being guarded is a human deliberately producing a
    durable artifact, which is exactly what a command is.
    """

    from e2e_devkit.common.provenance import build_provenance, refuse_dirty_tree

    refuse_dirty_tree(build_provenance(tool="t4e2e", argv=[]), artifact=artifact)


def _build(args: argparse.Namespace) -> int:
    from e2e_devkit.database.catalog.build import build

    # Before the scan, not after: a build takes minutes and refusing at the end
    # would waste all of them.
    _refuse_dirty(f"the catalog at {args.output_dir}")
    manifest = build(
        args.root,
        args.output_dir,
        workers=args.workers,
        globs=tuple(args.glob) if args.glob else None,
        exclude=tuple(args.exclude or ()),
        with_sync=args.with_sync,
        boxes=args.boxes,
        tags=tuple(args.tags or ()),
    )
    print(f"published {manifest['rows']['scene']} scenes to {args.output_dir}")
    return 0


def _stats(args: argparse.Namespace) -> int:

    from e2e_devkit.database.catalog.query import open_catalog

    with open_catalog(args.catalog) as catalog:
        print_json(catalog.summary())
    return 0


def _sql(args: argparse.Namespace) -> int:
    from e2e_devkit.cli.database.tsv import print_tsv
    from e2e_devkit.database.catalog.query import open_catalog

    with open_catalog(args.catalog) as catalog:
        if args.store:
            catalog.attach_store(args.store)
        rows = catalog.sql(args.statement, args.params)
        header = (
            None if args.no_header or not rows else catalog.columns(args.statement, args.params)
        )
        print_tsv(rows, header)
    return 0


def _scenes(args: argparse.Namespace) -> int:
    from e2e_devkit.cli.database.tsv import print_tsv
    from e2e_devkit.database.catalog.query import open_catalog

    with open_catalog(args.catalog) as catalog:
        if args.store:
            catalog.attach_store(args.store)
        rows = catalog.scenes(
            columns=args.columns, where=args.where, params=args.params, limit=args.limit or None
        )
        print_tsv(rows)
    return 0


def _check(args: argparse.Namespace) -> int:

    from e2e_devkit.database.catalog.query import open_catalog

    with open_catalog(args.catalog) as catalog:
        report = catalog.check()
    print_json(report)
    return 1 if report["problems"] else 0


def _refresh(args: argparse.Namespace) -> int:
    """Publish a new snapshot using the catalog's recorded build settings."""

    from e2e_devkit.database.catalog.build import build
    from e2e_devkit.database.catalog.publish import read_manifest, resolve

    _refuse_dirty(f"the catalog at {args.catalog}")
    previous = read_manifest(resolve(args.catalog))
    manifest = build(
        Path(previous["root"]),
        args.catalog,
        workers=args.workers,
        globs=None if previous["globs"] is None else tuple(previous["globs"]),
        exclude=tuple(previous["exclude"]),
        with_sync=previous["with_sync"],
        boxes=previous["boxes"],
        tags=tuple(Path(t) for t in previous["tags"]),
    )
    print(
        f"republished {manifest['rows']['scene']} scenes from {previous['root']}; "
        f"the previous version is kept until `t4e2e database catalog prune`"
    )
    return 0


def _prune(args: argparse.Namespace) -> int:
    from e2e_devkit.database.catalog.publish import prune

    removed = prune(args.catalog, keep_days=args.older_than, keep=args.keep)
    for version in removed:
        print(f"removed {version.name}")
    print(f"{len(removed)} version(s) removed")
    return 0


def add_catalog_commands(parser: argparse.ArgumentParser) -> None:
    """Register commands for the Parquet catalog."""
    commands = parser.add_subparsers(dest="catalog_command", metavar="COMMAND", required=True)

    build_cmd = commands.add_parser("build", help="scan a T4 root into a new catalog")
    build_cmd.add_argument("--root", type=Path, required=True, help="T4 dataset root")
    build_cmd.add_argument(
        "--output-dir", type=output_path, required=True, help="where the catalog pointer lives"
    )
    add_workers_option(build_cmd)
    build_cmd.add_argument(
        "--glob",
        action="append",
        help="root-relative pattern narrowing the scan to the directories it names; repeatable. "
        "Without it the whole tree is walked for t4scene/manifest.json",
    )
    build_cmd.add_argument(
        "--exclude",
        action="append",
        help=(
            "root-relative pattern whose scenes are not described at all; repeatable. "
            "Recorded in the manifest."
        ),
    )
    build_cmd.add_argument("--with-sync", action="store_true", help="also measure camera sync")
    build_cmd.add_argument(
        "--tags",
        type=Path,
        action="append",
        metavar="DIR",
        help="a directory of tag set files (*.json, see e2e_devkit.data.t4.tag_sets), laid on the scenes of their vehicle; repeatable. "
        "Without it a data list cannot be filtered by tag",
    )
    build_cmd.add_argument(
        "--boxes",
        default="human",
        choices=("human", "all", "none"),
        help="whose boxes to store: human-labelled scenes', every scene's, or none",
    )
    build_cmd.set_defaults(database_handler=_build)

    stats = commands.add_parser("stats", help="summarize the catalog")
    stats.add_argument("--catalog", type=Path, required=True, help="catalog pointer or version")
    stats.set_defaults(database_handler=_stats)

    sql = commands.add_parser("sql", help="run a SELECT against the catalog")
    sql.add_argument("statement", help="the SQL to run")
    sql.add_argument("params", nargs="*", help="values for the statement's ? placeholders")
    sql.add_argument("--catalog", type=Path, required=True, help="catalog pointer or version")
    sql.add_argument("--store", type=Path, help="also attach the audit store (its verdict view)")
    sql.add_argument("--no-header", action="store_true", help="omit the column-name row")
    sql.set_defaults(database_handler=_sql)

    prune = commands.add_parser(
        "prune",
        help="remove superseded catalog versions",
        description=(
            "A version is removed only when it passes BOTH guards: not among the "
            "--keep newest, AND older than --older-than days. They are separate, "
            "so pruning versions built today needs --older-than 0; --keep alone "
            "will report nothing removed."
        ),
    )
    prune.add_argument("--catalog", type=Path, required=True, help="catalog pointer")
    prune.add_argument(
        "--older-than",
        type=float,
        default=DEFAULT_RETENTION_DAYS,
        help="remove only versions older than this many days; 0 removes regardless of age",
    )
    prune.add_argument(
        "--keep",
        type=int,
        default=DEFAULT_KEEP,
        help="never remove the N newest, whatever --older-than says",
    )
    prune.set_defaults(database_handler=_prune)

    scenes = commands.add_parser("scenes", help="list scenes, one per line")
    scenes.add_argument("--catalog", type=Path, required=True, help="catalog pointer or version")
    scenes.add_argument("--where", help="a predicate over scene, interpolated verbatim")
    scenes.add_argument("--params", nargs="*", default=(), help="values for its ? placeholders")
    scenes.add_argument("--columns", default="scene_dir", help="the select list")
    scenes.add_argument("--limit", type=int, default=50, help="rows to print; 0 for all")
    scenes.add_argument(
        "--store", type=Path, help="attach the audit store (its verdict view) first"
    )
    scenes.set_defaults(database_handler=_scenes)

    check = commands.add_parser("check", help="verify the published files hang together")
    check.add_argument("--catalog", type=Path, required=True, help="catalog pointer or version")
    check.set_defaults(database_handler=_check)

    refresh = commands.add_parser("refresh", help="rescan the tree and publish a new version")
    refresh.add_argument("--catalog", type=Path, required=True, help="catalog pointer")
    add_workers_option(refresh)
    refresh.set_defaults(database_handler=_refresh)
