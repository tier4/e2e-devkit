"""Build a T4 data list from a catalog (``t4e2e datalist``).

Selection and manifests live in database.catalog.selection and database.catalog.datalist.
This command owns arguments, build logs and output files. The scene index supplies the
dataset root; ``--where`` selects scenes with a SQL predicate, ``--hold-out`` drops the
scenes of other lists, ``--include-tag`` / ``--exclude-tag`` select windows by tag.

Usage::

    t4e2e datalist \\
        --catalog /path/to/catalog \\
        --store /path/to/audits.sqlite \\
        --where "scene_dir NOT IN (SELECT scene_dir FROM verdict
                 WHERE kind = 'route_integrity' AND verdict <> 'clean')" \\
        --hold-out /path/to/validation.json \\
        --camera-names CAM_FRONT CAM_FRONT_LEFT CAM_FRONT_RIGHT \\
        --output /path/to/train.json
"""

from __future__ import annotations

import argparse
import json
import logging
from contextlib import contextmanager, nullcontext
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, Iterator

from e2e_devkit.cli.options import CliError, add_workers_option, output_path
from e2e_devkit.common.artifact_io import write_text_atomic
from e2e_devkit.common.provenance import build_provenance, format_provenance, refuse_dirty_tree
from e2e_devkit.data.t4.constants import (
    ANNOTATION_SETTINGS,
    DEFAULT_CENTER_STRIDE,
    DEFAULT_MAX_EGO_ACCEL,
    GREEN_WAIT_LAUNCH_HORIZON_S,
    ROUTE_START_LAUNCH_WITHIN_S,
    TAG_SCOPES,
)
from e2e_devkit.data.t4.datalists import AnchorDataList
from e2e_devkit.data.t4.report import describe_data_list
from e2e_devkit.data.t4.temporal import TemporalSpec

logger = logging.getLogger(__name__)

_DEFAULT_TEMPORAL = TemporalSpec()


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "--catalog",
        type=Path,
        required=True,
        metavar="PATH",
        help="the catalog to select from. The catalog records its dataset root.",
    )
    parser.add_argument(
        "--hold-out",
        action="append",
        default=[],
        type=Path,
        metavar="LIST",
        help="a data list whose scenes are left out of this one; repeatable. "
        "Its path and sha256 are recorded in the list",
    )
    parser.add_argument(
        "--purpose",
        default="train",
        choices=("train", "validation"),
        help="record the list's purpose",
    )
    parser.add_argument(
        "--where",
        default=None,
        help=(
            "a SQL predicate over the scene table (and the store's "
            '`verdict` view with --store), e.g. "speed_max > 5"; every scene when omitted'
        ),
    )
    parser.add_argument(
        "--store",
        type=Path,
        default=None,
        metavar="PATH",
        help="audit store whose newest verdicts --where can read as the view `verdict`",
    )
    parser.add_argument("--output", required=True, type=output_path, help="output data-list path")
    parser.add_argument(
        "--include-tag",
        action="append",
        default=[],
        metavar="KEY:VALUE",
        help="keep windows whose scope an interval with this tag overlaps; repeatable, "
        "every one must be met (by the same interval or not)",
    )
    parser.add_argument(
        "--exclude-tag",
        action="append",
        default=[],
        metavar="KEY:VALUE",
        help="drop windows whose scope an interval with this tag overlaps; repeatable",
    )
    parser.add_argument(
        "--tag-scope",
        choices=TAG_SCOPES,
        default="current",
        help="which part of the window the tag filters inspect (default: %(default)s)",
    )
    parser.add_argument(
        "--history-seconds",
        type=float,
        default=_DEFAULT_TEMPORAL.history_seconds,
        help="history span before the current frame (default: %(default)s)",
    )
    parser.add_argument(
        "--future-seconds",
        type=float,
        default=_DEFAULT_TEMPORAL.future_seconds,
        help="future span after the current frame (default: %(default)s)",
    )
    parser.add_argument(
        "--hz",
        type=int,
        default=_DEFAULT_TEMPORAL.hz,
        help="model rate; must divide the 10 Hz source rate (default: %(default)s)",
    )
    parser.add_argument(
        "--center-stride",
        type=int,
        default=DEFAULT_CENTER_STRIDE,
        help="Scene rows between consecutive centres (default: %(default)s = 0.5 s)",
    )
    parser.add_argument(
        "--center-pair-period",
        type=int,
        default=None,
        help="keep the first two of every N accepted centres instead of all of "
        "them. Extended comfort needs one predecessor a planning cycle earlier, "
        "which a full-stride list buys for every row -- at N times the windows. "
        "Pairs keep one comfort sample per two rows and shrink the list by N/2 "
        "(default: keep every centre)",
    )
    parser.add_argument(
        "--camera-names",
        nargs="+",
        required=True,
        help="the ordered camera channels the list carries, each one a channel of the "
        "catalog, or 'none' for a list with no camera contract. The order is part "
        "of a model's camera contract",
    )
    parser.add_argument(
        "--require-cameras",
        nargs="*",
        default=None,
        help="cameras a window must have an image for; 'none' requires nothing, "
        "omitted means the resolved --camera-names. Which frames of the window "
        "are checked is --require-camera-steps",
    )
    parser.add_argument(
        "--require-camera-steps",
        choices=("center", "history"),
        default="center",
        help="frames of the window --require-cameras is checked at: 'center' "
        "builds a list for an agent that reads the current frame only, 'history' "
        "for one that reads a camera at every history step. A history-reading "
        "agent on a 'center' list gets image=None at the steps that were never "
        "checked (default: %(default)s)",
    )
    parser.add_argument(
        "--require-lidar-steps",
        nargs="+",
        type=int,
        default=None,
        help="history steps (-1 is the current row) whose row must carry its own LiDAR "
        "sweep, e.g. -1 -6 -11",
    )
    parser.add_argument(
        "--annotations",
        choices=sorted(ANNOTATION_SETTINGS),
        default="none",
        help="agent annotations a list guarantees: none (ego-only supervision), "
        "current (the current row's boxes) or future (the current and every future "
        "row's, which the official PDM scorer needs). Under current and future, "
        "scenes without annotations are skipped (default: %(default)s)",
    )
    parser.add_argument("--max-scenes", type=int, default=None, help="stop after N scenes")
    parser.add_argument(
        "--limit-per-scene", type=int, default=None, help="keep at most N rows per scene"
    )
    # On by default, for the same reason the build log is: the windows it drops
    # are ones no vehicle drove, and a list that silently contains them teaches
    # a teleport. 0 turns the gate off for a build that wants the raw corpus.
    parser.add_argument(
        "--max-ego-accel",
        type=float,
        default=DEFAULT_MAX_EGO_ACCEL,
        metavar="M_PER_S2",
        help=(
            "drop windows spanning an ego-pose step-to-step acceleration above "
            f"this (default {DEFAULT_MAX_EGO_ACCEL:g} m/s^2, about 3 g; 0 disables)"
        ),
    )
    # Off by default: it needs the Scene's route_start array, and a
    # validation list must keep every window the vehicle recorded.
    parser.add_argument(
        "--drop-route-start-waits",
        action="store_true",
        help=(
            "drop windows standing still at the route start that do not set off within "
            f"{ROUTE_START_LAUNCH_WITHIN_S:g} s (the wait depends on nothing the planner sees)"
        ),
    )
    add_workers_option(parser)
    parser.add_argument(
        "--drop-green-light-waits",
        action="store_true",
        help=(
            "drop windows stopped at a green route light, straight path clear of road users, "
            f"that set off after {ROUTE_START_LAUNCH_WITHIN_S:g} s but within "
            f"{GREEN_WAIT_LAUNCH_HORIZON_S:g} s (the driver's reaction delay)"
        ),
    )
    # Off by default, like --drop-route-start-waits: it needs the Scene's
    # post_goal array.
    parser.add_argument(
        "--drop-post-goal",
        action="store_true",
        help="drop windows whose centre is at or after the route's goal (the route is done there)",
    )
    # On by default and opt-out rather than opt-in.  A flag people have to
    # remember is a flag that is missing from the one build somebody later needs
    # to reproduce; the sidecar is small next to the list it explains.
    parser.add_argument(
        "--no-build-log",
        dest="build_log",
        action="store_false",
        help="do not write the build log",
    )
    parser.add_argument(
        "--build-log",
        dest="build_log_path",
        type=Path,
        default=None,
        metavar="PATH",
        help="write the build log here instead of "
        "<output directory>/logs/<output stem>.<timestamp>.build.log",
    )


def build(args: argparse.Namespace) -> AnchorDataList:
    """Translate command options and build the list."""
    from e2e_devkit.database.catalog.datalist import build_catalog_data_list
    from e2e_devkit.database.catalog.selection import DataListBuildConfig, DataListBuildError

    config = DataListBuildConfig(
        camera_names=args.camera_names,
        temporal=TemporalSpec(
            history_seconds=args.history_seconds,
            future_seconds=args.future_seconds,
            hz=args.hz,
        ),
        purpose=args.purpose,
        require_cameras=args.require_cameras,
        require_camera_steps=args.require_camera_steps,
        center_stride=args.center_stride,
        center_pair_period=args.center_pair_period,
        max_scenes=args.max_scenes,
        limit_per_scene=args.limit_per_scene,
        max_ego_accel=args.max_ego_accel,
        drop_route_start_waits=args.drop_route_start_waits,
        drop_green_light_waits=args.drop_green_light_waits,
        drop_post_goal=args.drop_post_goal,
        require_lidar_steps=args.require_lidar_steps,
        annotations=args.annotations,
        include_tags=args.include_tag,
        exclude_tags=args.exclude_tag,
        tag_scope=args.tag_scope,
    )
    try:
        return build_catalog_data_list(
            args.catalog,
            config,
            where=args.where,
            store=args.store,
            hold_out=args.hold_out,
            workers=args.workers,
        )
    except (DataListBuildError, RuntimeError) as error:
        raise CliError(str(error)) from error


def build_log_path(out: Path, started: datetime) -> Path:
    """
    :param out: the data list about to be written.
    :param started: when the build began.  Not when it finished: the header is
        written before the build runs so a build that dies halfway still leaves
        a file naming the devkit that died, and a finish time would leave that
        case unnamed.
    :return: the log that will describe how the list was built.
    """
    return out.parent / "logs" / f"{out.stem}.{started:%Y%m%dT%H%M%SZ}.build.log"


@contextmanager
def _build_log(path: Path, record: Dict[str, Any]) -> Iterator[None]:
    """Tee this build's logging into a sidecar beside the list.

    The header goes down before the build starts, not after it finishes, so a
    build that dies halfway still leaves a file saying which devkit died and on
    what command.  That is the case where the provenance is worth most.

    :param path: the sidecar to write.
    :param record: provenance for the header.
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    header = format_provenance(record)
    write_text_atomic(
        path,
        f"=== t4-e2e data list build ===\n{header}\n\n--- builder output ---\n",
    )
    handler = logging.FileHandler(path, mode="a", encoding="utf-8")
    handler.setFormatter(logging.Formatter("%(asctime)s %(levelname)s %(message)s"))

    # The devkit's own logger, not the root: ``basicConfig`` is a no-op once
    # anything else has configured logging, so a build driven from a harness
    # that got there first would leave the root at WARNING and the sidecar
    # holding a header and nothing else.  An empty log is worse than no log --
    # it looks like a build that found nothing to say.  Raising the level here
    # is scoped to the devkit and restored on the way out, so a caller's own
    # logging configuration survives the build unchanged.  What is printed keeps
    # the level that was asked for (``-q``, ``-v``): the root's handlers drop
    # what the package only passes on for the sidecar.
    package = logging.getLogger("e2e_devkit")
    previous, asked = package.level, package.getEffectiveLevel()
    printing = [(printer, printer.level) for printer in logging.getLogger().handlers]
    package.setLevel(min(asked, logging.INFO))
    for printer, level in printing:
        printer.setLevel(max(level, asked))
    package.addHandler(handler)
    try:
        yield
    finally:
        package.removeHandler(handler)
        package.setLevel(previous)
        for printer, level in printing:
            printer.setLevel(level)
        handler.close()


def run(args: argparse.Namespace) -> int:
    record = build_provenance(tool="t4e2e datalist", argv=["t4e2e", *args.argv])
    # A list outlives the tree it was built from, and every score is read
    # against one. A commit that does not describe the code makes the list
    # impossible to rebuild.
    refuse_dirty_tree(record, artifact=str(args.output))

    started = datetime.now(timezone.utc)
    log_path = args.build_log_path or build_log_path(args.output, started)
    with _build_log(log_path, record) if args.build_log else nullcontext():
        data_list = build(args)
        if not data_list.rows:
            logger.error("no windows survived the filters; nothing written")
            return 1
        path = data_list.write(args.output, tool="t4e2e datalist", provenance=record)
        logger.info("wrote %s", path)

    if args.build_log:
        with log_path.open("a", encoding="utf-8") as sidecar:
            sidecar.write(f"\n--- resulting list ---\n{describe_data_list(data_list)}\n")
            sidecar.write(f"size           : {path.stat().st_size} bytes\n")
            sidecar.write(f"finished       : {datetime.now(timezone.utc).isoformat()}\n")

    print(
        json.dumps(
            {
                "out": str(path),
                "n_scenes": len(data_list.scene_dirs),
                "n_rows": len(data_list.rows),
                "camera_names": data_list.manifest["camera_names"],
                # bool is an int in Python, and a policy flag would read as a count.
                "dropped": {
                    key: value
                    for key, value in data_list.manifest["filter"].items()
                    if type(value) is int and value
                },
            },
            indent=2,
        )
    )
    return 0
