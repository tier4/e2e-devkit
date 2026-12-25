"""Run Scene open-loop inference, scoring and report aggregation."""

import argparse
from pathlib import Path
from typing import Any

from e2e_devkit.cli.options import (
    add_run_options,
    job_config,
    launch_ranks,
    output_path,
    print_json,
    rank_of,
)


def _run(settings: dict[str, Any], action: str) -> dict:
    from e2e_devkit.evaluation.open_loop import job
    from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig

    config = SceneOpenLoopConfig(**settings)
    if action == "merge":
        return job.merge(config)
    return job.run(config)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("config", type=Path, help="job config YAML: what runs, not where or how")
    parser.add_argument(
        "--output-dir",
        type=output_path,
        required=True,
        help="directory for records and reports. Use a fresh directory after recording a run.",
    )
    parser.add_argument(
        "--action",
        choices=("all", "merge"),
        default="all",
        help="all: infer and score, and merge the results unless this is one rank of several"
        " (default); merge: aggregate existing rank results",
    )
    add_run_options(parser)


def run(args: argparse.Namespace) -> int:
    raw = {**job_config(args.config), "output": str(args.output_dir), "device": args.device}
    if args.launch_ranks is not None:
        _validate(raw, args.launch_ranks)  # before any rank starts
        return launch_ranks(
            args,
            args.output_dir,
            lambda: _run({**raw, "world_size": args.launch_ranks}, "merge"),
        )
    info = rank_of(args)
    raw.update(rank=info.rank, world_size=info.world_size)
    if args.action == "all":
        _run(raw, "all")
        if not info.alone:
            return 0  # the launcher, or `--action merge`, merges the ranks
    print_json(_run(raw, "merge"))
    return 0


def _validate(settings: dict[str, Any], ranks: int) -> None:
    from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig

    SceneOpenLoopConfig(**{**settings, "rank": 0, "world_size": ranks})
