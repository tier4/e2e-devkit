"""Run Scene open-loop inference, scoring and report aggregation.

A failed case does not stop the others. The command then exits with code 1 once the report is
complete, and logs which evaluators lost cases.
"""

import argparse
import json
import logging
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

logger = logging.getLogger(__name__)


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
        help="all: infer and score (default); merge: aggregate existing rank results",
    )
    add_run_options(parser)


def run(args: argparse.Namespace) -> int:
    raw = {**job_config(args.config), "output": str(args.output_dir), "device": args.device}
    if args.launch_ranks is not None:
        _validate(raw, args.launch_ranks)  # before any rank starts
        launched = launch_ranks(
            args,
            args.output_dir,
            lambda: _run({**raw, "world_size": args.launch_ranks}, "merge"),
        )
        return launched or _exit_code(json.loads((args.output_dir / "report.json").read_text()))
    info = rank_of(args)
    raw.update(rank=info.rank, world_size=info.world_size)
    report = _run(raw, args.action)
    print_json(report)
    # A rank of several completed its share; the merge answers for the failed cases of all ranks.
    return _exit_code(report) if info.alone or args.action == "merge" else 0


def _exit_code(report: dict[str, Any]) -> int:
    """1 when a case of `report` failed, logging which evaluators lost cases."""
    if not report["errors"]:
        return 0
    logger.error(
        "%d of %d cases failed; each rank's cases.jsonl has their errors",
        report["errors"],
        report["completed"],
    )
    for name, counts in report["evaluator_counts"].items():
        scored, errors, missing = (counts[key] for key in ("scored", "errors", "unavailable"))
        if errors or missing:
            logger.error("%s: %d scored, %d errors, %d unavailable", name, scored, errors, missing)
    return 1


def _validate(settings: dict[str, Any], ranks: int) -> None:
    from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig

    SceneOpenLoopConfig(**{**settings, "rank": 0, "world_size": ranks})
