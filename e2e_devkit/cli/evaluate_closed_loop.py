"""Roll a Driver out in closed loop, judge every rollout and write the report.

The config is built by e2e_devkit.evaluation.closed_loop.job.build_job.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from e2e_devkit.cli.options import (
    add_run_options,
    device_of,
    job_config,
    launch_ranks,
    output_path,
    print_json,
    rank_of,
)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("config", type=Path, help="job config YAML")
    parser.add_argument("--output-dir", type=output_path, default=Path("closed_loop"))
    add_run_options(parser)
    parser.add_argument(
        "--timing",
        action="store_true",
        help="time each stage, synchronising the GPU around it, and write <output-dir>/timing_<rank>.json",
    )


def run(args: argparse.Namespace) -> int:
    """Roll out one rank's share of the job's routes; a lone process merges its output into the report.

    With `--launch-ranks`, launch that many ranks instead and merge theirs.
    """
    from e2e_devkit.common.timing import StageTimer
    from e2e_devkit.evaluation.closed_loop.job import build_job, merge_ranks, run_rank

    config = job_config(args.config)  # before any rank starts
    if args.launch_ranks is not None:
        launched = launch_ranks(
            args,
            args.output_dir,
            lambda: merge_ranks(
                [args.output_dir / f"rank-{rank}" for rank in range(args.launch_ranks)],
                args.output_dir / "merged",
            ),
        )
        return launched or _exit_code(args.output_dir / "merged")
    info = rank_of(args)
    device = device_of(args)
    timer = StageTimer(args.timing, device)
    source, rules = build_job(config, str(device))
    rank_dir = info.directory(args.output_dir)
    run_rank(source, rules, rank_dir, info.rank, info.world_size, timer=timer)
    if args.timing:
        print(timer.write(rank_dir / f"timing_{info.rank}.json"), flush=True)
    if not info.alone:
        return 0
    report = merge_ranks([rank_dir], rank_dir)
    print_json(report["all"])
    return _exit_code(rank_dir)


def _exit_code(merged: Path) -> int:
    """1 when the merged `failures.csv` lists any route."""
    return 0 if (merged / "failures.csv").read_text().count("\n") == 1 else 1
