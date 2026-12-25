"""What every command shares: failing, printing JSON, the run options and option-value parsers.

A job's config file says what the job is; options say where and how it runs: its output,
its device and its ranks (``RUN_KEYS``). A command writing a directory takes ``--output-dir``,
one writing a file ``--output``.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, NoReturn, Optional

from e2e_devkit.common.errors import DevkitError
from e2e_devkit.common.launch import RankInfo

if TYPE_CHECKING:
    import torch


class CliError(DevkitError):
    """A refusal of the command line itself: a bad option or combination of options."""


def fail(message: str) -> NoReturn:
    """Refuse the command with `message`."""
    raise CliError(message)


def print_json(value: Any) -> None:
    """Print `value` as JSON, indented and key-sorted."""
    print(json.dumps(value, indent=2, sort_keys=True, default=str))


def output_path(text: str) -> Path:
    """The value of ``--output`` or ``--output-dir``; empty is refused, since ``Path("")`` is the
    current directory, which a command would then write into or clear."""
    if not text.strip():
        raise argparse.ArgumentTypeError("must name a path, not be empty")
    return Path(text)


def at_least(minimum: int, kind: type[int] | type[float] = int) -> Callable[[str], float]:
    """The type of an option that takes a finite number of `kind`, `minimum` or more; the parser refuses anything else."""

    def number(text: str) -> float:
        value = kind(text)
        if not minimum <= value < math.inf:
            finite = " and finite" if kind is float else ""
            raise argparse.ArgumentTypeError(f"must be at least {minimum}{finite}, not {text}")
        return value

    number.__name__ = kind.__name__  # argparse names it: "invalid int value"
    return number


def add_device_option(parser: argparse.ArgumentParser, default: Optional[str] = "auto") -> None:
    """Add `--device`, the one place a device is named: a torch device, resolved by `device_of`."""
    parser.add_argument(
        "--device",
        default=default,
        help="a torch device: auto (this process's GPU when CUDA is available, else the CPU), cpu, cuda or cuda:N",
    )


def device_of(args: argparse.Namespace) -> torch.device:
    """The device `--device` names, refused before any work starts when it cannot be used."""
    from e2e_devkit.common.devices import resolve_device

    try:
        return resolve_device(args.device)
    except ValueError as error:
        raise CliError(str(error)) from error


def add_rank_options(parser: argparse.ArgumentParser) -> None:
    """Add `--rank` and `--world-size`, defaulting to the rank a launcher gave this process."""
    info = RankInfo.from_environment()
    parser.add_argument("--rank", type=int, default=info.rank)
    parser.add_argument("--world-size", type=int, default=info.world_size)


def rank_of(args: argparse.Namespace) -> RankInfo:
    """The rank `--rank` and `--world-size` name, with whether a launcher started this process."""
    environment = RankInfo.from_environment()
    try:
        return RankInfo(args.rank, args.world_size, environment.local_rank, environment.launched)
    except ValueError as error:
        raise CliError(str(error)) from error


#: What a job's options give and its config file may not: where and how it runs.
RUN_KEYS = ("output", "device", "rank", "world_size")


def job_config(path: Path) -> dict:
    """The job config at `path`, refused when it names where or how the job runs (`RUN_KEYS`)."""
    from e2e_devkit.common.artifact_io import read_config

    raw = read_config(path)
    if clash := sorted(set(RUN_KEYS) & raw.keys()):
        fail(
            f"{clash} come from the command's options (--output-dir or --output, --device,"
            " --rank, --world-size) or the launcher, not the config"
        )
    return raw


def add_run_options(parser: argparse.ArgumentParser) -> None:
    """Add `--device`, `--rank`, `--world-size` and `--launch-ranks`, the options of every command that runs ranks."""
    add_device_option(parser)
    add_rank_options(parser)
    parser.add_argument(
        "--launch-ranks",
        type=at_least(1),
        default=None,
        help="launch this many ranks, one per visible GPU, and merge them into --output-dir",
    )


def add_workers_option(parser: argparse.ArgumentParser) -> None:
    """Add `--workers`, the number of worker processes (default: the usable CPUs)."""
    from e2e_devkit.common.parallel import usable_cpus

    parser.add_argument(
        "--workers", type=at_least(1), default=usable_cpus(), help="default: usable CPUs"
    )


def parse_named_paths(specs: Sequence[str], option: str) -> Dict[str, Path]:
    """The `NAME=PATH` values of a repeatable option, each name once."""
    named: Dict[str, Path] = {}
    for spec in specs:
        name, separator, path = spec.partition("=")
        if not separator or not name or not path or name in named:
            raise CliError(f"each {option} must be a unique NAME=PATH")
        named[name] = Path(path)
    return named


def launch_ranks(args: argparse.Namespace, output_dir: Path, merge: Any) -> int:
    """Run `args.launch_ranks` ranks of the command `args.command`, then call `merge()`.

    Each rank gets the arguments the command was given (`args.argv`, as `main` records them)
    without `--launch-ranks`, plus the `-v`/`-q` flags (`args.log_flags`). Rank r sees only the
    r-th entry of `CUDA_VISIBLE_DEVICES` (or of the visible GPUs), so a GPU listed k times runs
    k ranks. With no GPU visible the ranks run on the CPU. Rank logs and the launch status are
    under `output_dir/orchestration`.
    """
    import os

    import torch

    from e2e_devkit.common.launch import LocalDistributedLauncher, launch_command

    ranks = args.launch_ranks
    given = argparse.ArgumentParser(add_help=False)
    given.add_argument("--rank")
    given.add_argument("--world-size")
    if any(v is not None for v in vars(given.parse_known_args(args.argv)[0]).values()):
        fail("--launch-ranks gives every rank its own --rank and --world-size; do not pass them")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    devices = [d.strip() for d in visible.split(",") if d.strip()] if visible else []
    devices = devices or [str(index) for index in range(torch.cuda.device_count())]
    if devices and len(devices) < ranks:
        fail(f"--launch-ranks {ranks} needs {ranks} GPUs, {len(devices)} visible")
    # Without a GPU the ranks run on the CPU, as "auto" does.
    launcher = LocalDistributedLauncher(output_dir, world_size=ranks, devices=devices or None)
    result = launcher.run(
        launch_command(
            args.command, [*_without_option(args.argv[1:], "--launch-ranks"), *args.log_flags]
        ),
        merge=merge,
    )
    print_json(result.as_dict())
    return 0 if result.succeeded else 1


def _without_option(argv: Sequence[str], option: str) -> list[str]:
    """`argv` without `option` and its value."""
    out, skip = [], False
    for item in argv:
        if skip:
            skip = False
        elif item == option:
            skip = True
        elif not item.startswith(f"{option}="):
            out.append(item)
    return out


def exit_with(error: DevkitError) -> int:
    """Print `error` as the command's failure and return its exit code."""
    print(f"t4e2e: error: {error}", file=sys.stderr)
    return 2
