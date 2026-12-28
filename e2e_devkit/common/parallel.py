"""Worker processes: how many, how they start, and what every one of them sets up."""

from __future__ import annotations

import math
import multiprocessing
import os
from collections.abc import Callable, Iterable, Sequence
from concurrent.futures import ProcessPoolExecutor
from typing import Any

RANKS_SHARING_CPUS = "E2E_DEVKIT_RANKS_SHARING_CPUS"
"""The environment variable in which `LocalDistributedLauncher` tells a rank how many ranks run on its CPUs."""


def usable_cpus() -> int:
    """The number of CPUs this process may keep busy, at least 1.

    This is its affinity (which Slurm, cgroups and `LocalDistributedLauncher` set), not the
    machine's. It is the process's equal share of them when other ranks run on the same CPUs:
    those of a `LocalDistributedLauncher` on one GPU, or of an external launcher that does not pin
    (torchrun sets `LOCAL_WORLD_SIZE`). The share is rounded up:
    rounded down, the CPUs that the ranks cannot divide evenly would stay idle, while a few threads
    more than CPUs cost little.
    """
    sharing = int(os.environ.get(RANKS_SHARING_CPUS, os.environ.get("LOCAL_WORLD_SIZE", "1")))
    return math.ceil(len(os.sched_getaffinity(0)) / sharing)


def worker_init() -> None:
    """One CPU thread per worker process: the pool is the parallelism."""
    import torch

    torch.set_num_threads(1)


def _start(initializer: Callable[..., Any] | None, initargs: Iterable[Any]) -> None:
    worker_init()
    if initializer is not None:
        initializer(*initargs)


def process_pool(
    workers: int,
    initializer: Callable[..., Any] | None = None,
    initargs: Iterable[Any] = (),
) -> ProcessPoolExecutor:
    """A pool of `workers` spawned processes, each running `worker_init` and then `initializer(*initargs)`.

    The processes are spawned, never forked: a fork after numpy, torch or file readers are imported
    can hang or share state.
    """
    return ProcessPoolExecutor(
        workers,
        mp_context=multiprocessing.get_context("spawn"),
        initializer=_start,
        initargs=(initializer, tuple(initargs)),
    )


def parallel_map(fn: Callable[[Any], Any], items: Sequence[Any], workers: int) -> list[Any]:
    """``[fn(item) for item in items]``, run in `workers` spawned processes.

    With one worker or fewer than two items, it runs in this process.
    """
    if workers <= 1 or len(items) < 2:
        return [fn(item) for item in items]
    with process_pool(workers) as pool:
        return list(pool.map(fn, items, chunksize=max(1, len(items) // (workers * 8))))
