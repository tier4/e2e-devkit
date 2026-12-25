"""Ranks of one run: who a process is, its share of the work, how ranks are launched and checked.

A launcher gives each rank process `RANK`, `WORLD_SIZE` and `LOCAL_RANK` (the names torchrun uses)
and, for a GPU rank, `CUDA_VISIBLE_DEVICES`. `RankInfo.from_environment` reads them back, and
`common.devices.resolve_device` is the only consumer of the device.
"""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from itertools import groupby
from pathlib import Path
from typing import Any, Optional, TypeVar

from e2e_devkit.common.artifact_io import check_stamp, stamp, write_json_atomic
from e2e_devkit.common.parallel import RANKS_SHARING_CPUS
from e2e_devkit.common.provenance import devkit_stamp
from e2e_devkit.common.validation import require_rank

T = TypeVar("T")

#: Settings that decide where and how a run executes, never what it computes: no part of a run's
#: identity (its content fingerprint), whether they sit in a config or among a command's options.
EXECUTION_SETTINGS = frozenset(
    {
        "device",
        "launch_ranks",
        "map_workers",
        "output",
        "output_dir",
        "rank",
        "scoring_batch_size",
        "timing",
        "world_size",
    }
)

RANK_RECORD_FORMAT = "t4.rank-record"
RANK_RECORD_VERSION = 2

# What a terminal or a scheduler sends to end a run. The ranks have process groups of their own,
# so these reach only the launcher.
_STOP_SIGNALS = (signal.SIGHUP, signal.SIGINT, signal.SIGQUIT, signal.SIGTERM)
_STOP_GRACE_S = 10.0  # between SIGTERM and SIGKILL, for the ranks of a stopped run


@dataclass(frozen=True)
class RankInfo:
    """A process's rank of `world_size`, and whether a launcher started it.

    A launched process leaves the merge of the ranks to the launcher.
    """

    rank: int = 0
    world_size: int = 1
    local_rank: int = 0
    launched: bool = False

    def __post_init__(self) -> None:
        require_rank(self.rank, self.world_size)

    @classmethod
    def from_environment(cls, environ: Mapping[str, str] | None = None) -> RankInfo:
        """The rank a launcher set in `RANK`, `WORLD_SIZE` and `LOCAL_RANK`.

        Without `WORLD_SIZE` it is a lone process: rank 0 of 1, not launched.
        """
        environ = os.environ if environ is None else environ
        if "WORLD_SIZE" not in environ:
            return cls()
        rank = int(environ["RANK"])
        return cls(rank, int(environ["WORLD_SIZE"]), int(environ.get("LOCAL_RANK", rank)), True)

    @property
    def alone(self) -> bool:
        """Whether this process is the whole run: it merges its own output."""
        return self.world_size == 1 and not self.launched

    def directory(self, output_dir: Path) -> Path:
        """Where this rank writes: `output_dir` for a lone process, else `output_dir/rank-<rank>`.

        The merge gathers the rank directories.
        """
        return output_dir if self.alone else output_dir / f"rank-{self.rank}"


def shard_bounds(total: int, rank: int, world_size: int) -> tuple[int, int]:
    """The `(start, count)` of `rank`'s contiguous part of `total` items.

    Counts differ by at most one; the first `total % world_size` ranks take the extra item.
    """
    rank, world_size = require_rank(rank, world_size)
    base, extra = divmod(total, world_size)
    return rank * base + min(rank, extra), base + (rank < extra)


def shard(
    items: Sequence[T],
    rank: int,
    world_size: int,
    group: Callable[[T], Any] | None = None,
) -> list[T]:
    """`rank`'s part of `items`: the one sharding rule, contiguous.

    Without `group` it is `shard_bounds`' slice. With `group` (a sortable key, such as a
    recording's map and name) the items are first ordered by it, equal keys keeping their order,
    and a group is never split. Each group goes to the rank its midpoint item falls in, so a rank's
    groups are adjacent (recordings of one map together) and the load follows the even share as
    closely as whole groups allow.
    """
    if group is None:
        start, count = shard_bounds(len(items), rank, world_size)
        return list(items[start : start + count])
    rank, world_size = require_rank(rank, world_size)
    groups = [list(run) for _, run in groupby(sorted(items, key=group), key=group)]
    total = sum(map(len, groups))
    mine, seen = [], 0
    for run in groups:
        if (seen + len(run) // 2) * world_size // total == rank:
            mine += run
        seen += len(run)
    return mine


# ---- launching -------------------------------------------------------------------------------


@dataclass(frozen=True)
class RankLaunch:
    """Outcome of one launched rank; `log_path` is relative to the output directory."""

    rank: int
    status: str  # "completed" or "failed"
    returncode: Optional[int]
    started_at: str
    finished_at: str
    duration_s: float
    log_path: str
    error: Optional[str] = None


@dataclass(frozen=True)
class DistributedLaunchResult:
    """Outcome of one launch; `run_id` only labels it (a run's identity is its content fingerprint)."""

    run_id: str
    status: str  # "completed" or "failed"
    world_size: int
    ranks: tuple[RankLaunch, ...]
    merge_error: Optional[str] = None
    stopped_by: Optional[str] = None  # the name of the signal that stopped the launcher

    @property
    def succeeded(self) -> bool:
        return self.status == "completed"

    def as_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "status": self.status,
            "world_size": self.world_size,
            "merge_error": self.merge_error,
            "stopped_by": self.stopped_by,
            "ranks": [asdict(rank) for rank in self.ranks],
        }


def cpu_share(rank: int, world_size: int) -> set[int]:
    """The CPUs that rank `rank` of `world_size` local ranks runs on.

    The shares are disjoint and contiguous slices of this process's allowed CPUs, as
    `shard_bounds` splits them. With more ranks than CPUs, a CPU is shared round-robin.
    """
    allowed = sorted(os.sched_getaffinity(0))
    start, count = shard_bounds(len(allowed), rank, world_size)
    return set(allowed[start : start + count]) or {allowed[rank % len(allowed)]}


@contextmanager
def _handling(handler: Callable[[int, object], None]) -> Iterator[None]:
    """`handler` for the `_STOP_SIGNALS` until the block ends. An ignored signal stays ignored."""
    former = {
        number: signal.signal(number, handler)
        for number in _STOP_SIGNALS
        if signal.getsignal(number) not in (None, signal.SIG_IGN)
    }
    try:
        yield
    finally:
        for number, previous in former.items():
            signal.signal(number, previous)


def _signal_group(process: subprocess.Popen, number: int) -> bool:
    """Send `number` to the process group of `process`; False when the group has no process left."""
    try:
        os.killpg(process.pid, number)
    except ProcessLookupError:
        return False
    return True


def _stop_groups(processes: Sequence[subprocess.Popen]) -> None:
    """End each process group: SIGTERM, then SIGKILL for what still runs after `_STOP_GRACE_S`."""
    for process in processes:
        _signal_group(process, signal.SIGTERM)
    deadline = time.monotonic() + _STOP_GRACE_S
    # `poll` reaps an ended rank; its group then lasts only as long as a child of it does.
    while time.monotonic() < deadline and any(
        process.poll() is None or _signal_group(process, 0) for process in processes
    ):
        time.sleep(0.05)
    for process in processes:
        _signal_group(process, signal.SIGKILL)
        process.wait()


class LocalDistributedLauncher:
    """Run `command` once per rank with `RANK`, `WORLD_SIZE` and `LOCAL_RANK` set.

    When `devices` is given, rank r sees only `devices[r]` (`CUDA_VISIBLE_DEVICES`); a device
    listed k times runs k ranks. Every rank is pinned to its CPUs (`rank_cpus`); ranks that share
    them are told how many they are, so `usable_cpus()` in a rank is its own share of the job's
    CPUs. After every rank succeeded, `merge()` runs. Rank logs and the final status are under
    `output_dir/orchestration`.

    Each rank runs in a process group of its own. A SIGHUP, SIGINT, SIGQUIT or SIGTERM ends the
    groups (the ranks and their children), is named in the status (`stopped_by`), and then goes to
    the handler the caller had. `run` handles signals, so call it from the main thread.
    """

    def __init__(
        self,
        output_dir: str | Path,
        *,
        world_size: int,
        devices: Optional[Sequence[str]] = None,
    ) -> None:
        if devices is not None and len(devices) < world_size:
            raise ValueError(f"{world_size} ranks need {world_size} devices, {len(devices)} given")
        self.output_dir = Path(output_dir).resolve()
        self.world_size = world_size
        self.devices = devices
        self.run_id = f"run-{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}-{os.getpid()}"

    def run(
        self, command: Sequence[str], *, merge: Optional[Callable[[], Any]] = None
    ) -> DistributedLaunchResult:
        status_dir = self.output_dir / "orchestration"
        status_dir.mkdir(parents=True, exist_ok=True)
        stops: list[int] = []
        merging = False

        def stop(number: int, _frame: object) -> None:
            stops.append(number)
            if merging:  # the merge runs in this process: interrupt it, as Ctrl-C does
                raise KeyboardInterrupt

        with _handling(stop):
            ranks = self._run_ranks(command, stops)
            merge_error = None
            succeeded = not stops and all(rank.status == "completed" for rank in ranks)
            if succeeded and merge is not None:
                try:
                    merging = True
                    merge()
                except (Exception, KeyboardInterrupt) as error:
                    merge_error, succeeded = f"{type(error).__name__}: {error}", False
                finally:
                    merging = False
            result = DistributedLaunchResult(
                self.run_id,
                "completed" if succeeded else "failed",
                self.world_size,
                ranks,
                merge_error,
                signal.Signals(stops[0]).name if stops else None,
            )
            write_json_atomic(status_dir / "run.json", result.as_dict())
        if stops:  # the ranks are gone: let the signal do what it would have done
            signal.raise_signal(stops[0])
        return result

    def _ranks_sharing_device(self, rank: int) -> list[int]:
        """`rank` and the other ranks on its device."""
        if self.devices is None:
            return [rank]
        return [r for r in range(self.world_size) if self.devices[r] == self.devices[rank]]

    def rank_cpus(self, rank: int) -> set[int]:
        """The CPUs `rank` runs on: its `cpu_share`, and those of the ranks sharing its device.

        A rank runs no more threads than its share has CPUs (`usable_cpus()`), but they may run on
        any CPU of the pool, so a rank that waits for the device leaves its CPUs to the others.
        """
        sharing = self._ranks_sharing_device(rank)
        return set().union(*(cpu_share(other, self.world_size) for other in sharing))

    def _environment(self, rank: int, cpus: set[int]) -> dict[str, str]:
        """The variables `rank`, which runs on `cpus`, gets beside this process's."""
        sharing = len(self._ranks_sharing_device(rank))
        environment = {
            RANKS_SHARING_CPUS: str(sharing),
            "RANK": str(rank),
            "WORLD_SIZE": str(self.world_size),
            "LOCAL_RANK": str(rank),
        }
        if self.devices is not None:
            environment["CUDA_VISIBLE_DEVICES"] = self.devices[rank]
        # Torch counts its threads from the affinity, which is all the ranks' CPUs.
        if sharing > 1 and "OMP_NUM_THREADS" not in os.environ:
            environment["OMP_NUM_THREADS"] = str(max(1, len(cpus) // sharing))
        return environment

    def _log_path(self, rank: int) -> Path:
        return self.output_dir / "orchestration" / f"rank-{rank}.log"

    def _start_rank(self, rank: int, command: Sequence[str]) -> subprocess.Popen:
        """Start `rank` in a process group of its own, which its children join."""
        cpus = self.rank_cpus(rank)
        # The rank inherits the CPU affinity of the thread that starts it. Setting it here, not in
        # a `preexec_fn`, keeps the child from running Python between fork and exec, which can
        # deadlock in a threaded parent.
        inherited = os.sched_getaffinity(0)
        try:
            os.sched_setaffinity(0, cpus)
            with self._log_path(rank).open("w", encoding="utf-8") as log:
                return subprocess.Popen(
                    list(command),
                    env={**os.environ, **self._environment(rank, cpus)},
                    stdin=subprocess.DEVNULL,  # reading the terminal would suspend the rank
                    stdout=log,
                    stderr=subprocess.STDOUT,
                    process_group=0,
                )
        finally:
            os.sched_setaffinity(0, inherited)

    def _run_ranks(self, command: Sequence[str], stops: list[int]) -> tuple[RankLaunch, ...]:
        """Every rank's outcome, once all have ended. A signal in `stops` ends those that run."""
        outcomes: dict[int, RankLaunch] = {}
        running: dict[int, tuple[subprocess.Popen, str, float]] = {}
        groups: list[subprocess.Popen] = []  # the ranks whose process group may have processes
        try:
            for rank in range(self.world_size):
                started, clock = datetime.now(timezone.utc).isoformat(), time.monotonic()
                try:
                    process = self._start_rank(rank, command)
                except Exception as failure:
                    message = f"rank orchestration failed: {type(failure).__name__}: {failure}"
                    with self._log_path(rank).open("a", encoding="utf-8") as log:
                        log.write(f"orchestration failure: {message}\n")
                    outcomes[rank] = self._outcome(rank, started, clock, None, message)
                else:
                    running[rank] = process, started, clock
                    groups.append(process)
            while running and not stops:
                for rank, (process, started, clock) in list(running.items()):
                    if (code := process.poll()) is None:
                        continue
                    error = f"rank exited with code {code}" if code else None
                    outcomes[rank] = self._outcome(rank, started, clock, code, error)
                    del running[rank]
                    if not _signal_group(process, 0):  # its ID is free for another process now
                        groups.remove(process)
                time.sleep(0.05)
        finally:
            if stops or running:  # a signal, or an error of the launcher's own
                _stop_groups(groups)
        for rank, (process, started, clock) in running.items():
            code, name = process.returncode, signal.Signals(stops[0]).name
            error = f"stopped: the launcher got {name}" if code else None
            outcomes[rank] = self._outcome(rank, started, clock, code, error)
        return tuple(outcomes[rank] for rank in range(self.world_size))

    def _outcome(
        self,
        rank: int,
        started: str,
        clock: float,
        returncode: Optional[int],
        error: Optional[str],
    ) -> RankLaunch:
        return RankLaunch(
            rank=rank,
            status="completed" if error is None else "failed",
            returncode=returncode,
            started_at=started,
            finished_at=datetime.now(timezone.utc).isoformat(),
            duration_s=time.monotonic() - clock,
            log_path=str(self._log_path(rank).relative_to(self.output_dir)),
            error=error,
        )


def launch_command(command: str, argv: Sequence[str]) -> list[str]:
    """The command line that runs the devkit command `command` with `argv` in a new process."""
    return [sys.executable, "-m", "e2e_devkit.cli", command, *argv]


# ---- the merge contract ----------------------------------------------------------------------


def write_rank_record(path: Path, info: RankInfo, run: str, **fields: Any) -> None:
    """Write the record that rank `info.rank` completed run `run`, with `fields`.

    `run` is a content fingerprint of what the rank ran. The record also holds this devkit's
    `devkit_stamp`. A rank writes it last, and removes its old one first, so a record means a
    complete rank of this run.
    """
    write_json_atomic(
        path,
        {
            **stamp(RANK_RECORD_FORMAT, RANK_RECORD_VERSION),
            "rank": info.rank,
            "world_size": info.world_size,
            "run": run,
            "devkit": devkit_stamp(),
            **fields,
        },
        sort_keys=False,
    )


def read_rank_records(paths: Sequence[Path], *, run: str | None = None) -> list[dict]:
    """The records `paths[r]` of ranks 0..n-1, which must be the complete, current ranks of one run.

    That is: this format and version, rank r of n, one `run` (the given one, when given), and one
    devkit. The merges of open loop, closed loop and the closed-loop report all start here.

    :raises FileNotFoundError: for a rank without a record (it did not complete).
    :raises ValueError: for any other violation.
    """
    if not paths or len({path.resolve() for path in paths}) != len(paths):
        raise ValueError("a merge needs nonempty distinct rank records")
    records: list[dict] = []
    for rank, path in enumerate(paths):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError) as error:
            raise ValueError(f"{path} is not a rank record: {error}") from error
        check_stamp(record, RANK_RECORD_FORMAT, RANK_RECORD_VERSION, what=f"rank record {path}")
        if (record["rank"], record["world_size"]) != (rank, len(paths)):
            raise ValueError("the ranks must form the complete declared world_size")
        expected = run if run is not None else (records[0] if records else record)["run"]
        if record["run"] != expected:
            raise ValueError("the ranks ran different runs")
        if records and record["devkit"] != records[0]["devkit"]:
            raise ValueError(
                f"the ranks ran different devkits ({records[0]['devkit']} and {record['devkit']});"
                " rerun them on one"
            )
        records.append(record)
    return records


def input_record(identity: str | None, size: int) -> dict[str, Any]:
    """What a rank records of the whole input it sharded from.

    `identity` is a fingerprint of the input's content that every rank computes before sharding
    (None when the input has none). `size` is the input's size in cases.
    """
    return {"identity": identity, "size": size}


def check_input_coverage(records: Sequence[dict], items: Sequence[Sequence[Any]]) -> None:
    """Refuse ranks that did not shard one input and cover it exactly once.

    `records` are as `read_rank_records` returns them, each with an `input` (`input_record`);
    `items[r]` are the items rank r ran. An input without an identity is checked for coverage only.

    :raises ValueError: when the ranks recorded different inputs, or their items are not as many
        as the input's size or repeat one.
    """
    inputs: list[Any] = [record.get("input") for record in records]
    if any(not isinstance(one, dict) for one in inputs):
        raise ValueError("a rank record lacks its input; rerun the rank")
    if any(one != inputs[0] for one in inputs):
        raise ValueError("the ranks sharded different inputs; rerun them on one input")
    ran = [item for part in items for item in part]
    if len(ran) != inputs[0]["size"] or len(set(map(str, ran))) != len(ran):
        raise ValueError(
            f"the ranks ran {len(ran)} items ({len(set(map(str, ran)))} distinct) of an input of"
            f" {inputs[0]['size']}; they must cover it exactly once"
        )
