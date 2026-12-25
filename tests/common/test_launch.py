"""Ranks of one run: who a process is, its share, the launcher, and the merge contract."""

from __future__ import annotations

import json
import os
import signal
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path

import pytest

from e2e_devkit.common.launch import (
    LocalDistributedLauncher,
    RankInfo,
    cpu_share,
    read_rank_records,
    shard,
    shard_bounds,
    write_rank_record,
)
from e2e_devkit.common.parallel import RANKS_SHARING_CPUS


def test_rank_info_comes_from_the_launcher_environment():
    assert RankInfo.from_environment({}) == RankInfo(0, 1, 0, False)
    assert RankInfo.from_environment({}).alone
    info = RankInfo.from_environment({"RANK": "3", "WORLD_SIZE": "4", "LOCAL_RANK": "1"})
    assert info == RankInfo(3, 4, 1, True) and not info.alone
    assert RankInfo(0, 1, 0, True).directory(Path("out")) == Path("out/rank-0")
    assert RankInfo().directory(Path("out")) == Path("out")
    with pytest.raises(ValueError):
        RankInfo.from_environment({"RANK": "4", "WORLD_SIZE": "4"})


@pytest.mark.parametrize("total", [0, 1, 7, 10, 48])
@pytest.mark.parametrize("world_size", [1, 3, 4])
def test_contiguous_shards_cover_every_item_once_and_balance(total, world_size):
    items = list(range(total))
    shards = [shard(items, rank, world_size) for rank in range(world_size)]
    assert [i for part in shards for i in part] == items
    assert max(map(len, shards)) - min(map(len, shards)) <= 1
    assert [shard_bounds(total, rank, world_size)[1] for rank in range(world_size)] == [
        len(part) for part in shards
    ]


def test_grouped_shards_never_split_a_group_and_keep_equal_keys_adjacent():
    recordings = [f"bag{i}" for i in range(16) for _ in range(3)]
    maps = [f"map{i // 4}" for i in range(16) for _ in range(3)]
    shards = [
        shard(range(48), rank, 4, group=lambda i: (maps[i], recordings[i])) for rank in range(4)
    ]
    assert list(map(len, shards)) == [12] * 4
    assert Counter(i for part in shards for i in part) == Counter(range(48))
    assert all(len({maps[i] for i in part}) == 1 for part in shards)
    for part in shards:
        for recording in {recordings[i] for i in part}:
            mine = [i for i in part if recordings[i] == recording]
            assert mine == sorted(mine) and len(mine) == 3


def test_a_group_larger_than_a_share_stays_whole():
    parts = [
        shard(range(12), rank, 3, group=lambda i: "a" if i < 10 else str(i)) for rank in range(3)
    ]
    assert sorted(map(len, parts)) == [0, 2, 10]
    assert shard([], 0, 2, group=str) == []


def test_groups_are_spread_over_ranks_by_where_they_sit_not_where_they_start():
    sizes = [1, 1, 8]
    items = [i for i, size in enumerate(sizes) for _ in range(size)]
    parts = [shard(items, rank, 2, group=lambda i: i) for rank in range(2)]
    assert sorted(map(len, parts)) == [2, 8]


def test_every_rank_runs_with_its_environment_and_the_merge_runs_after(tmp_path: Path):
    merged = []
    rank_writes_its_environment = (
        "import os, pathlib, sys;"
        "pathlib.Path(sys.argv[1], 'rank-' + os.environ['RANK']).write_text("
        "os.environ['WORLD_SIZE'] + os.environ['LOCAL_RANK'] + os.environ['CUDA_VISIBLE_DEVICES'])"
    )
    launcher = LocalDistributedLauncher(tmp_path / "run", world_size=2, devices=["5", "7"])
    (tmp_path / "out").mkdir()
    result = launcher.run(
        [sys.executable, "-c", rank_writes_its_environment, str(tmp_path / "out")],
        merge=lambda: merged.append(True),
    )
    assert result.succeeded and merged == [True]
    assert [(tmp_path / "out" / f"rank-{r}").read_text() for r in range(2)] == ["205", "217"]
    state = json.loads((tmp_path / "run" / "orchestration" / "run.json").read_text())
    assert state["status"] == "completed" and "T4E2E_OUTPUT_DIR" not in json.dumps(state)


def test_ranks_get_disjoint_shares_of_the_allowed_cpus(monkeypatch):
    monkeypatch.setattr("os.sched_getaffinity", lambda pid: {2, 3, 4, 5, 6, 7, 8})
    shares = [cpu_share(rank, 3) for rank in range(3)]
    assert shares == [{2, 3, 4}, {5, 6}, {7, 8}]
    assert [cpu_share(rank, 9) for rank in (0, 8)] == [{2}, {3}]  # more ranks than CPUs share


def test_ranks_on_one_device_pool_their_cpus(tmp_path: Path, monkeypatch):
    monkeypatch.setattr("os.sched_getaffinity", lambda pid: set(range(8)))

    def cpus(devices):
        launcher = LocalDistributedLauncher(tmp_path, world_size=4, devices=devices)
        return [launcher.rank_cpus(rank) for rank in range(4)]

    apart = [{0, 1}, {2, 3}, {4, 5}, {6, 7}]
    assert cpus(None) == cpus(["0", "1", "2", "3"]) == apart
    assert cpus(["0", "1", "0", "1"]) == [{0, 1, 4, 5}, {2, 3, 6, 7}] * 2
    assert cpus(["0"] * 4) == [set(range(8))] * 4


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 4, reason="needs four CPUs to split")
@pytest.mark.parametrize("devices", [["0", "1"], ["0", "0"], ["0", "0", "1", "1"]])
def test_a_rank_sizes_its_threads_from_its_own_share(tmp_path: Path, monkeypatch, devices):
    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    monkeypatch.delenv("LOCAL_WORLD_SIZE", raising=False)
    # As in a launcher that itself runs in a rank that shares its CPUs.
    monkeypatch.setenv(RANKS_SHARING_CPUS, "3")
    code = (
        "import os, pathlib, sys, torch; from e2e_devkit.common.parallel import usable_cpus;"
        "pathlib.Path(sys.argv[1] + os.environ['RANK']).write_text("
        "f'{usable_cpus()} {torch.get_num_threads()}')"
    )
    result = LocalDistributedLauncher(
        tmp_path / "run", world_size=len(devices), devices=devices
    ).run([sys.executable, "-c", code, str(tmp_path / "seen")])
    assert result.status == "completed"
    share = len(os.sched_getaffinity(0)) // len(devices)
    for rank, device in enumerate(devices):
        usable, threads = map(int, (tmp_path / f"seen{rank}").read_text().split())
        assert usable in (share, share + 1) and threads <= usable
        if devices.count(device) > 1:
            assert threads == usable


@pytest.mark.skipif(len(os.sched_getaffinity(0)) < 2, reason="needs two CPUs to split")
def test_every_launched_rank_runs_on_its_share_of_the_cpus(tmp_path: Path):
    (tmp_path / "out").mkdir()
    code = (
        "import os, pathlib, sys;"
        "pathlib.Path(sys.argv[1], os.environ['RANK']).write_text("
        "','.join(map(str, sorted(os.sched_getaffinity(0)))))"
    )
    LocalDistributedLauncher(tmp_path / "run", world_size=2).run(
        [sys.executable, "-c", code, str(tmp_path / "out")]
    )
    seen = [set((tmp_path / "out" / str(r)).read_text().split(",")) for r in range(2)]
    assert not seen[0] & seen[1] and len(seen[0] | seen[1]) == len(os.sched_getaffinity(0))


def test_a_failed_rank_fails_the_run_and_skips_the_merge(tmp_path: Path):
    merged = []
    launcher = LocalDistributedLauncher(tmp_path / "run", world_size=2)
    result = launcher.run(
        [sys.executable, "-c", "import os, sys; sys.exit(7 if os.environ['RANK'] == '1' else 0)"],
        merge=lambda: merged.append(True),
    )
    assert not result.succeeded and not merged
    assert [rank.status for rank in result.ranks] == ["completed", "failed"]
    assert result.ranks[1].returncode == 7 and "code 7" in result.ranks[1].error


# A launcher that the test signals. Its merge says that it started and then does not end.
LAUNCHER = """
import pathlib, signal, sys, time
from e2e_devkit.common import launch

signal.signal(signal.SIGINT, signal.default_int_handler)  # a background shell ignores SIGINT
launch._STOP_GRACE_S = 0.2
run, world_size, rank, ignored = sys.argv[1:]
if ignored:
    signal.signal(getattr(signal, ignored), signal.SIG_IGN)  # as nohup does with SIGHUP
merge = lambda: (pathlib.Path(run, "merging").touch(), time.sleep(30))
launch.LocalDistributedLauncher(run, world_size=int(world_size)).run(
    ["sh", "-c", rank], merge=None if ignored else merge
)
"""


def _running(pid: int) -> bool:
    try:
        stat = Path(f"/proc/{pid}/stat").read_text()
    except (FileNotFoundError, ProcessLookupError):
        return False
    return stat.rsplit(")", 1)[1].split()[0] != "Z"


def _wait_until(done, seconds: float = 20.0) -> None:
    deadline = time.monotonic() + seconds
    while not done():
        assert time.monotonic() < deadline, "timed out"
        time.sleep(0.01)


def _launcher(run: Path, world_size: int, rank: str, ignored: str = "") -> subprocess.Popen:
    args = [str(run), str(world_size), rank, ignored]
    return subprocess.Popen([sys.executable, "-c", LAUNCHER, *args])


@pytest.mark.parametrize("number", [signal.SIGTERM, signal.SIGINT, signal.SIGHUP])
def test_a_stopped_launcher_ends_its_ranks_and_their_children(tmp_path: Path, number):
    # Each rank has a child and writes both process IDs; rank 0 and its child ignore SIGTERM.
    rank = (
        f"test $RANK = 0 && trap '' TERM; sleep 30 & echo $$ $! > {tmp_path}/new-$RANK;"
        f" mv {tmp_path}/new-$RANK {tmp_path}/pids-$RANK; wait"
    )
    launcher, pids = _launcher(tmp_path / "run", 2, rank), []
    try:
        files = [tmp_path / f"pids-{r}" for r in range(2)]
        _wait_until(lambda: all(file.exists() for file in files))
        pids = [int(pid) for file in files for pid in file.read_text().split()]
        launcher.send_signal(number)
        assert launcher.wait(timeout=10) == -number
        _wait_until(lambda: not any(map(_running, pids)), seconds=5)
    finally:
        launcher.kill()
        launcher.wait()
        for pid in filter(_running, pids):
            os.kill(pid, signal.SIGKILL)
    state = json.loads((tmp_path / "run" / "orchestration" / "run.json").read_text())
    assert state["status"] == "failed" and state["stopped_by"] == number.name
    assert [r["returncode"] for r in state["ranks"]] == [-signal.SIGKILL, -signal.SIGTERM]
    assert all(number.name in r["error"] for r in state["ranks"])


def test_a_launcher_stopped_during_the_merge_says_so(tmp_path: Path):
    launcher = _launcher(tmp_path / "run", 1, "true")
    try:
        _wait_until((tmp_path / "run" / "merging").exists)
        launcher.send_signal(signal.SIGTERM)
        assert launcher.wait(timeout=10) == -signal.SIGTERM
    finally:
        launcher.kill()
        launcher.wait()
    state = json.loads((tmp_path / "run" / "orchestration" / "run.json").read_text())
    assert state["status"] == "failed" and state["stopped_by"] == "SIGTERM"
    assert state["ranks"][0]["status"] == "completed"


def test_a_signal_that_the_launcher_ignores_stops_nothing(tmp_path: Path):
    launcher = _launcher(tmp_path / "run", 1, f"touch {tmp_path}/up; sleep 0.3", "SIGHUP")
    try:
        _wait_until((tmp_path / "up").exists)
        launcher.send_signal(signal.SIGHUP)
        assert launcher.wait(timeout=10) == 0
    finally:
        launcher.kill()
        launcher.wait()
    state = json.loads((tmp_path / "run" / "orchestration" / "run.json").read_text())
    assert state["status"] == "completed" and state["stopped_by"] is None


def test_a_failed_merge_fails_the_run(tmp_path: Path):
    def merge():
        raise ValueError("stale rank")

    result = LocalDistributedLauncher(tmp_path / "run", world_size=1).run(
        [sys.executable, "-c", "pass"], merge=merge
    )
    assert not result.succeeded and result.merge_error == "ValueError: stale rank"


def test_too_few_devices_are_refused(tmp_path: Path):
    with pytest.raises(ValueError, match="2 ranks need 2 devices"):
        LocalDistributedLauncher(tmp_path, world_size=2, devices=["0"])


def _records(tmp_path: Path, runs=("a", "a"), world_size=2) -> list[Path]:
    paths = []
    for rank, run in enumerate(runs):
        path = tmp_path / f"rank-{rank}" / "rank.json"
        write_rank_record(path, RankInfo(rank, world_size), run, rows=rank)
        paths.append(path)
    return paths


def test_complete_current_ranks_of_one_run_are_read(tmp_path: Path):
    records = read_rank_records(_records(tmp_path), run="a")
    assert [r["rows"] for r in records] == [0, 1]


@pytest.mark.parametrize(
    ("kwargs", "message"),
    [
        ({"runs": ("a", "b")}, "different runs"),
        ({"world_size": 3}, "complete declared world_size"),
    ],
)
def test_ranks_of_different_runs_or_worlds_are_refused(tmp_path: Path, kwargs, message):
    with pytest.raises(ValueError, match=message):
        read_rank_records(_records(tmp_path, **kwargs))


def test_ranks_written_by_different_devkits_are_refused(tmp_path: Path, monkeypatch):
    paths = _records(tmp_path)
    assert read_rank_records(paths)[0]["devkit"] == read_rank_records(paths)[1]["devkit"]
    monkeypatch.setattr(
        "e2e_devkit.common.launch.devkit_stamp",
        lambda: {"commit": "b" * 40, "dirty": False, "version": "0"},
    )
    write_rank_record(paths[1], RankInfo(1, 2), "a", rows=1)
    with pytest.raises(ValueError, match="different devkits"):
        read_rank_records(paths)


def test_a_run_other_than_the_expected_a_missing_record_and_duplicates_are_refused(tmp_path):
    paths = _records(tmp_path)
    with pytest.raises(ValueError, match="different runs"):
        read_rank_records(paths, run="b")
    paths[1].unlink()
    with pytest.raises(FileNotFoundError):
        read_rank_records(paths)
    for bad in ([], [paths[0], paths[0]]):
        with pytest.raises(ValueError, match="nonempty distinct"):
            read_rank_records(bad)
    paths[1].write_text(json.dumps({"format": "other", "version": 1}))
    with pytest.raises(ValueError, match="rank record"):
        read_rank_records(paths)
