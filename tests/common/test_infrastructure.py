"""The shared infrastructure of `common`: span timer, worker pool, optional-dependency map, errors, stamps, validation, devices and timestamps."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pytest
import torch

from e2e_devkit import cli
from e2e_devkit.common.artifact_io import check_stamp, stamp
from e2e_devkit.common.devices import resolve_device
from e2e_devkit.common.errors import DevkitError
from e2e_devkit.common.extras import (
    MissingExtra,
    extras_by_module,
    require_extra,
)
from e2e_devkit.common.parallel import process_pool, usable_cpus
from e2e_devkit.common.provenance import devkit_stamp
from e2e_devkit.common.timestamps import (
    GRID_TOLERANCE_NS,
    NOMINAL_INTERVAL_NS,
    grid_steps,
    interval_to_ns,
    ns_to_s,
    ns_to_us,
    s_to_ns,
)
from e2e_devkit.common.timing import StageTimer
from e2e_devkit.common.validation import require_int_sequence

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib


def test_a_timer_records_each_call_of_a_span_and_an_idle_timer_nothing():
    now = [0.0]
    timer = StageTimer(True, clock=lambda: now[0])
    for seconds in (1.0, 3.0):
        with timer.stage("plan"):
            now[0] += seconds
    assert timer.spans == {"plan": [1.0, 3.0]}
    summary = timer.summary()
    assert summary["stages"]["plan"] == {"s": 4.0, "calls": 2, "share": 1.0}
    idle = StageTimer()
    with idle.stage("plan"):
        pass
    assert idle.spans == {}


def _threads_and_start_method() -> tuple[int, str]:
    import multiprocessing

    import torch

    return torch.get_num_threads(), multiprocessing.get_start_method()


def test_an_unpinned_external_launcher_gets_its_equal_share_of_the_cpus(monkeypatch):
    monkeypatch.setattr("os.sched_getaffinity", lambda pid: set(range(10)))
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "4")
    assert usable_cpus() == 2
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "16")
    assert usable_cpus() == 1


def test_pool_workers_are_spawned_with_one_thread_and_run_the_initializer():
    assert usable_cpus() == len(os.sched_getaffinity(0))
    with process_pool(1) as pool:
        assert pool.submit(_threads_and_start_method).result() == (1, "spawn")


def test_extras_are_read_from_the_requirements_behind_them():
    requirements = [
        "numpy>=1.24",
        "tdigest>=0.5; extra == 'closed-loop'",
        'pytorch-lightning>=2.0; extra == "training"',
    ]
    assert extras_by_module(requirements) == {
        "tdigest": "closed-loop",
        "pytorch_lightning": "training",
    }


def test_pyproject_extras_name_the_optional_imports_the_devkit_has():
    pyproject = tomllib.loads((Path(__file__).resolve().parents[2] / "pyproject.toml").read_text())
    requirements = [
        f"{requirement}; extra == '{extra}'"
        for extra, requirements in pyproject["project"]["optional-dependencies"].items()
        for requirement in requirements
    ]
    found = extras_by_module(requirements)
    assert found["tdigest"] == "closed-loop"
    assert not {"torch", "numpy"} & set(found)


def test_require_extra_names_the_install_when_an_extras_package_is_missing(monkeypatch):
    monkeypatch.setattr(
        "e2e_devkit.common.extras.metadata.requires",
        lambda _: ["av>=17; extra == 'video'"],
    )

    def missing(name):
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    monkeypatch.setattr("e2e_devkit.common.extras.import_module", missing)
    with pytest.raises(MissingExtra, match=r"pip install 'e2e-devkit\[video\]'"):
        require_extra("av.codec.hwaccel")


def test_require_extra_re_raises_a_package_that_is_broken_inside(monkeypatch):
    def broken(name):
        raise ModuleNotFoundError("No module named 'libav'", name="libav")

    monkeypatch.setattr("e2e_devkit.common.extras.import_module", broken)
    with pytest.raises(ModuleNotFoundError) as raised:
        require_extra("numpy")
    assert not isinstance(raised.value, MissingExtra)


def test_require_extra_imports_an_installed_package():
    assert require_extra("json").dumps


def test_a_stamp_is_checked_by_format_and_version():
    record = {**stamp("t4.example", 2), "payload": 1}
    check_stamp(record, "t4.example", 2, what="the record")
    for format_, version in (("t4.other", 2), ("t4.example", 3)):
        with pytest.raises(DevkitError, match="rebuild it"):
            check_stamp(record, format_, version, what="the record")


def test_every_domain_error_is_a_devkit_error():
    from e2e_devkit.cli.options import CliError
    from e2e_devkit.data.t4.sensors.camera_source import CameraSourceError
    from e2e_devkit.data.t4.stored import WindowError
    from e2e_devkit.database.catalog.selection import DataListBuildError
    from e2e_devkit.evaluation.evaluators.proposal_score.types import NavSimScoringError

    for error in (
        CliError,
        DataListBuildError,
        CameraSourceError,
        WindowError,
        NavSimScoringError,
    ):
        assert issubclass(error, DevkitError)


def test_the_command_line_exits_2_on_a_devkit_error(monkeypatch, capsys):
    def refuse(args):
        raise DevkitError("no such window")

    monkeypatch.setattr(cli.import_module("e2e_devkit.cli.visualize"), "run", refuse)
    assert cli.main(["visualize", "--data-list", "x", "--output", "y"]) == 2
    assert "no such window" in capsys.readouterr().err


def test_the_devkit_stamp_is_the_commit_dirty_flag_and_version():
    assert set(devkit_stamp({"commit": "a", "dirty": False, "version": "1", "path": "/x"})) == {
        "commit",
        "dirty",
        "version",
    }


@pytest.mark.training
def test_integer_sequence_validation_is_strict_and_preserves_order():
    assert require_int_sequence(np.array([3, 1]), "frames") == (3, 1)

    for value in ("12", [1.0], {"frame": 1}, None):
        with pytest.raises(ValueError, match="frames"):
            require_int_sequence(value, "frames")

    with pytest.raises(ValueError, match="must not be empty"):
        require_int_sequence([], "frames", allow_empty=False)


def test_seconds_and_nanoseconds_round_trip_for_scalars_and_arrays():
    assert s_to_ns(0.1) == NOMINAL_INTERVAL_NS and type(s_to_ns(0.1)) is int
    assert s_to_ns(1.7e9 + 0.1) == 1_700_000_000_100_000_000
    np.testing.assert_array_equal(s_to_ns(np.array([0.1, 0.25])), [100_000_000, 250_000_000])
    for bad in (float("nan"), float("inf"), 1e10, -1e10, np.array([0.1, np.nan])):
        with pytest.raises(ValueError, match="int64 nanoseconds"):
            s_to_ns(bad)
    assert ns_to_s(NOMINAL_INTERVAL_NS) == 0.1
    np.testing.assert_array_equal(ns_to_s(np.array([5, 10], dtype=np.int64)), [5e-9, 1e-8])
    assert ns_to_us(1_999) == 1


def test_interval_to_ns_refuses_a_fraction_of_a_nanosecond():
    assert interval_to_ns(0.1) == NOMINAL_INTERVAL_NS
    with pytest.raises(ValueError, match="whole number of nanoseconds"):
        interval_to_ns(1 / 3)


def test_grid_steps_counts_whole_steps_within_one_tolerance():
    assert grid_steps(s_to_ns(8.0), NOMINAL_INTERVAL_NS) == 80
    assert grid_steps(3 * NOMINAL_INTERVAL_NS + GRID_TOLERANCE_NS, NOMINAL_INTERVAL_NS) == 3
    for bad in (3 * NOMINAL_INTERVAL_NS + GRID_TOLERANCE_NS + 1, 0, s_to_ns(2.55)):
        with pytest.raises(ValueError, match="whole number of 0.1 s steps"):
            grid_steps(bad, NOMINAL_INTERVAL_NS)


def test_auto_is_the_cpu_without_cuda_and_a_gpu_is_refused(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device() == torch.device("cpu")
    assert resolve_device("cpu") == torch.device("cpu")
    for name in ("cuda", "cuda:1"):
        with pytest.raises(ValueError, match="needs CUDA"):
            resolve_device(name)
    with pytest.raises(ValueError, match="not a torch device"):
        resolve_device("gpu")


def test_a_gpu_the_process_does_not_see_is_refused(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert resolve_device("cuda:1") == torch.device("cuda", 1)
    with pytest.raises(ValueError, match="'cuda:2' does not exist: this process sees 2 CUDA"):
        resolve_device("cuda:2")


@pytest.mark.gpu
def test_auto_is_this_process_gpu(monkeypatch):
    monkeypatch.delenv("LOCAL_RANK", raising=False)
    assert (
        resolve_device()
        == resolve_device("cuda")
        == torch.device("cuda", torch.cuda.current_device())
    )
    monkeypatch.setenv("LOCAL_RANK", "0")
    assert resolve_device() == torch.device("cuda", 0)
    assert resolve_device("cuda:0") == torch.device("cuda", 0)
