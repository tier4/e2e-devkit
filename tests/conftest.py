"""Shared fixtures.

Tests come in three tiers and the markers matter:

* unmarked -- pure logic, no dataset, no GPU.  These must always pass.
* ``@pytest.mark.data`` -- needs the T4 dataset on disk.  Skipped when
  ``T4E2E_TEST_ROOT`` is unset, so a laptop checkout still runs the suite.
* ``@pytest.mark.gpu`` -- needs CUDA.

The dataset-backed tests are not optional extras.  A devkit whose only tests
run on synthetic arrays will pass while reading the wrong column of a real
scene, which is precisely the class of bug that matters here.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

import pytest

from e2e_devkit.common.provenance import ALLOW_DIRTY_ENV

DEFAULT_T4_ROOT = "data/t4_dataset"


def pytest_configure(config):
    """Register the markers so ``-m`` selection works without a warning."""
    for marker, description in (
        ("gpu", "requires a CUDA device"),
        ("data", "requires the T4 dataset on disk"),
        ("slow", "long-running consistency checks"),
    ):
        config.addinivalue_line("markers", f"{marker}: {description}")

    # Waive the dirty-tree refusal for the suite. Every artifact a test writes
    # goes to tmp_path and is gone when it finishes -- none of them is the
    # durable, months-later-defensible thing the refusal exists to protect, and
    # the tree a test runs in is dirty by definition while anyone is working.
    # The refusal itself is covered directly in test_provenance.py; what is
    # waived here is only where it fires.
    os.environ.setdefault(ALLOW_DIRTY_ENV, "1")


SHARD_ENV = "T4E2E_TEST_SHARD"


@pytest.hookimpl(tryfirst=True)
def pytest_runtest_setup(item):
    """Skip a ``gpu`` test where no CUDA device is available, before its fixtures are set up."""
    if item.get_closest_marker("gpu"):
        import torch

        if not torch.cuda.is_available():
            pytest.skip("requires a CUDA device")
        try:
            # Lightning makes `is_available` ask only NVML, which also sees a GPU that CUDA cannot use.
            torch.cuda.init()
        except RuntimeError as error:
            pytest.skip(f"requires a CUDA device: {error}")


@pytest.hookimpl(trylast=True)
def pytest_collection_modifyitems(config, items):
    """``T4E2E_TEST_SHARD=K/N`` keeps every Nth selected test, starting at the Kth.

    Dealing tests out one at a time spreads slow and fast ones evenly without
    recorded timings. The deal is over sorted node IDs, which every shard
    computes identically however collection happened to order them, so each
    test runs in exactly one shard. Kept tests still run in collection order.
    """
    spec = os.environ.get(SHARD_ENV)
    if not spec:
        return
    try:
        shard, shards = map(int, spec.split("/"))
    except ValueError:
        shard = shards = 0
    if not 1 <= shard <= shards:
        raise pytest.UsageError(f"{SHARD_ENV}={spec!r} is not K/N with 1 <= K <= N")
    keep = set(sorted(item.nodeid for item in items)[shard - 1 :: shards])
    selected, dropped = [], []
    for item in items:
        (selected if item.nodeid in keep else dropped).append(item)
    config.hook.pytest_deselected(items=dropped)
    items[:] = selected


@pytest.fixture(scope="session")
def t4_root() -> Path:
    """
    :return: the T4 dataset root.
    :raises pytest.skip: when no dataset is reachable.
    """
    root = Path(os.environ.get("T4E2E_TEST_ROOT", DEFAULT_T4_ROOT))
    if not root.is_dir():
        pytest.skip(f"T4 dataset not found at {root}; set T4E2E_TEST_ROOT")
    return root


def _first_converted_scene(t4_root: Path) -> Optional[Path]:
    """
    :param t4_root: the T4 dataset root.
    :return: the first scene found by walking the root (a directory holding
        ``t4scene/manifest.json``), or ``None`` when it holds none.
    """
    for directory, subdirectories, _ in os.walk(t4_root):
        subdirectories.sort()
        if (Path(directory) / "t4scene" / "manifest.json").is_file():
            return Path(directory)
    return None


@pytest.fixture(scope="session")
def t4_scene_dir(t4_root: Path) -> Path:
    """
    :return: any readable scene directory under the root.
    :raises pytest.skip: when the root holds no complete scene.
    """
    scene = _first_converted_scene(t4_root)
    if scene is None:
        pytest.skip(f"no complete scene under {t4_root}")
    return scene


@pytest.fixture
def scene(t4_scene_dir: Path, t4_root: Path):
    """
    :return: one window of the fixture's scene, with the scoring window's history and future
        (`SCORING_WINDOW_HISTORY_FRAMES`, `SCORING_WINDOW_FUTURE_FRAMES`), anchored at the middle row.
    :raises pytest.skip: when the scene is too short for a full window.
    """
    from e2e_devkit.data.t4.stored import StoredScene
    from e2e_devkit.evaluation.evaluators.proposal_score.constants import (
        SCORING_WINDOW_FUTURE_FRAMES,
        SCORING_WINDOW_HISTORY_FRAMES,
    )

    stored = StoredScene(t4_scene_dir, t4_scene_dir.relative_to(t4_root).as_posix())
    try:
        current = stored.rows // 2
        if (
            current < SCORING_WINDOW_HISTORY_FRAMES
            or stored.rows - current <= SCORING_WINDOW_FUTURE_FRAMES
        ):
            pytest.skip("fixture scene is too short for a full window")
        return stored.window(current, SCORING_WINDOW_HISTORY_FRAMES, SCORING_WINDOW_FUTURE_FRAMES)
    finally:
        stored.close()
