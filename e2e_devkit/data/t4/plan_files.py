"""A planner's ego plans on disk, and the plans of data-list rows and windows.

A stored plan set is a directory with one serialized T4Scene ``PlanningOutputs`` message
per window Scene (``<sha256 of the scene id>.pb``): the batch T4Scene defines for the
outputs of one module on one Scene. Any planner that writes those messages with the
T4Scene SDK can be scored without being run; the file names do not matter to the reader.
"""

import hashlib
import os
import secrets
import shutil
from collections.abc import Iterable, Iterator, Sequence
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import torch
from t4scene import (
    OutputProducer,
    PlanningOutput,
    PlanningOutputMetadata,
    PlanningOutputs,
    T4Scene,
)
from t4scene.protobuf import planning_output_pb2

from e2e_devkit.common.artifact_io import write_bytes_atomic
from e2e_devkit.common.timestamps import interval_to_ns
from e2e_devkit.data.plans import resample_plan, validate_scene_sampling
from e2e_devkit.data.t4.datalists import AnchorDataList
from e2e_devkit.data.t4.source import SceneSource
from e2e_devkit.data.window_id import plan_key
from e2e_devkit.geometry.angles import xy_cos_sin_to_xy_yaw
from e2e_devkit.geometry.arrays import float64

__all__ = [
    "batch_plans",
    "decode_plan_file",
    "link_plan_files",
    "plan_index",
    "read_ego_plans",
    "read_plan_files",
    "row_plans",
    "window_plan",
    "write_ego_plans",
]

SUFFIX = ".pb"


def by_scene(batches: Iterable[PlanningOutputs]) -> dict[str, PlanningOutputs]:
    """``batches`` by scene id, which names one batch per Scene."""
    found: dict[str, PlanningOutputs] = {}
    for batch in batches:
        batch.validate()
        if batch.meta.scene_id in found:
            raise ValueError(f"two plan batches for Scene {batch.meta.scene_id!r}")
        found[batch.meta.scene_id] = batch
    return found


def decode_plan_file(file: Path) -> PlanningOutputs:
    """Decode a file without validation. The enclosing case or scene index validates each batch."""
    return PlanningOutputs.from_proto(
        planning_output_pb2.PlanningOutputs.FromString(file.read_bytes()), validate=False
    )


def _file_name(scene_id: str) -> str:
    return hashlib.sha256(scene_id.encode()).hexdigest() + SUFFIX


@contextmanager
def _new_directory(directory: str | Path) -> Iterator[Path]:
    """A staging directory next to ``directory``, renamed to it when the block ends: the
    destination appears complete or not at all, and a failed block leaves nothing behind.

    The destination is claimed with ``mkdir`` right before the rename: ``mkdir`` refuses
    an existing directory, an empty one included, which ``rename`` would replace, so of
    two publishers one raises.

    :raises FileExistsError: when ``directory`` exists.
    """
    directory = Path(directory)
    if directory.exists():
        raise FileExistsError(directory)
    directory.parent.mkdir(parents=True, exist_ok=True)
    staging = directory.parent / f".{directory.name}.{secrets.token_hex(4)}"
    staging.mkdir()
    claimed = False
    try:
        yield staging
        directory.mkdir()
        claimed = True
        staging.rename(directory)
    except BaseException:
        shutil.rmtree(staging, ignore_errors=True)
        if claimed:
            directory.rmdir()
        raise


def write_ego_plans(directory: str | Path, batches: Iterable[PlanningOutputs]) -> Path:
    """Write ``batches``, one file per Scene, into the new directory ``directory``.

    The directory is published only once every batch is written, so a failed export leaves
    nothing and can be retried.

    :raises FileExistsError: when ``directory`` exists, so a stale file never joins a run.
    """
    named = by_scene(batches)
    with _new_directory(directory) as staging:
        for scene_id, batch in named.items():
            write_bytes_atomic(staging / _file_name(scene_id), batch.to_proto().SerializeToString())
    return Path(directory)


def read_plan_files(shards: Sequence[str | Path]) -> list[tuple[Path, PlanningOutputs]]:
    """Every plan file of the directories ``shards`` with its decoded batch, each decoded once.

    :raises ValueError: when a shard is not a directory (an empty one is allowed), or two
        files name one Scene.
    """
    for shard in shards:
        if not Path(shard).is_dir():
            raise ValueError(f"{shard}: not a plan directory")
    files = [file for shard in shards for file in sorted(Path(shard).glob(f"*{SUFFIX}"))]
    batches = [decode_plan_file(file) for file in files]
    by_scene(batches)
    return list(zip(files, batches, strict=True))


def link_plan_files(files: Iterable[tuple[Path, PlanningOutputs]], directory: str | Path) -> Path:
    """Link plan ``files`` (from :func:`read_plan_files`) into the new directory ``directory``
    under the names :func:`write_ego_plans` gives them, without writing them again.

    :raises FileExistsError: when ``directory`` exists.
    """
    with _new_directory(directory) as staging:
        for file, batch in files:
            os.link(file, staging / _file_name(batch.meta.scene_id))
    return Path(directory)


def read_ego_plans(directory: str | Path) -> list[PlanningOutputs]:
    """Every ``PlanningOutputs`` message stored in ``directory``, one per Scene.

    :raises ValueError: when ``directory`` does not exist, or two messages name one Scene.
    """
    return [batch for _, batch in read_plan_files([directory])]


def batch_plans(
    anchors: Iterable[tuple[str, int]],
    poses: np.ndarray | torch.Tensor,
    *,
    interval_s: float,
    resample_to: tuple[int, float] | None = None,
    producer: OutputProducer | None = None,
) -> list[PlanningOutputs]:
    """The plans a model made for a batch, one selected candidate per Scene anchor, as one
    ``PlanningOutputs`` per window Scene.

    ``anchors`` are ``(scene_id, timestamp_ns)`` pairs naming the Scene windows the model
    read -- ``scene.scene_metadata.scene_id`` and ``scene.timestamps_ns[scene.current_index]``
    -- and ``poses`` is ``[B, T, 3|4]`` (array or tensor): x, y and heading, or x, y, cos and
    sin, in each anchor's ego frame, ``interval_s`` apart. ``resample_to`` is a grid
    ``(poses, interval_s)`` the plans are resampled onto (:func:`resample_plan`), the
    one poses-to-plan conversion. ``producer`` names the planner in every batch. This is
    what a model's ``validation_step`` returns as ``"ego_plans"`` (read by ``training.plan_score``).
    """
    anchors = [(str(scene_id), int(timestamp_ns)) for scene_id, timestamp_ns in anchors]
    if torch.is_tensor(poses):
        poses = poses.detach().double().cpu()
    poses = np.asarray(poses, dtype=np.float64)
    if poses.ndim != 3 or poses.shape[0] != len(anchors) or poses.shape[2] not in (3, 4):
        raise ValueError(f"poses must be [{len(anchors)}, T, 3|4], got {poses.shape}")
    if poses.shape[2] == 4:
        poses = xy_cos_sin_to_xy_yaw(float64(poses)).numpy()
    interval_ns = interval_to_ns(interval_s)
    plans = [
        PlanningOutput(timestamp_ns, interval_ns, row[None])
        for row, (_, timestamp_ns) in zip(poses, anchors, strict=True)
    ]
    if resample_to is not None:
        count, seconds = resample_to
        target_ns = interval_to_ns(seconds)
        plans = [resample_plan(plan, count, target_ns) for plan in plans]
    return [
        PlanningOutputs(PlanningOutputMetadata(scene_id, producer), [plan])
        for plan, (scene_id, _) in zip(plans, anchors, strict=True)
    ]


def row_plans(
    data_list: AnchorDataList,
    rows: Iterable[tuple[str, int]],
    poses: np.ndarray | torch.Tensor,
    *,
    interval_s: float,
    producer: OutputProducer | None = None,
) -> list[PlanningOutputs]:
    """The plans a planner made for data-list ``rows``, keyed as their windows are.

    For a planner that knows its rows only as ``(scene_dir, center)`` pairs; a model that
    reads Scene windows keys its plans with :func:`batch_plans`. ``poses`` is as there:
    ``[N, T, 3|4]`` in each row's anchor ego frame. A plan's anchor time is read from the
    stored Scene's own grid, the time ``SceneSource`` gives that row's window.
    """
    rows = [(str(scene_dir), int(center)) for scene_dir, center in rows]
    if not torch.is_tensor(poses):  # `batch_plans` converts a tensor, off its device and graph
        poses = np.asarray(poses)
    if poses.ndim != 3 or poses.shape[0] != len(rows):
        raise ValueError(f"poses must be [{len(rows)}, T, 3|4], got {poses.shape}")
    # One recording at a time: the Source keeps few recordings open.
    order = sorted(range(len(rows)), key=rows.__getitem__)
    windows = SceneSource(data_list, history=1, future=0, verify_scenes=False)
    try:
        anchors = []
        for index in order:
            scene_dir, center = rows[index]
            stored = windows.stored(scene_dir)
            anchors.append(stored.anchor(center))
    finally:
        windows.close()
    return batch_plans(anchors, poses[order], interval_s=interval_s, producer=producer)


def plan_index(batches: Iterable[PlanningOutputs]) -> dict[str, dict[int, PlanningOutput]]:
    """The plans of ``batches`` by window id, then anchor time in ns (:func:`plan_key`). A batch
    stored without plans is its window with none."""
    index: dict[str, dict[int, PlanningOutput]] = {}
    for batch in batches:
        window = index.setdefault(batch.meta.scene_id, {})
        for plan in batch.outputs:
            window[int(plan.timestamp_ns)] = plan
    return index


def window_plan(
    plans: dict[str, dict[int, PlanningOutput]], scene: T4Scene
) -> PlanningOutput | None:
    """The plan of ``plans`` (a :func:`plan_index`) for the window ``scene``, checked against the
    Scene's interval, or ``None`` when ``plans`` have no batch for this window: plans made over a
    strided data list skip windows.

    :raises ValueError: when the window's batch holds no plan at its anchor, an empty batch
        included (a supplied prediction is never dropped silently), or when the plan's interval
        does not fit the Scene's grid.
    """
    window, anchor = plan_key(scene)
    anchors = plans.get(window)
    if anchors is None:
        return None
    plan = anchors.get(anchor)
    if plan is None:
        raise ValueError(
            f"plans for {window!r} are anchored at {sorted(anchors)} ns, its window at {anchor} ns"
        )
    validate_scene_sampling(scene, int(plan.interval_ns))
    return plan
