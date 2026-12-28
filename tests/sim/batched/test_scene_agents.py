"""The agents of a Scene episode, built for all frames at once, equal those built frame by frame."""

from types import SimpleNamespace

import numpy as np
import torch
from t4scene.data.objects import BoxObjects, Objects, ObjectSequence

from e2e_devkit.data.scene_boxes import row_boxes
from e2e_devkit.geometry.angles import yaw_to_cos_sin
from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.transforms import pose_to_local, rotate
from e2e_devkit.sim.batched.scene_episodes import AGENT_CHANNELS, _agents


def _frame(row, ids):
    count = len(ids)
    return Objects(
        boxes=BoxObjects(
            positions=np.array([[row + i, 2.0 * i - row, 0.0] for i in range(count)]),
            headings=0.1 * row + np.arange(count),
            dimensions=np.array([[1.8 + i, 4.5, 1.5] for i in range(count)]),
            labels=np.arange(count) % 3,
            track_ids=tuple(ids),
            velocities=np.array([[row, -i] for i in range(count)], dtype=float),
        )
        if count
        else None
    )


def _reference(sequence, first, frames, local, origin):
    """The agents frame by frame, as `build_scene_episode` read them before."""
    tracks: dict[str, int] = {}
    per_frame = []
    for row in range(first, first + frames):
        found = row_boxes(sequence.at(row))
        if not len(found):
            per_frame.append(None)
            continue
        numbers = [tracks.setdefault(i, len(tracks) + 1) for i in found.track_ids]
        poses = torch.cat((float64(found.xy), yaw_to_cos_sin(float64(found.heading))), -1)
        per_frame.append(
            (
                torch.cat(
                    (
                        pose_to_local(poses, local[row]),
                        rotate(float64(found.velocity), origin[None, 2:4]),
                    ),
                    dim=-1,
                ),
                float64(np.stack((found.width, found.length), axis=-1)),
                torch.tensor(numbers),
                torch.as_tensor(found.label + 1),
                float64(np.stack((found.z, found.height), axis=-1)),
            )
        )
    width = max([1, *(len(p[0]) for p in per_frame if p)])
    out = [
        torch.zeros(frames, width, AGENT_CHANNELS, dtype=torch.float64),
        torch.zeros(frames, width, 2, dtype=torch.float64),
        torch.zeros(frames, width, dtype=torch.long),
        torch.zeros(frames, width, dtype=torch.long),
        torch.zeros(frames, width, 2, dtype=torch.float64),
    ]
    for frame, found in enumerate(per_frame):
        if found:
            for target, value in zip(out, found, strict=True):
                target[frame, : len(value)] = value
    return out


def test_agents_of_all_frames_equal_those_of_each_frame():
    rows = [["a", "b"], [], ["b", "c", "a"], ["c"], [], ["d", "a"]]
    sequence = ObjectSequence.from_frames([_frame(r, ids) for r, ids in enumerate(rows)])
    generator = torch.Generator().manual_seed(0)
    local = torch.randn(len(rows), 4, generator=generator, dtype=torch.float64)
    local[:, 2:] /= local[:, 2:].norm(dim=-1, keepdim=True)
    origin = torch.tensor([3.0, -1.0, 0.6, 0.8], dtype=torch.float64)
    for first in (0, 1, 2):
        frames = len(rows) - first
        *got, track_ids = _agents(
            SimpleNamespace(annotations=sequence), first, frames, local, origin
        )
        want = _reference(sequence, first, frames, local, origin)
        for a, b in zip(got, want, strict=True):
            assert a.dtype == b.dtype and torch.equal(a, b)
        assert track_ids == tuple(dict.fromkeys(i for ids in rows[first:] for i in ids))


def test_a_scene_without_annotations_has_no_agents():
    agents, shapes, ids, road, heights, track_ids = _agents(
        SimpleNamespace(annotations=None),
        1,
        3,
        torch.zeros(4, 4, dtype=torch.float64),
        torch.zeros(4),
    )
    assert agents.shape == (3, 1, AGENT_CHANNELS) and not agents.any()
    assert shapes.shape == (3, 1, 2) and not ids.any() and not road.any() and track_ids == ()
    assert heights.shape == (3, 1, 2) and not heights.any()
