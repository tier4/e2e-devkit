"""Collisions use supplied geometry; unavailable observations cannot settle a track."""

import numpy as np
import pytest
import torch
from t4scene.data.objects import BoxObjects, Objects, ObjectSequence

from e2e_devkit.evaluation.contacts.collisions import (
    TrackTensors,
    no_at_fault_collision_torch,
    ttc_torch,
)
from e2e_devkit.evaluation.evaluators.proposal_score.kernels.navsim import (
    _components,
    _prepare_scene,
)
from e2e_devkit.evaluation.evaluators.proposal_score.scorer import T4NavSimScorer
from e2e_devkit.evaluation.evaluators.proposal_score.types import T4NavSimScorerConfig
from e2e_devkit.sim.proposals.enums import StateIndex
from tests.fixtures import pdms_reference as formulas
from tests.fixtures.maps import scene_with_native_map
from tests.fixtures.pdms_oracle import _dense_poses, _simulate
from tests.fixtures.pdms_reference import ego_corners
from tests.fixtures.plans import plan_of


@pytest.mark.parametrize("actor_x", [7.0, 60.0])
def test_confirmed_collision_uses_supplied_geometry_for_both_scopes(actor_x):
    scene = scene_with_native_map()
    actor = Objects(
        boxes=BoxObjects(
            positions=np.array([[actor_x, 0.0, 0.0]]),
            dimensions=np.array([[4.0, 2.0, 1.5]]),
            headings=np.zeros(1),
            velocities=np.zeros((1, 2)),
            labels=np.array([2]),
        )
    )
    scene.annotations = ObjectSequence.from_frames([actor] * len(scene.timestamps_ns))
    config = T4NavSimScorerConfig(device="cpu", version="v1")
    poses = np.column_stack(
        [np.arange(1, config.num_steps + 1) * 2.0, np.zeros((config.num_steps, 2))]
    )
    trajectory = plan_of(poses)
    selected = ["no_at_fault_collisions", "time_to_collision_within_bound"]
    scorer = T4NavSimScorer(config)
    for scope in ("full", "local"):
        scene.map.scope = scope
        result = scorer.score(trajectory, scene)
        assert result.score == 0
        assert all(result.values[name] == 0 for name in selected)
        prepared = _prepare_scene(scene, config, torch.device("cpu"), torch.float64, selected)
        states = torch.from_numpy(_simulate(_dense_poses(trajectory, config), scene, config))
        plan = torch.from_numpy(np.vstack([[0.0, 0.0, 0.0], poses]))
        gpu = _components(plan[None], states[None], [prepared], config, None, selected, None)
        assert all(gpu[name] == 0 for name in selected)


@pytest.mark.parametrize("first_known", [False, True])
@pytest.mark.parametrize("first_xy", [(0.5, 1.5), (-1.0, 0.0)])
@pytest.mark.parametrize("later_front", [False, True])
def test_only_decidable_contacts_retire_a_track(first_known, first_xy, later_front):
    states = np.zeros((2, StateIndex.size()))
    states[:, StateIndex.VELOCITY_X] = 1
    first = np.array([[*first_xy, 0.0, 2.0, 2.0, 1.0, 0.0, 1.0, 0.0]])
    second = np.array([[2.0, 0.0, 0.0, 2.0, 2.0, 1.0, 0.0, 1.0, 0.0]]) if later_front else first
    boxes = [first] + [second] * 10
    tokens = [["same-actor"]] * len(boxes)
    known = np.array([first_known, True])
    # Missing polygons may yield "offroad" flags, which are not observed facts.
    flags = np.repeat((~known)[:, None], 3, axis=1)
    # A known lateral/rear contact is non-fault and settles the actor. An unknown
    # lateral contact cannot hide the subsequent front collision with that actor.
    expected = float(not later_front or first_known or first_xy[0] < 0)
    assert (
        formulas.no_at_fault_collision(
            states,
            boxes,
            4,
            2,
            area_flags=flags,
            tokens_per_t=tokens,
            area_known=known,
        )
        == expected
    )
    assert (
        formulas.time_to_collision(
            states,
            boxes,
            4,
            2,
            0.1,
            area_flags=flags,
            tokens_per_t=tokens,
            area_known=known,
        )
        == expected
    )
    tracks = TrackTensors(
        corners=torch.tensor(np.array([[formulas.box_corners(box[0])] for box in boxes])),
        valid=torch.ones((len(boxes), 1), dtype=torch.bool),
        is_agent_instance=torch.ones(1, dtype=torch.bool),
        velocity=torch.ones(1, dtype=torch.float64),
        is_agent_type=torch.ones(1, dtype=torch.bool),
    )
    ego = torch.from_numpy(states[None])
    corners = torch.tensor(np.array([[ego_corners(0, 0, 0, 4, 2)] * 2]))
    fault = torch.from_numpy(flags[None, :, 0])
    mask = torch.from_numpy(known[None])
    assert (
        no_at_fault_collision_torch(corners, ego, fault, tracks, area_known=mask).item() == expected
    )
    assert ttc_torch(corners, ego, fault, fault, tracks, 0.1, area_known=mask).item() == expected


@pytest.mark.parametrize(
    "case, expected",
    [
        ("unknown_only", np.nan),
        ("known_safe_then_unknown", 1.0),
        ("no_contact_then_unknown", 1.0),
        ("unknown_then_no_contact", 1.0),
        ("known_rear_then_unknown", 1.0),
        ("unknown_then_front", 0.0),
        ("no_actors", 1.0),
    ],
)
def test_collision_reduction_ignores_unknown_observations(case, expected):
    states = np.zeros((2, StateIndex.size()))
    states[:, StateIndex.VELOCITY_X] = 1
    lateral = np.array([[0.5, 1.5, 0.0, 2.0, 2.0, 1.0, 0.0, 1.0, 0.0]])
    far = lateral.copy()
    far[:, 0] = 100.0
    first, second = lateral, lateral
    known = np.zeros(2, dtype=bool)
    if case == "known_safe_then_unknown":
        known[0] = True
    elif case == "no_contact_then_unknown":
        first = far
    elif case == "unknown_then_no_contact":
        second = far
    elif case == "known_rear_then_unknown":
        first = lateral.copy()
        first[:, :2] = [-1.0, 0.0]
    elif case == "unknown_then_front":
        second = lateral.copy()
        second[:, :2] = [2.0, 0.0]
    elif case == "no_actors":
        first = second = np.empty((0, 9))
    boxes = [first] + [second] * 10
    tokens = [["same-actor"] * len(row) for row in boxes]
    flags = np.zeros((2, 3), dtype=bool)
    values = [
        formulas.no_at_fault_collision(
            states, boxes, 4, 2, area_flags=flags, tokens_per_t=tokens, area_known=known
        ),
        formulas.time_to_collision(
            states, boxes, 4, 2, 0.1, area_flags=flags, tokens_per_t=tokens, area_known=known
        ),
    ]
    count = len(first)
    tracks = TrackTensors(
        corners=torch.tensor(
            np.array([[formulas.box_corners(row) for row in frame] for frame in boxes]).reshape(
                len(boxes), count, 4, 2
            )
        ),
        valid=torch.ones((len(boxes), count), dtype=torch.bool),
        is_agent_instance=torch.ones(count, dtype=torch.bool),
        velocity=torch.ones(count, dtype=torch.float64),
        is_agent_type=torch.ones(count, dtype=torch.bool),
    )
    ego = torch.from_numpy(states[None])
    corners = torch.tensor(np.array([[ego_corners(0, 0, 0, 4, 2)] * 2]))
    fault = torch.from_numpy(flags[None, :, 0])
    mask = torch.from_numpy(known[None])
    values.extend(
        [
            no_at_fault_collision_torch(corners, ego, fault, tracks, area_known=mask).item(),
            ttc_torch(corners, ego, fault, fault, tracks, 0.1, area_known=mask).item(),
        ]
    )
    np.testing.assert_allclose(values, expected, equal_nan=True)
