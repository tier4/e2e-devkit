"""One object kind per public category, and CPU/Torch obstacle penalties by kind."""

import numpy as np
import pytest
from t4scene.data.objects import Objects
from t4scene.taxonomy import PerceptionLabelV1

from e2e_devkit.data.annotations import annotations_to_boxes
from e2e_devkit.evaluation.object_kinds import object_kinds, track_kinds
from e2e_devkit.vendor.nuplan.actor_state.tracked_objects_types import TrackedObjectType
from tests.fixtures.objects import polygon


def test_every_public_category_has_one_kind():
    kinds = object_kinds(np.array(list(PerceptionLabelV1))).tolist()
    V, P, B, G = (
        int(getattr(TrackedObjectType, n))
        for n in ("VEHICLE", "PEDESTRIAN", "BICYCLE", "GENERIC_OBJECT")
    )
    # UNKNOWN, VEHICLE, CAR, TRUCK, BUS, MOTORCYCLE, BICYCLE, PEDESTRIAN, TRAILER, ANIMAL, ...
    assert kinds == [G, V, V, V, V, V, B, P, V, G, G, G, G]


def test_a_track_is_its_most_frequent_road_user_kind():
    car, walker, cyclist, hazard = (
        int(getattr(PerceptionLabelV1, n)) for n in ("CAR", "PEDESTRIAN", "BICYCLE", "HAZARD")
    )
    # Track 0: a car once, a pedestrian twice; 1: a cyclist and a car (a tie: the first by name);
    # 2: a car once among hazards (hazards do not vote); 3: hazards only.
    column = [0, 0, 0, 1, 1, 2, 2, 2, 3]
    labels = [car, walker, walker, cyclist, car, hazard, car, hazard, hazard]
    kinds = track_kinds(column, labels, 4).tolist()
    V, P, B, G = (
        int(getattr(TrackedObjectType, n))
        for n in ("VEHICLE", "PEDESTRIAN", "BICYCLE", "GENERIC_OBJECT")
    )
    assert kinds == [P, B, V, G]


@pytest.mark.parametrize(
    "labels", [None, np.ma.array([2], mask=True), np.array([99]), np.array([2.5])]
)
def test_missing_or_invalid_labels_fail(labels):
    with pytest.raises(ValueError):
        object_kinds(labels)


@pytest.mark.parametrize(
    "category",
    [
        PerceptionLabelV1.HAZARD,
        PerceptionLabelV1.ANIMAL,
        PerceptionLabelV1.UNKNOWN,
        PerceptionLabelV1.TRAILER,
    ],
)
def test_filtered_polygon_cpu_torch_policy(monkeypatch, category):
    torch = pytest.importorskip("torch")

    from t4scene.data.objects import ObjectSequence

    from e2e_devkit.evaluation.evaluators.proposal_score.kernels import navsim
    from e2e_devkit.evaluation.evaluators.proposal_score.scorer import T4NavSimScorer
    from e2e_devkit.evaluation.evaluators.proposal_score.types import T4NavSimScorerConfig
    from tests.fixtures.open_loop import record

    current = record()
    obstacle = polygon(0.0)
    obstacle.vertices = np.array([[4.0, -1.0], [6.0, -1.0], [6.0, 1.0], [4.0, 1.0]])
    obstacle.positions = np.array([[5.0, 0.0, 0.0]])
    obstacle.velocities = np.zeros((1, 2))
    obstacle.labels = np.array([category])
    scene = current.planning_scene
    observed = Objects(polygons=obstacle)
    scene.annotations = ObjectSequence.from_frames([observed] * len(scene.timestamps_ns))
    config = T4NavSimScorerConfig(
        device="cpu",
        human_penalty_filter=False,
        metric_names=["no_at_fault_collisions", "time_to_collision_within_bound"],
    )
    cpu = T4NavSimScorer(config).score(current.planner_output, scene)
    assert cpu.values["no_at_fault_collisions"] == 1.0
    assert cpu.values["time_to_collision_within_bound"] == 1.0
    # Exercise the actual Torch kernels on CPU, without requiring CUDA in unit tests.
    monkeypatch.setattr(
        navsim, "_resolve_device_dtype", lambda _: (torch.device("cpu"), torch.float64)
    )
    gpu_path = navsim.score_navsim_batch([current.planner_output], [scene], config)[0]
    for name, value in cpu.values.items():
        assert gpu_path["components"][name] == pytest.approx(value)


def test_empty_labels():
    assert len(object_kinds(annotations_to_boxes(Objects()).labels)) == 0


def test_a_motorcycle_scores_as_an_agent_like_a_bicycle_or_a_car():
    from e2e_devkit.evaluation.evaluators.proposal_score.window_arrays import (
        extract_track_arrays,
    )

    boxes = [
        np.array([[x, 0.0, 0.0, 2.0, 4.0, 1.0, 0.0, 0.0, 0.0] for x in (0.0, 20.0, 40.0, 60.0)])
    ]
    categories = [
        PerceptionLabelV1.MOTORCYCLE,
        PerceptionLabelV1.BICYCLE,
        PerceptionLabelV1.CAR,
        PerceptionLabelV1.ANIMAL,
    ]
    arrays = extract_track_arrays(
        boxes, [object_kinds(np.array(categories))], interval_s=0.1, track_ids=None
    )
    assert arrays["track_is_agent_type"].tolist() == [True, True, True, False]
    assert arrays["track_is_agent_instance"].tolist() == [True, True, True, False]
