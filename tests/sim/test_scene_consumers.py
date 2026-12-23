"""Devkit consumers over T4Scene annotations and partial public scenes with explicit time grids."""

import numpy as np
import pytest
from t4scene import SceneMetadata, T4Frame, T4Scene
from t4scene.data.ego import EgoSequence, EgoStatus, TurnIndicator, planar_pose_3d
from t4scene.data.objects import (
    BoxObjects,
    CylinderObjects,
    Objects,
    PolygonObjects,
)

from e2e_devkit.data.annotations import annotations_to_boxes, to_t4_boxes
from e2e_devkit.drivers.contract import observation
from e2e_devkit.evaluation.evaluators.proposal_score.scene_reference import (
    indicators_with_current,
)
from tests.fixtures.plans import plan_of, recorded_future


def test_an_observation_does_not_require_a_map_for_ego_only_input():
    frame = T4Frame(0, 0, EgoStatus.from_planar(ego_pose=np.zeros(3)))
    scene = T4Scene.from_frames(SceneMetadata("sample"), [frame])
    inputs = observation(scene)
    assert inputs.map is None
    np.testing.assert_array_equal(inputs.ego.at(-1).ego_pose, frame.ego_status.ego_pose)


def test_irregular_future_uses_timestamps_not_row_indices():
    current = T4Frame(
        0,
        1_000_000_000,
        EgoStatus.from_planar(ego_pose=np.zeros(3), odometry_timestamp_ns=1_000_000_000),
    )
    future = [
        T4Frame(
            i,
            1_000_000_000 + i * 500_000_000,
            EgoStatus.from_planar(ego_pose=np.array([x, 0.0, 0.0]), odometry_timestamp_ns=t),
        )
        for i, t, x in [(1, 1_200_000_000, 2.0), (2, 1_800_000_000, 8.0)]
    ]
    scene = T4Scene.from_frames(SceneMetadata("sample"), [current], future)
    trajectory = recorded_future(scene, 1, 0.5)
    np.testing.assert_allclose(trajectory, [[5.0, 0.0, 0.0]])


def test_signal_only_future_is_not_an_ego_reference():
    scene = T4Scene.from_frames(SceneMetadata("sample"), [T4Frame(0, 0)], [T4Frame(1, 100_000_000)])
    with pytest.raises(ValueError, match="ego poses are required"):
        recorded_future(scene, 1, 0.1)


def test_bev_box_does_not_invent_z_or_height():
    objects = Objects(
        boxes=BoxObjects(
            positions=np.ma.array([[1.0, 2.0, 99.0]], mask=[[False, False, True]]),
            dimensions=np.ma.array([[2.0, 4.0, 99.0]], mask=[[False, False, True]]),
            headings=np.array([0.0]),
        )
    )
    boxes = to_t4_boxes(objects)
    np.testing.assert_array_equal(boxes[0, [0, 1, 3, 4, 6]], [1.0, 2.0, 2.0, 4.0, 0.0])
    assert np.isnan(boxes[0, [2, 5, 7, 8]]).all()


def test_semantic_indicators_are_encoded_at_legacy_scoring_boundary():
    scene = T4Scene.from_frames(
        SceneMetadata("sample"),
        [T4Frame(0, 0, EgoStatus(turn_indicator=TurnIndicator.LEFT))],
        [T4Frame(1, 100_000_000, EgoStatus(turn_indicator=TurnIndicator.DISABLED))],
    )
    np.testing.assert_array_equal(indicators_with_current(scene), [2, 1])


def test_masked_pose_cannot_become_ground_truth():
    future = T4Frame(
        1,
        100_000_000,
        EgoStatus.from_planar(ego_pose=np.ma.array([99.0, 0.0, 0.0], mask=[True, False, False])),
    )
    scene = T4Scene.from_frames(
        SceneMetadata("masked"),
        [T4Frame(0, 0, EgoStatus.from_planar(ego_pose=np.zeros(3)))],
        [future],
    )
    with pytest.raises(ValueError, match="ego observations do not support"):
        recorded_future(scene, 1, 0.1)


def test_video_error_requires_actual_timestamp_coverage():
    from e2e_devkit.evaluation.evaluators.trajectory.error import final_displacement_error

    scene = T4Scene.from_frames(
        SceneMetadata("jitter"),
        [T4Frame(0, 0, EgoStatus.from_planar(ego_pose=np.zeros(3), odometry_timestamp_ns=0))],
        [
            T4Frame(
                1,
                100_000_000,
                EgoStatus.from_planar(
                    ego_pose=np.array([1.0, 0.0, 0.0]), odometry_timestamp_ns=99_000_000
                ),
            )
        ],
    )
    prediction = plan_of(np.array([[1.0, 0.0, 0.0]]))
    assert final_displacement_error(scene, prediction) is None  # 99 ms does not cover 100 ms.
    scene.ego.odometry_timestamps_ns[-1] = 110_000_000
    _planar_poses = scene.ego.poses.copy()
    _planar_poses[-1] = [1.1, 0, 0]
    scene.ego.poses_3d = planar_pose_3d(_planar_poses)
    assert final_displacement_error(scene, prediction) == pytest.approx(0, abs=1e-6)


def test_observation_shares_the_history_columns():
    from t4scene.data.ego import EgoShape

    values = np.arange(35, dtype=np.float32).reshape(5, 7)
    values[:, 2] = 0.0
    scene = T4Scene(
        SceneMetadata("columns"),
        np.arange(5) * 100_000_000,
        current_index=2,
        ego=EgoSequence.from_planar(
            poses=values[:, :3],
            velocities=values[:, 3:5],
            accelerations=values[:, 5:7],
            shape=EgoShape(
                length=4.65,
                width=1.85,
                wheel_base=2.75,
                base_link_to_front=3.55,
                base_link_to_rear_axle=0.0,
            ),
        ),
    )
    inputs = observation(scene)
    assert np.shares_memory(inputs.ego.poses_3d, scene.ego.poses_3d)
    assert inputs.ego.poses.shape == (3, 3)


def polygon(track_id="poly"):
    return PolygonObjects(
        positions=np.array([[10.0, 20.0, 3.0]]),
        track_ids=[track_id],
        vertices=np.array([[10.0, 20.0], [14.0, 20.0], [10.0, 22.0]]),
        offsets=np.array([0, 3]),
        footprint_available=np.array([True]),
        heights=np.array([2.0]),
        velocities=np.array([[1.0, 2.0]]),
    )


def mixed():
    return Objects(
        boxes=BoxObjects(
            np.array([[1.0, 2.0, 0.0]]), dimensions=np.array([[2.0, 4.0, 1.0]]), track_ids=["box"]
        ),
        cylinders=CylinderObjects(
            np.array([[3.0, 4.0, 0.0]]),
            dimensions=np.array([[0.6, 0.6, 1.8]]),
            track_ids=["cylinder"],
        ),
        polygons=polygon(),
        timestamp_ns=100,
    )


def test_box_consumers_reject_polygons_without_changing_their_geometry():
    from e2e_devkit.data.annotations import to_t4_boxes

    batch = mixed()
    before = batch.polygons.vertices.copy()
    with pytest.raises(ValueError, match="do not support polygon"):
        annotations_to_boxes(batch)
    with pytest.raises(ValueError, match="do not support polygon"):
        to_t4_boxes(batch)
    np.testing.assert_array_equal(batch.polygons.vertices, before)


def test_box_and_cylinder_conversion_is_detached():
    batch = mixed()
    batch.polygons = None
    boxes = annotations_to_boxes(batch)
    assert list(boxes.track_ids) == ["box", "cylinder"]
    np.testing.assert_allclose(boxes.dimensions[:2], [[2, 4, 1], [0.6, 0.6, 1.8]])
    boxes.positions[:] = 0
    assert batch.boxes.positions[0, 0] == 1


def test_cylinder_box_view_preserves_known_facing_and_does_not_infer_source_heading():
    cylinders = CylinderObjects(
        np.zeros((2, 3)),
        dimensions=np.ones((2, 3)),
        headings=np.ma.array([0.7, 0.0], mask=[False, True]),
    )
    boxes = annotations_to_boxes(Objects(cylinders=cylinders))
    np.testing.assert_allclose(boxes.headings, [0.7, 0.0])
    assert np.ma.getmaskarray(cylinders.headings)[1]
