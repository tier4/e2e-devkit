"""Visualization tests: camera projection, box corners, camera transforms and the rendered views.

The geometric ones matter most. A picture that is merely *wrong* still renders, so
"it produced an image" proves almost nothing. These check the projection against
known geometry, and the views by what they must and must not draw.
"""

from __future__ import annotations

import numpy as np
import pytest
from t4scene.data.camera import Camera

from e2e_devkit.viz.render.camera import box_corners_t4
from e2e_devkit.viz.render.camera_projection import (
    ego_to_camera,
    project_to_image,
    project_with_distortion,
)
from e2e_devkit.viz.render.views import prediction_bev
from tests.fixtures.plans import plan_of
from tests.fixtures.scene import video_camera


class TestBoxCorners:
    """3D corners from a T4 box row (the geometry itself is tested in tests/geometry)."""

    def test_width_and_length_are_not_swapped(self):
        # A T4 box row is (x, y, z, width, length, height, yaw, vx, vy): column 3 is width,
        # column 4 length. Read the other way round, every vehicle renders rotated 90 degrees.
        box = np.array([0.0, 0.0, 1.0, 2.0, 5.0, 1.0, 0.0, 0.0, 0.0])
        corners = box_corners_t4(box[:3], box[3:6], box[6])
        assert corners.shape == (8, 3)
        assert corners[:, 0].max() - corners[:, 0].min() == pytest.approx(5.0)
        assert corners[:, 1].max() - corners[:, 1].min() == pytest.approx(2.0)
        assert (corners[:, 2].min(), corners[:, 2].max()) == pytest.approx((0.5, 1.5))


class TestProjection:
    """Pinhole and the OpenCV distortion model."""

    @staticmethod
    def _intrinsics(fx=500.0, fy=500.0, cx=320.0, cy=240.0):
        return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)

    def test_principal_axis_maps_to_principal_point(self):
        pixels = project_with_distortion(np.array([[0.0, 0.0, 10.0]]), self._intrinsics())
        np.testing.assert_allclose(pixels[0], [320.0, 240.0])

    def test_pinhole_scales_with_inverse_depth(self):
        matrix = self._intrinsics()
        near = project_with_distortion(np.array([[1.0, 0.0, 5.0]]), matrix)
        far = project_with_distortion(np.array([[1.0, 0.0, 10.0]]), matrix)
        # Twice the depth, half the offset from the principal point.
        assert (near[0, 0] - 320.0) == pytest.approx(2 * (far[0, 0] - 320.0))

    def test_zero_distortion_equals_pinhole(self):
        matrix = self._intrinsics()
        points = np.array([[1.0, 2.0, 7.0], [-3.0, 0.5, 12.0]])
        plain = project_with_distortion(points, matrix)
        zeroed = project_with_distortion(points, matrix, np.zeros(5))
        np.testing.assert_allclose(plain, zeroed)

    def test_distortion_is_applied_to_normalised_coordinates(self):
        # The model is defined on (X/Z, Y/Z). Applying it to raw (X, Y) instead --
        # which is what t4-devkit's view_points does -- agrees only at Z == 1, so
        # a point at another depth is what distinguishes the two.
        matrix = self._intrinsics()
        coefficients = np.array([0.1, 0.01, 0.0, 0.0, 0.001])
        at_unit_depth = np.array([[0.5, 0.5, 1.0]])
        scaled = np.array([[5.0, 5.0, 10.0]])  # same normalised coordinates
        np.testing.assert_allclose(
            project_with_distortion(at_unit_depth, matrix, coefficients),
            project_with_distortion(scaled, matrix, coefficients),
            atol=1e-9,
        )

    def test_distortion_moves_off_axis_points_only(self):
        matrix = self._intrinsics()
        coefficients = np.array([0.2, 0.0, 0.0, 0.0, 0.0])
        on_axis = np.array([[0.0, 0.0, 5.0]])
        np.testing.assert_allclose(
            project_with_distortion(on_axis, matrix, coefficients),
            project_with_distortion(on_axis, matrix),
        )
        off_axis = np.array([[1.0, 0.0, 5.0]])
        assert not np.allclose(
            project_with_distortion(off_axis, matrix, coefficients),
            project_with_distortion(off_axis, matrix),
        )

    def test_accepts_every_opencv_coefficient_length(self):
        matrix = self._intrinsics()
        points = np.array([[1.0, 1.0, 6.0]])
        for length in (4, 5, 8, 12, 14):
            pixels = project_with_distortion(points, matrix, np.zeros(length))
            np.testing.assert_allclose(pixels, project_with_distortion(points, matrix))


class TestCameraTransforms:
    """The camera-to-ego convention, on a synthetic rig with known geometry."""

    @staticmethod
    def _camera():
        # Camera x -> ego -y, camera y -> ego -z, camera z -> ego +x. This is the
        # mapping measured on real T4 scenes.
        rotation = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
        return Camera(
            name="CAM_FRONT_WIDE",
            image=np.zeros((672, 1148, 3), dtype=np.uint8),
            camera2ego_rotation=rotation,
            camera2ego_translation=np.array([1.3, 0.0, 1.9]),
            intrinsics=np.array([[500.0, 0, 574.0], [0, 500.0, 336.0], [0, 0, 1]]),
        )

    def test_point_ahead_is_in_front(self):
        camera = self._camera()
        camera_points = ego_to_camera(camera, np.array([[11.3, 0.0, 1.9]]))
        # 10 m ahead of the camera, on its optical axis.
        np.testing.assert_allclose(camera_points[0], [0.0, 0.0, 10.0], atol=1e-9)

    def test_point_behind_is_rejected(self):
        camera = self._camera()
        _, valid = project_to_image(camera, np.array([[-5.0, 0.0, 1.9]]))
        assert not valid[0]

    def test_ground_projects_below_the_horizon(self):
        camera = self._camera()
        pixels, valid = project_to_image(camera, np.array([[21.3, 0.0, 0.0]]))
        assert valid[0]
        # A point on the road 20 m ahead must appear below the principal point.
        assert pixels[0, 1] > camera.intrinsics[1, 2]

    def test_left_of_ego_projects_left_of_centre(self):
        camera = self._camera()
        pixels, valid = project_to_image(camera, np.array([[11.3, 5.0, 1.9]]))
        assert valid[0]
        assert pixels[0, 0] < camera.intrinsics[0, 2]

    def test_uncalibrated_camera_refuses_to_project(self):
        camera = Camera(name="CAM_FRONT")
        assert not camera.is_calibrated
        with pytest.raises(ValueError, match="no calibration"):
            ego_to_camera(camera, np.zeros((1, 3)))


class TestPredictionVisualization:
    """The model-repository visualization boundary uses the shared renderer."""

    def test_prediction_bev_returns_rgb(self):
        from tests.fixtures.maps import scene_with_native_map

        gt = np.column_stack([np.linspace(0.5, 40.0, 80), np.zeros(80)]).astype(np.float32)
        pred = gt.copy()
        pred[:, 1] = 0.5
        image = prediction_bev(gt, pred, scene=scene_with_native_map())
        assert image.ndim == 3
        assert image.shape[-1] == 3
        assert image.dtype == np.uint8
        assert image.max() > image.min()


def _near(pixel, color, tolerance=40):
    expected = np.array([int(color[i : i + 2], 16) for i in (1, 3, 5)])
    return bool((np.abs(np.asarray(pixel, dtype=int) - expected) < tolerance).all())


class TestRenderedViews:
    """Each view of a fixture window is an RGB image that draws what it should."""

    @staticmethod
    def _plan(count=40, lateral=0.0):
        poses = np.column_stack(
            [np.linspace(0.25, 12.0, count), np.full(count, lateral), np.zeros(count)]
        ).astype(np.float32)
        return plan_of(poses)

    def test_bev_draws_the_ego_the_map_and_the_plans(self):
        from dataclasses import replace

        from e2e_devkit.viz.render import style
        from e2e_devkit.viz.render.views import bev_image
        from tests.fixtures.maps import scene_with_native_map

        scene = scene_with_native_map()
        image = bev_image(scene, view_half_m=40.0)
        assert image.shape == (800, 800, 3) and image.dtype == np.uint8
        assert bev_image(scene, view_half_m=40.0, size=300).shape == (300, 300, 3)
        # The ego box is 4 m long with its front 3 m ahead of the base link: its centre is 1 m ahead,
        # which is 8.25 px per metre right of the plot centre (400, 415).
        assert _near(image[415, 408], style.EGO, 50)
        assert (bev_image(replace(scene, map=None), view_half_m=40.0) != image).any()
        one = bev_image(scene, {"model": self._plan()}, view_half_m=40.0)
        assert (one != image).any()
        two = bev_image(scene, {"a": self._plan(), "b": self._plan(lateral=2.0)}, view_half_m=40.0)
        assert (two != one).any()
        skipped = bev_image(scene, {"a": self._plan(), "b": None}, view_half_m=40.0)
        assert (skipped != two).any()

    def test_the_camera_panel_projects_the_plan_and_the_boxes_onto_the_image(self):
        from t4scene.data.objects import BoxObjects, Objects

        from e2e_devkit.viz.render.camera import camera_panel

        camera = video_camera()
        bare = camera_panel(camera, 48)
        assert bare.shape == (48, 64, 3)
        np.testing.assert_array_equal(bare, camera.image)
        plan = np.asarray(self._plan().poses[0], dtype=np.float64)
        pixels, valid = project_to_image(camera, np.array([[8.0, 0.0, 0.0]]))
        column, row = pixels[0].round().astype(int)
        assert valid[0]
        assert (
            camera_panel(camera, 48, plan=plan, vehicle_width=1.85)[row, column]
            != bare[row, column]
        ).any()
        assert (camera_panel(camera, 48, future=plan)[row, column] != bare[row, column]).any()
        boxes = Objects(
            boxes=BoxObjects(
                positions=np.array([[10.0, 0.0, 0.5]]),
                dimensions=np.array([[2.0, 4.0, 1.5]]),
                headings=np.zeros(1),
            )
        )
        assert (camera_panel(camera, 48, annotations=boxes) != bare).any()

    def test_a_prediction_is_drawn_against_the_recorded_future(self):
        from e2e_devkit.viz.render.views import prediction_bev
        from tests.fixtures.maps import scene_with_native_map

        scene = scene_with_native_map()
        gt = np.column_stack([np.linspace(0.5, 40.0, 80), np.zeros(80)]).astype(np.float32)
        pred = gt + [0.0, 0.5]
        bare = prediction_bev(None, None, scene=scene)
        assert bare.shape == (800, 800, 3)
        with_pred = prediction_bev(
            gt, pred, scene=scene, history=gt[:5] - 10, title="a title " * 40
        )
        assert (with_pred != bare).any()
        with pytest.raises(ValueError, match="finite"):
            prediction_bev(gt * np.nan, None, scene=scene)

    def test_a_rollout_is_drawn_with_what_is_around_its_own_ego(self):
        from dataclasses import replace

        import torch
        from t4scene.data.objects import BoxObjects, Objects, ObjectSequence

        from e2e_devkit.viz.render.views import rollout_bev
        from tests.fixtures.maps import scene_with_native_map

        scene = scene_with_native_map()  # its recorded ego is at x = -10 m of the recording
        car = Objects(
            boxes=BoxObjects(
                positions=np.array([[45.0, 0.0, 0.0]]),
                dimensions=np.array([[2.0, 4.0, 1.5]]),
                headings=np.zeros(1),
            )
        )
        with_car = replace(
            scene, annotations=ObjectSequence.from_frames([car] * len(scene.timestamps_ns))
        )
        # The simulated ego is 20 m ahead: the car is 25 m from it, and 45 m from the recorded ego.
        driven = torch.tensor([[10.0, 0.0, 1.0, 0.0]], dtype=torch.float64)
        rollouts = {"driver": (driven, 5.0, driven[:0, :2])}
        empty, drawn = (rollout_bev(s, rollouts, view_half_m=40.0) for s in (scene, with_car))
        assert (drawn != empty).any()


def test_project_to_image_applies_distortion_and_depth_mask():
    camera = Camera(
        "camera",
        camera2ego_rotation=np.eye(3),
        camera2ego_translation=np.array([2.0, 0.0, 0.0]),
        intrinsics=np.diag([100.0, 100.0, 1.0]),
        distortion=np.array([0.1, 0.0, 0.0, 0.0, 0.0]),
    )
    # Camera-frame (2, 0, 2) has normalised x=1, distorted to 1.1.
    points = np.array([[4.0, 0.0, 2.0], [4.0, 0.0, -2.0], [2.0, 0.0, 0.0]])
    pixels, valid = project_to_image(camera, points)
    np.testing.assert_array_equal(valid, [True, False, False])
    np.testing.assert_allclose(pixels, [[110.0, 0.0], [0.0, 0.0], [0.0, 0.0]])


@pytest.mark.parametrize("count", [4, 5, 8, 12, 14])
def test_distortion_matches_opencv(count):
    cv2 = pytest.importorskip("cv2")
    points = np.array([[1.0, 0.5, 3.0], [-2.0, 1.0, 4.0]])
    matrix = np.array([[500.0, 0.0, 320.0], [0.0, 510.0, 240.0], [0.0, 0.0, 1.0]])
    coefficients = np.array(
        [
            0.1,
            -0.02,
            0.003,
            -0.004,
            0.005,
            0.006,
            -0.007,
            0.008,
            0.001,
            -0.002,
            0.003,
            -0.004,
            0.01,
            -0.02,
        ]
    )[:count]
    expected, _ = cv2.projectPoints(points, np.zeros(3), np.zeros(3), matrix, coefficients)
    np.testing.assert_allclose(
        project_with_distortion(points, matrix, coefficients),
        expected.reshape(-1, 2),
        rtol=1e-12,
        atol=1e-10,
    )
