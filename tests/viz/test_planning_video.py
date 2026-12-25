"""Planning-video tests.

Every scene here is synthetic with known geometry -- the same rig convention as
``test_visualization``'s camera tests -- so the numeric checks (FDE, plan
lookup, even-dimension cropping, panel sizes) verify values rather than
"it produced an image".  The encoder tests need the ``ffmpeg`` binary and skip
without it.
"""

from __future__ import annotations

import shutil
import subprocess

import numpy as np
import pytest
from t4scene import PlanningOutput, PlanningOutputMetadata, PlanningOutputs
from t4scene.data.camera import Camera
from t4scene.data.ego import planar_pose_3d

from e2e_devkit.data.t4.plan_files import plan_index, window_plan
from e2e_devkit.evaluation.evaluators.trajectory.error import final_displacement_error
from e2e_devkit.viz.render.camera import camera_panel, poses_in_view
from e2e_devkit.viz.render.video import VideoWriter
from e2e_devkit.viz.render.views import front_frame
from tests.fixtures.datalist import identified
from tests.fixtures.plans import anchored, plan_of
from tests.fixtures.scene import (
    VIDEO_SCENE_DIR,
    display_scene_dir,
    edit_recording,
    make_scene,
    video_camera,
    video_scene,
)

needs_ffmpeg = pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="ffmpeg is not on PATH")


def _plans(scene, lateral_offset: float = 0.0, *, num_poses=40, interval_s=0.1, shift_ns=0):
    """A plan index (``plan_index``) of one plan anchored ``shift_ns`` after ``scene``'s anchor,
    replaying its recorded future."""
    poses = np.column_stack(
        [
            np.arange(1, num_poses + 1) * interval_s * 5,
            np.full(num_poses, lateral_offset),
            np.zeros(num_poses),
        ]
    )
    scene_id = scene.scene_metadata.scene_id
    anchor = int(scene.timestamps_ns[scene.current_index]) + shift_ns
    plan = anchored(plan_of(poses, interval_s), anchor)
    return plan_index([PlanningOutputs(PlanningOutputMetadata(scene_id), [plan])])


def _forward_mounted_camera() -> Camera:
    """A camera 5.35 m ahead of the ego origin and 2.78 m up.

    The whole first half of a 4 s plan is then behind the pinhole, and what is
    in front projects below the frame.
    """
    rotation = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    gradient = np.linspace(0, 255, 64, dtype=np.uint8)
    image = np.broadcast_to(gradient[None, :, None], (48, 64, 3)).copy()
    return Camera(
        name="CAM_FRONT_WIDE",
        image=image,
        camera2ego_rotation=rotation,
        camera2ego_translation=np.array([5.35, 0.0, 2.78]),
        intrinsics=np.array([[50.0, 0, 32.0], [0, 50.0, 24.0], [0, 0, 1]]),
    )


def _slow_plan() -> PlanningOutput:
    """A 4 s plan of a vehicle crawling, sampled every 0.1 seconds.

    Speed is the other half of the geometry.  A camera mounted 5.35 m ahead of
    the ego origin sees a fast plan (which reaches far past the pinhole) and not
    a slow one, so the case has to be slow to leave the plan out of view.
    """
    poses = np.column_stack([np.linspace(0.2, 8.0, 40), np.zeros(40), np.zeros(40)])
    return plan_of(poses.astype(np.float32))


class TestOutOfViewPlans:
    """A plan the view does not contain must say so, not read as no plan."""

    def test_a_forward_mounted_camera_sees_none_of_a_slow_plan(self):
        poses = _slow_plan().poses[0]
        shape = (48, 64, 3)
        # Same intrinsics, same plan: only the mounting moved.
        assert poses_in_view(video_camera(), poses, 1.0, shape) > 0
        assert poses_in_view(_forward_mounted_camera(), poses, 1.0, shape) == 0

    def test_the_panel_is_annotated_rather_than_left_blank(self):
        camera = _forward_mounted_camera()
        plan = np.asarray(_slow_plan().poses[0], dtype=np.float64)
        bare = camera_panel(camera, 48)
        # Nothing of the plan projects into this panel, so without the note the
        # panel would be the bare image and a reader would see a model that
        # planned nothing.
        assert not np.array_equal(camera_panel(camera, 48, plan=plan, vehicle_width=1.85), bare)

    def test_nothing_crashes_when_every_pose_is_behind_the_camera(self):
        plan = np.asarray(_slow_plan().poses[0], dtype=np.float64)[:, :3] * [-1, 1, 1]
        image = camera_panel(
            _forward_mounted_camera(), 48, future=plan, plan=plan, vehicle_width=1.85
        )
        assert image.ndim == 3 and image.dtype == np.uint8


class TestPlanTrajectory:
    """Lookups preserve model sampling and require the Scene interval."""

    def test_preserves_model_sampling_and_horizon(self, tmp_path):
        scene = video_scene(center=10)
        trajectory = window_plan(_plans(scene), scene)
        assert trajectory is not None
        assert trajectory.poses.shape[1] == 40
        assert trajectory.interval_ns == 100_000_000
        np.testing.assert_allclose(trajectory.poses[0, :, 0], np.arange(1, 41) * 0.5)

    @pytest.mark.parametrize("count,interval", [(1, 0.1), (45, 0.1)])
    def test_prediction_may_extend_beyond_scene_future_extent(self, tmp_path, count, interval):
        scene = video_scene()
        trajectory = window_plan(_plans(scene, num_poses=count, interval_s=interval), scene)
        assert trajectory.poses.shape[1] == count
        assert trajectory.interval_ns * trajectory.poses.shape[1] == round(count * interval * 1e9)

    def test_mismatching_model_interval_is_rejected(self, tmp_path):
        scene = video_scene()
        with pytest.raises(ValueError, match="prediction sampling interval"):
            window_plan(_plans(scene, num_poses=8, interval_s=0.5), scene)

    def test_uncovered_window_returns_none(self, tmp_path):
        # Plans made over a strided data list legitimately skip centres, so a miss
        # is not an error.
        assert window_plan(_plans(video_scene(center=10)), video_scene(center=11)) is None

    def test_a_plan_anchored_off_its_window_is_an_error(self):
        # The window has plans but none at its anchor: a supplied prediction is never dropped.
        scene = video_scene()
        with pytest.raises(ValueError, match="anchored at"):
            window_plan(_plans(scene, shift_ns=1), scene)

    def test_an_empty_stored_batch_is_an_error(self):
        # A batch stored for the window without plans is not a skipped window.
        scene = video_scene()
        empty = plan_index(
            [PlanningOutputs(PlanningOutputMetadata(scene.scene_metadata.scene_id), [])]
        )
        with pytest.raises(ValueError, match=r"anchored at \[\] ns"):
            window_plan(empty, scene)


class TestFinalDisplacementError:
    def test_replaying_the_recorded_future_scores_zero(self, tmp_path):
        scene = video_scene()
        prediction = window_plan(_plans(scene), scene)
        assert final_displacement_error(scene, prediction) == pytest.approx(0.0, abs=1e-5)

    def test_measures_the_lateral_offset(self, tmp_path):
        scene = video_scene()
        prediction = window_plan(_plans(scene, lateral_offset=1.0), scene)
        assert final_displacement_error(scene, prediction) == pytest.approx(1.0, abs=1e-5)

    def test_none_without_a_recorded_future(self, tmp_path):
        scene = video_scene()
        prediction = window_plan(_plans(scene), scene)
        _planar_poses = np.ma.array(scene.ego.poses, mask=False, copy=True)
        _planar_poses.mask[scene.current_index + 1 :] = True
        scene.ego.poses_3d = planar_pose_3d(_planar_poses)
        assert final_displacement_error(scene, prediction) is None


class TestFrontFrame:
    def _frame(self, scene=None, predictions=None, **kwargs):
        return front_frame(
            video_scene() if scene is None else scene,
            {} if predictions is None else predictions,
            "CAM_FRONT_WIDE",
            height=kwargs.pop("height", 96),
            view_half_m=40.0,
            **kwargs,
        )

    def test_ground_truth_only_renders(self):
        # GT-only is the no-plan replay of a scene and must work alone.
        image = self._frame()
        assert image.shape == (96, 96 + 128, 3) and image.dtype == np.uint8
        assert image.std() > 5.0

    def test_a_window_without_an_ego_shape_renders_when_no_plan_is_drawn(self):
        scene = video_scene(with_ego_shape=False)
        assert self._frame(scene).shape == self._frame().shape
        assert self._frame(scene, {"model": None}).shape == self._frame().shape
        plan = window_plan(_plans(video_scene()), scene)
        with pytest.raises(ValueError, match="drawing a plan needs"):
            self._frame(scene, {"model": plan})

    def test_the_sweep_is_drawn_on_the_bev_when_the_window_carries_one(self):
        with_lidar = self._frame(video_scene(with_lidar=True))
        assert (with_lidar != self._frame(video_scene())).any()

    def test_predictions_change_the_frame_and_each_gets_a_panel(self, tmp_path):
        scene = video_scene()
        baseline = self._frame(scene)
        plan = window_plan(_plans(scene, lateral_offset=2.0), scene)
        compared = self._frame(scene, {"model-a": plan})
        assert compared.shape == baseline.shape and (baseline != compared).any()
        both = self._frame(scene, {"model-a": plan, "model-b": plan})
        assert both.shape[1] == 96 + 2 * 128

    def test_a_model_that_skipped_the_window_keeps_its_panel(self, tmp_path):
        scene = video_scene()
        plan = window_plan(_plans(scene), scene)
        both = self._frame(scene, {"a": plan, "b": None})
        assert both.shape == self._frame(scene, {"a": plan, "b": plan}).shape

    def test_without_cameras_is_an_error(self):
        with pytest.raises(ValueError, match="was not decoded"):
            self._frame(video_scene(with_camera=False))

    def test_unknown_camera_is_an_error(self):
        with pytest.raises(ValueError, match="was not decoded"):
            front_frame(video_scene(), {}, "CAM_BACK_WIDE", height=96, view_half_m=40.0)

    def test_a_mismatching_prediction_interval_is_rejected(self):
        plan = plan_of(np.zeros((2, 3)), 0.2)
        with pytest.raises(ValueError, match="prediction sampling interval"):
            self._frame(predictions={"model": plan})

    def test_a_plan_beyond_the_recorded_future_can_still_be_drawn(self):
        long_plan = plan_of(
            np.column_stack([np.linspace(0.5, 30.0, 60), np.zeros(60), np.zeros(60)]).astype(
                np.float32
            )
        )
        scene = video_scene()
        assert self._frame(scene, {"model": long_plan}).ndim == 3
        assert final_displacement_error(scene, long_plan, 6.0) is None


@needs_ffmpeg
class TestVideoWriter:
    def test_odd_dimensions_are_padded_even(self, tmp_path):
        # libx264/yuv420p rejects odd sizes; the writer must pad, not crash or crop.
        out = tmp_path / "odd.mp4"
        with VideoWriter(out, fps=5.0) as writer:
            for _ in range(3):
                writer.write(np.random.default_rng(0).integers(0, 255, (49, 63, 3), np.uint8))
        size = subprocess.run(
            [
                "ffprobe",
                "-v",
                "error",
                "-show_entries",
                "stream=width,height",
                "-of",
                "csv=p=0",
                out,
            ],
            capture_output=True,
            text=True,
            check=True,
        ).stdout.strip()
        assert size == "64,50"

    def test_changing_frame_size_is_an_error(self, tmp_path):
        writer = VideoWriter(tmp_path / "size.mp4", fps=5.0)
        try:
            writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
            with pytest.raises(ValueError, match="frame size changed"):
                writer.write(np.zeros((48, 32, 3), dtype=np.uint8))
        finally:
            writer.close()

    @pytest.mark.parametrize("finished", [None, b"a finished video"])
    def test_a_failed_render_leaves_the_path_as_it_was(self, tmp_path, finished):
        out = tmp_path / "render.mp4"
        if finished is not None:
            out.write_bytes(finished)
        with pytest.raises(LookupError, match="row 5"), VideoWriter(out, fps=5.0) as writer:
            for _ in range(5):
                writer.write(np.zeros((480, 640, 3), dtype=np.uint8))
            raise LookupError("row 5 cannot be read")
        assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == (
            {} if finished is None else {out.name: finished}
        )

    def test_an_encoder_that_dies_is_named_with_its_status(self, tmp_path, monkeypatch):
        encoder = tmp_path / "bin" / "ffmpeg"
        encoder.parent.mkdir()
        encoder.write_text("#!/bin/sh\nexit 3\n")
        encoder.chmod(0o755)
        monkeypatch.setenv("PATH", str(encoder.parent), prepend=":")
        out = tmp_path / "videos" / "render.mp4"
        with pytest.raises(RuntimeError, match="status 3"), VideoWriter(out) as writer:
            for _ in range(5):
                writer.write(np.zeros((480, 640, 3), dtype=np.uint8))
        assert not list(out.parent.iterdir())

    def test_a_video_that_cannot_be_put_in_place_leaves_no_other_file(self, tmp_path):
        out = tmp_path / "render.mp4"
        out.mkdir()
        with pytest.raises(IsADirectoryError), VideoWriter(out, fps=5.0) as writer:
            writer.write(np.zeros((48, 64, 3), dtype=np.uint8))
        assert list(tmp_path.iterdir()) == [out]


class TestPlaceholderPanel:
    def test_the_placeholder_panel_matches_the_decoded_panels(self):
        # Same width, so the frames concatenate to one size.  The fixture camera
        # is 64x48, not 16:9.
        camera = video_camera()
        decoded = camera_panel(camera, 48)
        camera.image = None
        assert camera_panel(camera, 48, missing_size=(64, 48)).shape == decoded.shape

    @pytest.mark.parametrize("width", [64, 65, 67])
    def test_an_odd_scaled_width_still_matches(self, width):
        """The decoded panel keeps an odd width; only the frame is cropped even.

        The placeholder must not round down to an even width: it would be narrower than
        the decoded panel, so the frames of one video would differ in size.
        """
        camera = video_camera()
        camera.image = np.zeros((48, width, 3), dtype=np.uint8)
        decoded = camera_panel(camera, 48)
        camera.image = None
        assert camera_panel(camera, 48, missing_size=(width, 48)).shape == decoded.shape

    def test_a_missing_frame_without_a_size_is_a_16_by_9_panel(self):
        camera = video_camera()
        camera.image = None
        assert camera_panel(camera, 90).shape == (90, 160, 3)


def test_visualize_cli_writes_a_front_frame(tmp_path, monkeypatch):
    from PIL import Image

    from e2e_devkit.cli import visualize
    from tests.fixtures.datalist import identified

    listing = identified(tmp_path, [(VIDEO_SCENE_DIR, 10)])
    listing.manifest["scene_identity"] = {VIDEO_SCENE_DIR: "a" * 64}
    path = tmp_path / "anchors.json"
    listing.write(path)
    monkeypatch.setattr(visualize, "front_camera_for_scene", lambda _: "CAM_FRONT_WIDE")

    class Source:
        def __init__(self, *args, **kwargs):
            pass

        def window(self, *args):
            return video_scene(with_lidar=True)

        def close(self):
            pass

    monkeypatch.setattr("e2e_devkit.data.t4.source.SceneSource", Source)
    monkeypatch.setattr(visualize, "native_camera_size", lambda *_: (64, 48))
    output = tmp_path / "front.png"
    assert (
        _visualize(
            [
                "--data-list",
                str(path),
                "--frame",
                "10",
                "--height",
                "240",
                "--output",
                str(output),
            ]
        )
        == 0
    )
    with Image.open(output) as image:
        assert image.size == (560, 240)


def _tilted_display_list(tmp_path):
    """A list over a recording whose ego drives on a slope: 21 m up, pitched 2.4 degrees."""
    from dataclasses import replace

    from tests.fixtures.scene import window_manifest

    scene = display_scene_dir(tmp_path)

    def climb(recorded):
        poses = np.array(recorded.ego.poses_3d, dtype=np.float64)
        pitch = np.deg2rad(2.4)
        tilt = np.array(
            [[np.cos(pitch), 0, np.sin(pitch)], [0, 1, 0], [-np.sin(pitch), 0, np.cos(pitch)]]
        )
        poses[:, :3, :3] = poses[:, :3, :3] @ tilt
        poses[:, 2, 3] = 21.0
        return replace(recorded, ego=replace(recorded.ego, poses_3d=poses))

    edit_recording(scene, climb)
    return identified(
        tmp_path, [(scene.relative_to(tmp_path).as_posix(), 7)], manifest=window_manifest(3, 10)
    ).write(tmp_path / "tilted.json")


def test_visualize_cli_front_view_renders_a_window_on_a_slope(tmp_path):
    """A SceneSource window is reanchored on the current ego in the plane, which keeps
    its height and tilt; the front view must not refuse it for not being the identity pose."""
    from PIL import Image

    output = tmp_path / "front.png"
    args = ["--data-list", str(_tilted_display_list(tmp_path)), "--frame", "7", "--height", "240"]
    assert _visualize([*args, "--output", str(output)]) == 0
    with Image.open(output) as image:
        assert image.height == 240


def test_camera_boxes_are_drawn_in_the_ego_body_axes_on_a_slope(tmp_path):
    """A box 20 m ahead on the ground of a climbing ego is on the road in the camera view,
    not 21 m above it (the Scene holds the box at the height of the slope)."""
    from t4scene.data.camera import Camera
    from t4scene.data.objects import BoxObjects, Objects

    from e2e_devkit.viz.render.camera import camera_panel

    camera = Camera(
        "CAM_FRONT",
        image=np.zeros((48, 64, 3), np.uint8),
        camera2ego_rotation=np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]]),
        camera2ego_translation=np.array([1.3, 0.0, 1.9]),
        intrinsics=np.array([[50.0, 0, 32.0], [0, 50.0, 24.0], [0, 0, 1]]),
    )
    boxes = Objects(
        boxes=BoxObjects(
            positions=np.array([[20.0, 0.0, 21.0 + 0.8]]),
            dimensions=np.array([[1.8, 4.5, 1.6]]),
            headings=np.array([0.0]),
            labels=np.array([2]),
        )
    )
    on_slope = np.eye(4)
    on_slope[2, 3] = 21.0
    drawn = camera_panel(camera, 48, annotations=boxes, ego_pose=on_slope)
    assert (drawn != camera_panel(camera, 48)).any()
    assert not (camera_panel(camera, 48, annotations=boxes) != camera_panel(camera, 48)).any()


def test_visualize_cli_bev_from_disk_datalist(tmp_path):
    from PIL import Image

    from tests.fixtures.scene import window_manifest

    path = make_scene(tmp_path)
    listing = identified(
        tmp_path,
        [(str(path.relative_to(tmp_path)), 35)],
        manifest=window_manifest(3, 40),
    ).write(tmp_path / "list.pkl")
    output = tmp_path / "bev.png"
    _visualize(
        [
            "--data-list",
            str(listing),
            "--frame",
            "35",
            "--view",
            "bev",
            "--height",
            "240",
            "--output",
            str(output),
        ]
    )
    assert output.is_file()
    with Image.open(output) as image:
        assert image.height == 240


@pytest.mark.parametrize("north_up", [False, True])
def test_visualize_cli_draws_the_bev_north_up_on_request(tmp_path, monkeypatch, north_up):
    from e2e_devkit.viz.render import views
    from tests.fixtures.scene import window_manifest

    asked = []
    monkeypatch.setattr(
        views,
        "bev_image",
        lambda *args, **kwargs: (
            asked.append(kwargs["north_up"]) or np.zeros((240, 240, 3), np.uint8)
        ),
    )
    path = make_scene(tmp_path)
    listing = identified(
        tmp_path, [(str(path.relative_to(tmp_path)), 35)], manifest=window_manifest(3, 40)
    ).write(tmp_path / "list.pkl")
    argv = [
        "--data-list",
        str(listing),
        "--frame",
        "35",
        "--view",
        "bev",
        "--output",
        str(tmp_path / "bev.png"),
    ]
    assert _visualize(argv + ["--north-up"] * north_up) == 0
    assert asked == [north_up]


@needs_ffmpeg
def test_visualize_cli_writes_a_whole_video_or_none(tmp_path):
    from tests.fixtures.scene import window_manifest

    path = make_scene(tmp_path)
    listing = identified(
        tmp_path, [(str(path.relative_to(tmp_path)), 35)], manifest=window_manifest(3, 40)
    ).write(tmp_path / "list.pkl")
    videos = tmp_path / "videos"
    argv = ["--data-list", str(listing), "--view", "bev", "--output", str(videos / "bev.mp4")]
    past_the_end = [*argv, "--frames", "77:80"]  # 119 rows: row 79 has no 40 rows after it
    assert _visualize(past_the_end) == 2
    assert list(videos.iterdir()) == []
    assert _visualize([*argv, "--frames", "77:79"]) == 0
    whole = (videos / "bev.mp4").read_bytes()
    assert _visualize(past_the_end) == 2
    assert [(p.name, p.read_bytes()) for p in videos.iterdir()] == [("bev.mp4", whole)]


def _visualize(argv):
    from e2e_devkit.cli import main

    return main(["visualize", *argv])
