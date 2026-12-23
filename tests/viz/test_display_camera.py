"""Display camera tests: the front camera of a Scene, by name and by calibration geometry."""

from __future__ import annotations

import shutil

import pytest

from e2e_devkit.viz.display_camera import (
    front_camera_for_scene,
    front_camera_name,
)
from tests.fixtures.scene import display_scene_dir


class TestFrontCameraName:
    """The name-based fallback for scenes whose calibration cannot be read."""

    def test_prefers_the_centred_narrow_front(self):
        # On a rig storing both, the narrow CAM_FRONT can be the level view while
        # CAM_FRONT_WIDE points at the asphalt.
        assert front_camera_name(["CAM_FRONT_WIDE", "CAM_FRONT"]) == "CAM_FRONT"

    def test_uses_the_centred_wide_front_otherwise(self):
        names = ["CAM_FRONT_LEFT_WIDE", "CAM_FRONT_WIDE", "CAM_FRONT_RIGHT_WIDE"]
        assert front_camera_name(names) == "CAM_FRONT_WIDE"

    def test_falls_back_to_any_front_then_first(self):
        assert front_camera_name(["CAM_BACK", "CAM_FRONT_LEFT"]) == "CAM_FRONT_LEFT"
        assert front_camera_name(["CAM_TRAFFIC_LIGHT_FAR"]) == "CAM_TRAFFIC_LIGHT_FAR"

    def test_empty_register_is_an_error(self):
        with pytest.raises(ValueError, match="empty register"):
            front_camera_name([])


class TestFrontCameraForScene:
    """The front view is measured from the calibration, not guessed by name."""

    def test_picks_the_level_camera_over_the_tilted_one(self, tmp_path):
        assert front_camera_for_scene(display_scene_dir(tmp_path)) == "CAM_FRONT"
        assert (
            front_camera_for_scene(display_scene_dir(tmp_path / "b", tilt_front_down=True))
            == "CAM_FRONT_WIDE"
        )

    def test_a_wide_view_as_level_as_the_narrow_one_wins(self, tmp_path):

        def equally_level(extrinsics):
            extrinsics[0] = extrinsics[1]
            extrinsics[1, 0, 2] -= 1e-5

        scene = display_scene_dir(tmp_path, tilt_front_down=True, edit_extrinsics=equally_level)
        assert front_camera_for_scene(scene) == "CAM_FRONT_WIDE"

    def test_signal_cameras_never_win(self, tmp_path):
        # The traffic-light camera points forward too; geometry alone would
        # tie it with CAM_FRONT, so it is excluded by role.
        scene = display_scene_dir(tmp_path)
        shutil.rmtree(scene / "data" / "CAM_FRONT")
        assert front_camera_for_scene(scene) == "CAM_FRONT_WIDE"

    def test_signal_cameras_never_win_through_the_name_fallback_either(self, tmp_path):
        # A scene that stores only roof channels has no road-facing camera: the name
        # fallback must not hand one back. A trajectory over a signal-head view is worse
        # than a refusal.
        scene = display_scene_dir(tmp_path)
        for name in ("CAM_FRONT", "CAM_FRONT_WIDE"):
            shutil.rmtree(scene / "data" / name)
        with pytest.raises(ValueError, match="no readable road-facing camera"):
            front_camera_for_scene(scene)

    def test_no_stored_camera_is_an_error(self, tmp_path):
        with pytest.raises(ValueError, match="no camera"):
            front_camera_for_scene(tmp_path)
