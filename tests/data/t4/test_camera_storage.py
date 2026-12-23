"""The JPEG input boundary of a sensor request, and scenes that export no camera JPEGs."""

from __future__ import annotations

from dataclasses import replace

import pytest

from e2e_devkit.data.t4.stored import SensorRequest
from tests.fixtures.scene import edit_recording, make_scene, recording_window


@pytest.mark.parametrize("disabled", [(), []])
def test_sensor_requests_normalize_names_and_ignore_disabled_cameras(tmp_path, disabled):
    from PIL import Image

    from e2e_devkit.data.t4.stored import SensorRequest
    from tests.fixtures.scene import make_scene, recording_window

    path = make_scene(tmp_path)
    directory = path / "data/CAM_FRONT"
    directory.mkdir()
    Image.new("RGB", (32, 24)).save(directory / "00000.jpg")
    sensors = SensorRequest(
        cameras={"cam_front": [0], "CAM_BACK": disabled}, image_size_hw=(24, 32)
    )
    window = recording_window(path, tmp_path, 0, history=1, sensors=sensors)
    cameras = window.cameras[window.current_index]
    assert list(cameras.cameras) == ["CAM_FRONT"]
    assert cameras.cameras["CAM_FRONT"].image is not None


def test_reading_cameras_without_an_image_size_fails(tmp_path):
    from e2e_devkit.data.t4.stored import SensorRequest
    from tests.fixtures.scene import make_scene, recording_window

    path = make_scene(tmp_path)
    with pytest.raises(ValueError, match=r"CAM_FRONT.*image_size_hw"):
        recording_window(
            path, tmp_path, 0, history=1, sensors=SensorRequest(cameras={"CAM_FRONT": [0]})
        )


@pytest.mark.parametrize("frame_offset", [0, 10])
def test_sensor_window_reads_original_export_frame_and_the_scenes_sensor_times(
    tmp_path, frame_offset
):
    """Images come from the export frame; their times, and the sweep's, from the Scene."""
    import json

    from PIL import Image

    from e2e_devkit.data.t4.stored import SensorRequest, StoredScene
    from tests.fixtures.scene import make_scene

    path = make_scene(tmp_path, with_gt=False, camera_offset_ns=50_000_000)
    index_path = path / "t4scene/manifest.json"
    index = json.loads(index_path.read_text())
    index["lidar"]["frame_offset"] = frame_offset
    index_path.write_text(json.dumps(index))
    directory = path / "data/CAM_FRONT"
    directory.mkdir()
    Image.new("RGB", (32, 24), (0, 0, 0)).save(directory / "00001.jpg")
    Image.new("RGB", (32, 24), (200, 0, 0)).save(directory / f"{1 + frame_offset:05d}.jpg")
    sensors = SensorRequest(cameras={"CAM_FRONT": (0,)}, image_size_hw=(24, 32), lidar=(0,))
    stored = StoredScene(path, path.relative_to(tmp_path).as_posix())
    try:
        row = stored.row(1)
        scene = stored.window(row, 1, 0, sensors=sensors)
        now = int(stored.times_ns[row])
        camera = scene.cameras[scene.current_index].cameras["CAM_FRONT"]
        assert camera.timestamp_ns == now + 50_000_000
        assert camera.image[0, 0, 0] >= 195
        # A sweep's time is the Scene's record of it, the frame's own time.
        assert scene.lidar[scene.current_index].timestamp_ns == now
    finally:
        stored.close()


def test_a_window_without_cameras_does_not_require_camera_files(tmp_path):
    # Match the real failure mode: calibration metadata exists for cameras, but the
    # scene exports no supported JPEG camera directory (the fixture stores no images).
    scene = make_scene(tmp_path)
    window = recording_window(scene, tmp_path, 10)
    assert window.cameras is None


def test_lidar_only_read_does_not_require_camera_calibration(tmp_path):
    path = make_scene(tmp_path, with_gt=False)
    # The Scene keeps the camera names in its index, the calibration in its cameras column.
    edit_recording(path, lambda scene: replace(scene, cameras=None))

    window = recording_window(path, tmp_path, 10, sensors=SensorRequest(lidar=(0,)))
    assert window.lidar[window.current_index].lidar_pc.shape == (12, 5)

    # The catalog also opens recordings without selecting cameras. Missing
    # calibration must not mark otherwise readable frames as unreadable.
    from e2e_devkit.database.catalog.scan import scan_scene

    scanned = scan_scene(path, tmp_path)
    assert scanned["readable"] == 1, scanned.get("error")
    assert len(scanned["cameras"]) == 3
    assert scanned["cameras"][0]["intrinsics"] is None
    assert scanned["cameras"][0]["extrinsics"] is None
