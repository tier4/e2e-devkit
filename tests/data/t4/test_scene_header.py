"""A stored scene's header facts, identity and catalog scan: what ``t4scene/manifest.json`` says."""

from __future__ import annotations

import builtins
import hashlib
import io
import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from tests.fixtures.maps import detection_area_osm
from tests.fixtures.scene import make_scene, store_the_map


def _stored_scene(tmp_path, *, frames_in_index=True):
    """A three-frame scene stored as ``t4scene/`` only, with one camera and its map context."""
    import json

    from t4scene import SceneMetadata, T4Scene
    from t4scene.data.camera import Camera, Cameras
    from t4scene.data.ego import EgoSequence, EgoShape
    from t4scene.data.lidar import Lidar

    from tests.fixtures.maps import write_lane_map

    times = np.array([1_000_000_000, 1_100_000_000, 1_200_000_000], dtype=np.int64)
    poses = np.tile(np.eye(4), (3, 1, 1))
    poses[:, 0, 3] = [10.0, 10.4, 10.8]
    intrinsics = np.array([[800.0, 0.0, 320.0], [0.0, 800.0, 240.0], [0.0, 0.0, 1.0]])
    camera = Camera(
        "CAM_FRONT",
        camera2ego_rotation=np.eye(3),
        camera2ego_translation=np.array([1.5, 0.0, 1.2]),
        intrinsics=intrinsics,
        timestamp_ns=int(times[0]),
    )
    scene = T4Scene(
        scene_metadata=SceneMetadata(scene_id="pool/vehicle/2026-01-01/clip"),
        timestamps_ns=times,
        current_index=0,
        frame_indices=np.arange(3),
        ego=EgoSequence(
            poses_3d=poses,
            velocities_3d=np.tile([4.0, 0.0, 0.0], (3, 1)),
            odometry_timestamps_ns=times,
            shape=EgoShape(length=4.4, width=1.9, wheel_base=2.75),
            available=np.ones(3, bool),
        ),
        cameras=[Cameras({"CAM_FRONT": camera})] * 3,
        lidar=[Lidar(timestamp_ns=int(t)) for t in times],
    )
    scene_dir = tmp_path / "pool" / "vehicle" / "2026-01-01" / "clip"
    (scene_dir / "t4scene").mkdir(parents=True)
    (scene_dir / "t4scene" / "scene.pb").write_bytes(scene.to_proto().SerializeToString())
    # The map of _context_arrays as a Lanelet2 file, where a map store keeps it.
    maps = tmp_path / "maps" / "7" / "7-1"
    if not (maps / "lanelet2_map.osm").is_file():
        lanes = {30: (5.0, 0.0), 10: (0.0, 3.0), 20: (0.0, 60.0)}
        write_lane_map(
            maps / "lanelet2_map.osm", lanes, length=19.0, half_width=1.5,
            speeds={30: 28.8}, lights={30: 7},
        )  # fmt: skip
    index = {
        "scene_id": scene.scene_metadata.scene_id,
        "scene": "scene.pb",
        "scene_sha256": hashlib.sha256(
            (scene_dir / "t4scene" / "scene.pb").read_bytes()
        ).hexdigest(),
        "lidar": {"pack": None, "frame_offset": 2, **({"frames": 3} if frames_in_index else {})},
        "map": {
            "resource": str(maps / "t4scene" / "map.pb"),
        },
        "cameras": {"names": ["CAM_FRONT"]},
        "annotation_source": None,
    }
    (scene_dir / "t4scene" / "manifest.json").write_text(json.dumps(index))
    return scene_dir, intrinsics


def test_has_scene_is_the_index_file(tmp_path):
    from e2e_devkit.data.t4.stored import has_scene

    scene_dir, _ = _stored_scene(tmp_path)
    assert has_scene(scene_dir) and not has_scene(tmp_path)


def test_a_scene_identity_is_its_content_digest(tmp_path):
    from e2e_devkit.data.t4.datalists import scene_identity

    scene_dir, _ = _stored_scene(tmp_path)
    identity = scene_identity(scene_dir)
    assert len(identity) == 64
    index_path = scene_dir / "t4scene" / "manifest.json"
    index = json.loads(index_path.read_text())
    index_path.write_text(json.dumps({**index, "scene_sha256": "0" * 64}))  # rewritten
    assert scene_identity(scene_dir) != identity
    assert scene_identity(tmp_path) is None


def test_a_scene_that_states_its_digest_is_identified_by_its_index(tmp_path):
    """The index states ``scene_sha256``, so the recording is not read to identify it; a
    rewrite changes the stated digest, and so the identity."""
    import json

    from e2e_devkit.data.t4.datalists import scene_identity

    scene_dir, _ = _stored_scene(tmp_path)
    pb, index_path = scene_dir / "t4scene" / "scene.pb", scene_dir / "t4scene" / "manifest.json"
    index = json.loads(index_path.read_text())
    identity = scene_identity(scene_dir)
    pb.write_bytes(b"unreadable")  # not read: the index speaks for it
    assert scene_identity(scene_dir) == identity
    index_path.write_text(json.dumps({**index, "scene_sha256": "0" * 64}))
    assert scene_identity(scene_dir) != identity


def test_the_catalog_scans_a_scene(tmp_path):
    from e2e_devkit.database.catalog.scan import scan_scene

    scene_dir, _ = _stored_scene(tmp_path)
    scene = scan_scene(scene_dir, tmp_path)
    assert scene["readable"] == 1, scene.get("error")
    assert (scene["n_frames"], scene["frame_offset"], len(scene["frames"])) == (3, 2, 3)
    assert len(scene["content_digest"]) == 64
    assert len(scene["cameras"]) == 1 and scene["cameras"][0]["fx"] == 800.0
    np.testing.assert_allclose([row[2] for row in scene["frames"]], [10.0, 10.4, 10.8])
    assert scene["route"] == []


def test_a_scene_names_its_camera_register(tmp_path):
    from e2e_devkit.data.t4.sensors.rigs import (
        read_scene_camera_names,
        readable_camera_names,
    )

    scene_dir, _ = _stored_scene(tmp_path)
    assert read_scene_camera_names(scene_dir) == ["CAM_FRONT"]
    (scene_dir / "data" / "CAM_FRONT").mkdir(parents=True)
    (scene_dir / "data" / "CAM_FRONT" / "00000.jpg").write_bytes(b"")
    assert readable_camera_names(scene_dir) == ["CAM_FRONT"]


def test_an_index_can_declare_a_pack_covering_fewer_frames(tmp_path):
    import json

    from e2e_devkit.data.t4.stored import pack_coverage

    scene_dir, _ = _stored_scene(tmp_path)
    info = json.loads((scene_dir / "t4scene" / "manifest.json").read_text())
    assert pack_coverage(info, 3) == (0, 3, 2)
    info["lidar"].update(pack_first_frame=1, pack_frames=1)
    assert pack_coverage(info, 3) == (1, 1, 2)


def test_the_facts_a_catalog_reads_come_from_scene_pb(tmp_path):
    """Vehicle, annotation source and map identity are read from ``scene.pb``, not the header."""
    from e2e_devkit.data.t4.stored import StoredScene
    from tests.fixtures.scene import make_scene

    scene = make_scene(tmp_path)
    stored = StoredScene(scene, scene.relative_to(tmp_path).as_posix())
    assert (stored.vehicle_id, stored.annotation_source) == ("vehicle-a", "online")
    assert stored.map_sha256 is None  # the fixture Scene references no map
    assert stored.has_lidar_pack
    (scene / "data" / "LIDAR_CONCAT.pack").unlink()
    assert not stored.has_lidar_pack
    bare = make_scene(tmp_path, name="bare", with_gt=False)
    assert StoredScene(bare, "bare").annotation_source is None


#: The T4 tables a sensor's times and the ego poses used to be read from.
TIMING_TABLES = {"sample.json", "sample_data.json", "ego_pose.json", "sensor.json"}


def _spy_on_opens(monkeypatch) -> list[Path]:
    opened: list[Path] = []
    real = io.open

    def spy(file, *args, **kwargs):
        if isinstance(file, (str, Path)):
            opened.append(Path(file))
        return real(file, *args, **kwargs)

    monkeypatch.setattr(io, "open", spy)
    monkeypatch.setattr(builtins, "open", spy)
    return opened


def _scene_beside_tables(tmp_path):
    from PIL import Image

    from tests.fixtures.scene import make_scene

    path = make_scene(tmp_path, camera_offset_ns=50_000_000)
    (path / "annotation").mkdir(exist_ok=True)
    for name in TIMING_TABLES | {"calibrated_sensor.json"}:
        (path / "annotation" / name).write_text("[]", encoding="utf-8")
    # A map identity the Scene's index contradicts: reading it would show.
    (path / "metadata.json").write_text(
        json.dumps({"area_map": {"id": "9", "version_id": "other"}}), encoding="utf-8"
    )
    (path / "data" / "CAM_FRONT").mkdir()
    Image.new("RGB", (32, 24), (0, 0, 0)).save(path / "data" / "CAM_FRONT" / "00010.jpg")
    return path


def test_windows_read_no_annotation_table_and_no_metadata(tmp_path, monkeypatch):
    from e2e_devkit.data.t4.stored import SensorRequest
    from tests.fixtures.scene import recording_window, store_the_map

    path = _scene_beside_tables(tmp_path)
    store_the_map(path, tmp_path)
    sensors = SensorRequest(cameras={"CAM_FRONT": (0,)}, image_size_hw=(24, 32), lidar=(0,))
    opened = _spy_on_opens(monkeypatch)
    scene = recording_window(path, tmp_path, 10, sensors=sensors)
    assert scene.cameras[scene.current_index].cameras["CAM_FRONT"].timestamp_ns is not None
    assert scene.map is not None
    beside = [p for p in opened if p.name == "metadata.json" or p.parent.name == "annotation"]
    assert beside == []


def test_the_index_takes_timeline_and_sync_from_the_scene(tmp_path, monkeypatch):
    from e2e_devkit.database.catalog.scan import scan_scene

    path = _scene_beside_tables(tmp_path)
    opened = _spy_on_opens(monkeypatch)
    scanned = scan_scene(path, tmp_path, with_sync=True, boxes="none")
    assert scanned["readable"] == 1, scanned.get("error")
    front = next(row for row in scanned["cameras"] if row["channel"] == "CAM_FRONT")
    assert front["sync_usable"] == 1 and abs(front["sync_mean_ms"] - 50.0) < 1e-6
    assert not [p for p in opened if p.name in TIMING_TABLES]


READ_WINDOW = """
import sys
from pathlib import Path
from e2e_devkit.data.t4.stored import StoredScene

root, scene = Path(sys.argv[1]), Path(sys.argv[2])
stored = StoredScene(scene, scene.relative_to(root).as_posix())
window = stored.window(stored.row(10), 4, 0)
print(len(list(window.map.lanelet_map.regulatoryElementLayer)))
"""


def test_a_fresh_process_reads_a_map_with_autoware_regulatory_elements(tmp_path):
    scene = make_scene(tmp_path)
    store_the_map(scene, tmp_path, osm=detection_area_osm())
    done = subprocess.run(
        [sys.executable, "-c", READ_WINDOW, str(tmp_path), str(scene)],
        capture_output=True,
        text=True,
    )
    assert done.returncode == 0, done.stderr
    assert done.stdout.strip() == "1"
