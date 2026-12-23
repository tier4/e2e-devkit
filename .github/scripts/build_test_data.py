"""Build the test data of CPU CI from one recording of the Autoware CARLA Scenario runner (ACS).

Usage: python .github/scripts/build_test_data.py RECORDING OUTPUT --rows N --wheel-base M
RECORDING holds the exported ``*_partNN.t4scene.pb`` files, which follow each other in time, and
one ``*.map.pb``. OUTPUT must not exist. Only the first N rows are kept. See docs/ci.md.

ACS exports no ego acceleration, steering angle or ego measurement times. They are derived here from the recorded
motion: the acceleration is the slope of the velocity, the steering angle is that of a bicycle
model with the given wheel base, and every column is measured at its row's time.
"""

import argparse
import getpass
import io
import json
import subprocess
import tempfile
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
from PIL import Image
from t4scene import SceneMetadata, T4Frame, T4Scene
from t4scene.data.camera import Cameras
from t4scene.data.ego import EgoSequence
from t4scene.data.lidar import Lidar
from t4scene.protobuf import MapResourceStore, t4_scene_pb2
from t4scene.protobuf.maps import map_to_proto

from e2e_devkit.common.artifact_io import file_sha256
from e2e_devkit.data.t4.datalists import AnchorDataList, load_data_list
from e2e_devkit.data.t4.recording import SensorResources
from e2e_devkit.data.t4.sensors.pack_writers import encode_frame, write_pack
from e2e_devkit.data.t4.writer import SceneDatasetWriter

RECORDING_ID = "carla/town10hd-000"
#: The stored name of each camera that is kept.
CAMERAS = {
    "CAMERA_FRONT_WIDE_120FOV": "CAM_FRONT_WIDE",
    "CAMERA_CROSS_LEFT_120FOV": "CAM_FRONT_LEFT_WIDE",
    "CAMERA_CROSS_RIGHT_120FOV": "CAM_FRONT_RIGHT_WIDE",
}
#: Images are stored at one over this size, and one LiDAR point in ``LIDAR_STRIDE`` is kept.
IMAGE_REDUCTION = 2
LIDAR_STRIDE = 8
#: Below this speed [m/s] the motion does not show the steering angle; the last one is held.
STEERING_MIN_SPEED = 0.5


def read_part(path: Path) -> list[tuple[T4Frame, dict[str, bytes], tuple]]:
    """Each row of one exported file: its frame without payloads, JPEG images and encoded sweep."""
    scene = T4Scene.from_proto(t4_scene_pb2.T4Scene.FromString(path.read_bytes()))
    rows = []
    for index in range(len(scene.timestamps_ns)):
        frame = scene.frame_at(index)
        images, cameras = {}, {}
        for source, name in CAMERAS.items():
            camera = frame.cameras.cameras[source]
            height, width = (side // IMAGE_REDUCTION for side in camera.image.shape[:2])
            jpeg = io.BytesIO()
            Image.fromarray(camera.image).resize((width, height), Image.Resampling.BOX).save(
                jpeg, "JPEG", quality=85
            )
            images[name] = jpeg.getvalue()
            scale = np.diag([1 / IMAGE_REDUCTION, 1 / IMAGE_REDUCTION, 1.0])
            cameras[name] = replace(
                camera, name=name, image=None, intrinsics=scale @ camera.intrinsics
            )
        sweep = encode_frame(frame.lidar.lidar_pc[::LIDAR_STRIDE], level=19)
        rows.append(
            (
                replace(
                    frame,
                    cameras=Cameras(cameras),
                    lidar=Lidar(timestamp_ns=frame.lidar.timestamp_ns),
                ),
                images,
                sweep,
            )
        )
    return rows


def with_derived_motion(ego: EgoSequence, times_ns: np.ndarray, wheel_base: float) -> EgoSequence:
    """``ego`` with the columns ACS does not export (see the module notes)."""
    seconds = (times_ns - times_ns[0]) / 1e9
    speed = np.asarray(ego.longitudinal_speeds)
    moving = speed > STEERING_MIN_SPEED
    if not moving[0]:
        raise ValueError(
            "the recording must start with a moving ego: its steering is held from there"
        )
    last = np.maximum.accumulate(np.where(moving, np.arange(len(speed)), 0))
    yaw_rate = np.asarray(ego.angular_velocities_3d)[:, 2]
    return replace(
        ego,
        accelerations_3d=np.gradient(np.asarray(ego.velocities_3d), seconds, axis=0),
        tire_steering_angles=np.arctan(wheel_base * yaw_rate[last] / speed[last]),
        odometry_timestamps_ns=times_ns,
        acceleration_timestamps_ns=times_ns,
        tire_steering_timestamps_ns=times_ns,
        shape=replace(ego.shape, wheel_base=wheel_base),
    )


def build(recording: Path, output: Path, rows: int, wheel_base: float) -> None:
    output.mkdir(parents=True)
    dataset = output / "t4_dataset"
    data = dataset / RECORDING_ID / "data"
    data.mkdir(parents=True)
    with ProcessPoolExecutor(8) as pool:
        parts = pool.map(read_part, sorted(recording.glob("*_part*.t4scene.pb")))
        captured = [row for part in parts for row in part][:rows]
    if len(captured) != rows:
        raise ValueError(f"the recording has {len(captured)} rows, not {rows}")

    for name in CAMERAS.values():
        (data / name).mkdir()
        for index, (_, images, _) in enumerate(captured):
            (data / name / f"{index:05d}.jpg").write_bytes(images[name])
    write_pack(
        data / "LIDAR_CONCAT.pack",
        [(f"{i:05d}.pcd.bin", *sweep, {}) for i, (_, _, sweep) in enumerate(captured)],
    )

    (map_file,) = recording.glob("*.map.pb")
    maps = MapResourceStore()
    maps.register(t4_scene_pb2.MapResource.FromString(map_file.read_bytes()))
    geometry = maps.resolve(map_to_proto(captured[0][0].map))
    frames = [
        replace(frame, map=geometry, frame_index=index)
        for index, (frame, _, _) in enumerate(captured)
    ]
    scene = T4Scene.from_frames(
        SceneMetadata(
            scene_id=RECORDING_ID,
            recording_id=RECORDING_ID,
            vehicle_id="carla-ego",
            object_annotation_source="simulator",
            tags=("source:autoware_carla_scenario", "map:Town10HD_Opt"),
        ),
        frames[:1],
        frames[1:],
    )
    scene = replace(scene, ego=with_derived_motion(scene.ego, scene.timestamps_ns, wheel_base))
    writer = SceneDatasetWriter(
        dataset, profile={"mode": "range", "grid": {"interval_ns": 100_000_000}}
    )
    writer.write(
        scene,
        path=f"{RECORDING_ID}/t4scene/scene.pb",
        sensor_resources=SensorResources(
            recording_id=RECORDING_ID,
            lidar_pack=f"{RECORDING_ID}/data/LIDAR_CONCAT.pack",
            frames=rows,
            camera_names=tuple(CAMERAS.values()),
            annotation_source="simulator",
        ),
    )
    writer.finish()

    # The data list of the windows the scorers use, built by the released commands.
    with tempfile.TemporaryDirectory() as catalog:
        root = ["--root", str(dataset)]
        subprocess.run(
            ["t4e2e", "database", "catalog", "build", *root, "--output-dir", f"{catalog}/catalog"],
            check=True,
        )
        subprocess.run(
            ["t4e2e", "datalist", "--catalog", f"{catalog}/catalog", "--history-seconds", "3"]
            + ["--future-seconds", "8", "--camera-names", *CAMERAS.values(), "--no-build-log"]
            + ["--require-lidar-steps", "-1", "--annotations", "current"]
            + ["--drop-route-start-waits", "--drop-green-light-waits", "--drop-post-goal"]
            + ["--output", f"{catalog}/list.json"],
            check=True,
        )
        # The command binds the list to the catalog's index; the pack holds the dataset's own.
        listed = load_data_list(f"{catalog}/list.json")
        AnchorDataList.from_dataset(
            dataset / "index.json", listed.rows, manifest=listed.manifest
        ).write(dataset / "lists/ci/carla.json")

    files = sorted(path for path in output.rglob("*") if path.is_file())
    user = getpass.getuser().encode()
    named = [p for p in files if p.suffix in {".json", ".pb"} and user in p.read_bytes()]
    if named:
        raise ValueError(f"{named} name the current user; build from a path that does not")
    fixture = {
        "format": "t4-e2e-ci-data",
        "version": 4,
        "recipe_sha256": file_sha256(__file__),
        "real_scene": RECORDING_ID,
        "sha256": {path.relative_to(output).as_posix(): file_sha256(path) for path in files},
    }
    (output / "fixture.json").write_text(json.dumps(fixture, indent=2) + "\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("recording", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--rows", type=int, required=True, help="keep the first N rows")
    parser.add_argument("--wheel-base", type=float, required=True, help="of the ego [m]")
    args = parser.parse_args()
    build(args.recording, args.output, args.rows, args.wheel_base)
