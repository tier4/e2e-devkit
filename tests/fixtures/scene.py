"""Byte-valid T4 scenes, fabricated without the corpus.

A fixture scene is stored as a recording is: a T4Scene protobuf and its index in
``t4scene/``, the parsed map beside the map resource, and a LiDAR pack in ``data/``.
"""

import json
from pathlib import Path

import numpy as np
from t4scene import SceneMetadata, T4Frame, T4Scene
from t4scene.data.camera import Camera, Cameras
from t4scene.data.ego import EgoSequence, EgoShape, EgoStatus
from t4scene.data.lidar import Lidar
from t4scene.data.objects import BoxObjects, Objects, ObjectSequence

from e2e_devkit.data.t4.recording import SensorResources
from e2e_devkit.data.t4.sensors.pack_writers import write_lidar_pack
from e2e_devkit.data.t4.stored import NO_SENSORS, StoredScene
from e2e_devkit.data.t4.temporal import DEFAULT_TEMPORAL_SPEC, TemporalSpec
from e2e_devkit.data.t4.writer import SceneDatasetWriter

#: The default window's rows plus eight: the fewest a scene needs is 111 (31 history + 80 future).
N_FRAMES = DEFAULT_TEMPORAL_SPEC.past_frames + DEFAULT_TEMPORAL_SPEC.future_frames + 8


def window_manifest(history_frames, future_frames, **extra):
    """A data-list manifest recording a 10 Hz window of ``history_frames`` rows up to and
    including the anchor and ``future_frames`` after it (both at least one past the anchor)."""
    spec = TemporalSpec((history_frames - 1) / 10, future_frames / 10)
    return {"temporal": spec.as_dict(), **extra}


#: Epoch microseconds of frame zero -- a real clock, not one starting at 1970.
SCENE_START_US = 1_700_000_000_000_000


#: The lanelets of the fixture map, by ID: three successive lanes along +x (the route),
#: and one beside the first. Each is ``(x of its first point, y)``; a lane is 60 m long.
FIXTURE_LANES = {101: (0.0, 0.0), 102: (60.0, 0.0), 103: (120.0, 0.0), 201: (0.0, 3.5)}
FIXTURE_ROUTE = (101, 102, 103)
FIXTURE_CAMERAS = ("CAM_FRONT", "CAM_FRONT_LEFT", "CAM_BACK")


def make_scene(
    root: Path,
    *,
    with_gt: bool = True,
    name: str = "scene-000",
    with_route: bool = True,
    camera_offset_ns: int = 0,
    interval_ns: int = 100_000_000,
) -> Path:
    """Fabricate one byte-valid T4 scene under ``root``, stored as ``t4scene/``.

    The ego drives 0.5 m a frame along +x on lanelet 101 of :data:`FIXTURE_LANES`; with
    ``with_gt`` a car stands at (18, 4) and is absent from every 17th frame.

    :param name: the scene directory's leaf, so a test can build several.
    :param with_route: whether the Scene follows :data:`FIXTURE_ROUTE`.
    :param camera_offset_ns: how long after its row each camera image is taken.
    :param interval_ns: the time between consecutive frames.
    """
    from t4scene.data.route import RouteData, RouteSegment, RouteSequence

    rng = np.random.default_rng(7)
    relative = Path("fleet/vehicle-a/2026-01-01") / name
    scene = root / relative
    (scene / "data").mkdir(parents=True)

    lidar = []
    for _ in range(N_FRAMES):
        points = np.empty((12, 5), np.float32)
        points[:, :3] = rng.uniform(-30, 30, (12, 3)).astype(np.float32)
        points[:, 3] = rng.integers(0, 255, 12)
        points[:, 4] = rng.integers(0, 8, 12)
        lidar.append(points)
    write_lidar_pack(scene / "data" / "LIDAR_CONCAT.pack", lidar)

    times = SCENE_START_US * 1000 + np.arange(N_FRAMES, dtype=np.int64) * interval_ns
    poses = np.tile(np.eye(4), (N_FRAMES, 1, 1))
    poses[:, 0, 3] = np.arange(N_FRAMES) * 0.5
    goal = np.eye(4)
    goal[:3, 3] = (180.0, 3.0, 0.0)
    intrinsics = np.array([[1000.0, 0.0, 960.0], [0.0, 1000.0, 540.0], [0.0, 0.0, 1.0]])

    def cameras(time):
        return Cameras(
            {
                channel: Camera(
                    channel,
                    camera2ego_rotation=np.eye(3),
                    camera2ego_translation=np.zeros(3),
                    intrinsics=intrinsics,
                    timestamp_ns=int(time) + camera_offset_ns,
                )
                for channel in FIXTURE_CAMERAS
            }
        )

    def objects(frame, time):
        seen = frame % 17 != 0
        return Objects(
            boxes=BoxObjects(
                positions=np.array([[18.0, 4.0, 0.5]])[: int(seen)],
                headings=np.zeros(int(seen)),
                velocities=np.zeros((int(seen), 2)),
                labels=np.full(int(seen), 2, dtype=np.int64),  # car
                dimensions=np.array([[1.8, 4.2, 1.5]])[: int(seen)],
                track_ids=("car",)[: int(seen)],
                source_label=np.ones(int(seen), dtype=np.uint32),
            ),
            timestamp_ns=int(time),
            source_label_names={1: "car"},
        )

    route = RouteData(
        [RouteSegment(np.array([lane]), lane) for lane in FIXTURE_ROUTE], timestamp_ns=int(times[0])
    )
    recorded = T4Scene(
        scene_metadata=SceneMetadata(
            scene_id=relative.as_posix(),
            recording_id=relative.as_posix(),
            vehicle_id="vehicle-a",
            object_annotation_source="online" if with_gt else None,
        ),
        timestamps_ns=times,
        current_index=0,
        frame_indices=np.arange(N_FRAMES),
        ego=EgoSequence(
            poses_3d=poses,
            velocities_3d=np.tile([0.5, 0.5, 0.0], (N_FRAMES, 1)),
            accelerations_3d=np.zeros((N_FRAMES, 3)),
            angular_velocities_3d=np.zeros((N_FRAMES, 3)),
            tire_steering_angles=np.zeros(N_FRAMES),
            turn_indicators=np.arange(N_FRAMES) % 3,
            odometry_timestamps_ns=times,
            shape=EgoShape(
                length=4.8,
                width=1.9,
                wheel_base=2.75,
                base_link_to_front=3.775,
                base_link_to_rear_axle=0.0,  # the rear axle is 1.375 m behind the centre
            ),
            available=np.ones(N_FRAMES, bool),
        ),
        annotations=(
            ObjectSequence.from_frames([objects(f, t) for f, t in enumerate(times)])
            if with_gt
            else None
        ),
        routes=RouteSequence.from_samples([route] * N_FRAMES) if with_route else None,
        cameras=[cameras(time) for time in times],
        lidar=[Lidar(timestamp_ns=int(time)) for time in times],
        goal_poses_3d=np.tile(goal, (N_FRAMES, 1, 1)),
        global_origin_3d=np.eye(4),
    )
    writer = SceneDatasetWriter(
        root, profile={"mode": "range", "grid": {"interval_ns": interval_ns}}
    )
    writer.write(
        recorded,
        path=relative / "t4scene/scene.pb",
        sensor_resources=SensorResources(
            recording_id=relative.as_posix(),
            lidar_pack=(relative / "data/LIDAR_CONCAT.pack").as_posix(),
            frames=N_FRAMES,
            camera_names=tuple(FIXTURE_CAMERAS),
            annotation_source="online_tracker" if with_gt else None,
        ),
    )
    return scene


VIDEO_SCENE_DIR = "fleet/vehicle-a/2026-01-01/10-00-00"


def video_camera() -> Camera:
    # The camera-to-ego mapping measured on real T4 scenes: camera x -> ego -y,
    # camera y -> ego -z, camera z -> ego +x.  A gradient image keeps the
    # rendered frame from being uniform.
    rotation = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    gradient = np.linspace(0, 255, 64, dtype=np.uint8)
    image = np.broadcast_to(gradient[None, :, None], (48, 64, 3)).copy()
    return Camera(
        name="CAM_FRONT_WIDE",
        image=image,
        camera2ego_rotation=rotation,
        camera2ego_translation=np.array([1.3, 0.0, 1.9]),
        intrinsics=np.array([[50.0, 0, 32.0], [0, 50.0, 24.0], [0, 0, 1]]),
    )


def video_lidar() -> Lidar:
    # Points 5 m to the ego's left, so they never share a BEV pixel column with
    # the straight-ahead ground truth and their grey stays checkable.
    points = np.column_stack(
        [
            np.linspace(2.0, 30.0, 50),
            np.full(50, 5.0),
            np.zeros(50),
            np.ones(50),
            np.zeros(50),
        ]
    ).astype(np.float32)
    return Lidar(lidar_pc=points)


def video_scene(
    center: int = 10,
    with_camera: bool = True,
    with_lidar: bool = False,
    with_ego_shape: bool = True,
) -> T4Scene:
    """A window driving straight ahead at 5 m/s with a 4 s recorded future."""
    shape = EgoShape(
        wheel_base=2.7, length=4.8, width=1.9, base_link_to_front=3.75, base_link_to_rear_axle=0.0
    )
    frames = []
    for step, x in enumerate((-3.0, -2.0, -1.0, 0.0)):
        frames.append(
            T4Frame(
                frame_index=center - 3 + step,
                timestamp_ns=step * 100_000_000,
                ego_status=EgoStatus.from_planar(
                    ego_pose=np.array([x, 0.0, 0.0], dtype=np.float32),
                    ego_velocity=np.array([5.0, 0.0], dtype=np.float32),
                    ego_acceleration=np.zeros(2, dtype=np.float32),
                    ego_shape=shape if with_ego_shape else None,
                ),
                cameras=Cameras({"CAM_FRONT_WIDE": video_camera()}) if with_camera else None,
                lidar=video_lidar() if with_lidar else None,
            )
        )
    # 40 future frames at 10 Hz: x = 5t, so the default 8-pose/0.5 s grid
    # resamples to exactly x = 2.5, 5.0, ..., 20.0.
    future = np.column_stack([np.linspace(0.5, 20.0, 40), np.zeros(40), np.zeros(40)]).astype(
        np.float32
    )
    return T4Scene.from_frames(
        scene_metadata=SceneMetadata(
            scene_id=f"{VIDEO_SCENE_DIR}@{center}", recording_id=VIDEO_SCENE_DIR
        ),
        frames=frames,
        future_frames=[
            T4Frame(
                frame_index=center + i + 1,
                timestamp_ns=frames[-1].timestamp_ns + (i + 1) * 100_000_000,
                ego_status=EgoStatus.from_planar(ego_pose=pose),
            )
            for i, pose in enumerate(future)
        ],
    )


def edit_recording(scene_dir: Path, edit) -> Path:
    """Rewrite a fixture scene's recording: ``edit`` takes the stored ``T4Scene`` and
    returns the one to store instead (``dataclasses.replace`` of it, or itself edited)."""
    import hashlib

    from t4scene.protobuf import t4_scene_pb2

    path = Path(scene_dir) / "t4scene" / "scene.pb"
    stored = T4Scene.from_proto(t4_scene_pb2.T4Scene.FromString(path.read_bytes()))
    payload = edit(stored).to_proto().SerializeToString()
    path.write_bytes(payload)
    # The header states the recording's digest, as the producer writes it.
    index_path = path.with_name("manifest.json")
    index = json.loads(index_path.read_text())
    if "scene_sha256" in index:
        index["scene_sha256"] = hashlib.sha256(payload).hexdigest()
        index_path.write_text(json.dumps(index))
    return Path(scene_dir)


def recording_window(
    scene_dir: Path,
    root: Path,
    frame: int,
    *,
    history: int = 4,
    future: int = 0,
    sensors=NO_SENSORS,
    fields=None,
) -> T4Scene:
    """The window around LiDAR ``frame`` of the recording at ``scene_dir``: ``history``
    rows up to and including the frame's row and ``future`` rows after it."""
    recording = Path(scene_dir).relative_to(root).as_posix()
    stored = StoredScene(Path(scene_dir), recording)
    try:
        return stored.window(stored.row(frame), history, future, fields=fields, sensors=sensors)
    finally:
        stored.close()


def store_the_map(scene, root, lights=None, osm=None):
    """Store the fixture map in the Scene, as the producer does: the Scene carries a
    reference, the map resource sits in ``root``'s map store.

    ``make_scene`` stores no map, and the gates that read one (post-goal, green-light
    waits) read it from the stored Scene, so a scene they act on needs this first.

    :param lights: ``{lanelet id: signal group}`` for the lanes a light controls.
    :param osm: the Autoware OSM (local coordinates) to store instead of the fixture lanes.
    """
    import hashlib
    import json

    from t4scene import T4Scene
    from t4scene.autoware import load_autoware_map
    from t4scene.protobuf import t4_scene_pb2
    from t4scene.protobuf.maps import MapResourceStore

    from tests.fixtures.maps import write_lane_map

    if osm is None:
        osm = write_lane_map(root / "maps/7/7-1/lanelet2_map.osm", FIXTURE_LANES, lights=lights)
    data = load_autoware_map(osm)
    resources = MapResourceStore()
    resource = resources.export_map(data)
    resource_path = root / "maps/7/7-1/t4scene/map.pb"
    resource_path.parent.mkdir(parents=True, exist_ok=True)
    resource_path.write_bytes(resource.SerializeToString(deterministic=True))
    path = scene / "t4scene/scene.pb"
    recorded = T4Scene.from_proto(t4_scene_pb2.T4Scene.FromString(path.read_bytes()))
    recorded.map = data
    payload = recorded.to_proto(map_resources=resources).SerializeToString()
    path.write_bytes(payload)
    # A cloned tree's scenes still name the original tree's map: point them at the clone's,
    # and state the new digests, as the producer records the files it wrote them with.
    header = scene / "t4scene/manifest.json"
    index = json.loads(header.read_text())
    index["scene_sha256"] = hashlib.sha256(payload).hexdigest()
    index["map"]["resource"] = str(resource_path)
    header.write_text(json.dumps(index))


def display_scene_dir(tmp_path, tilt_front_down: bool = False, edit_extrinsics=None):
    """A scene directory with just enough calibration for camera selection.

    Camera-to-ego rotation follows the measured T4 convention (camera z is the
    optical axis).  CAM_FRONT looks down the road, CAM_FRONT_WIDE is pitched
    about 48 degrees at the asphalt, and the traffic-light camera also points
    forward -- exactly the situation that name preferences get wrong.  With
    ``tilt_front_down`` the two front cameras swap.

    :param edit_extrinsics: called with the ``[3, 4, 4]`` camera-to-ego matrices before
        they are stored in the Scene's camera records.
    """
    from dataclasses import replace

    from PIL import Image

    names = ["CAM_FRONT", "CAM_FRONT_WIDE", "CAM_TRAFFIC_LIGHT_FAR"]
    level = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]])
    tilted = level.copy()
    tilted[:, 2] = [0.669, 0.0, -0.743]  # optical axis 48 degrees down

    extrinsics = np.stack([np.eye(4)] * 3)
    extrinsics[0, :3, :3] = tilted if tilt_front_down else level
    extrinsics[1, :3, :3] = level if tilt_front_down else tilted
    extrinsics[2, :3, :3] = level
    extrinsics[:, :3, 3] = [1.3, 0.0, 1.9]
    if edit_extrinsics is not None:
        edit_extrinsics(extrinsics)
    intrinsics = np.array([[50.0, 0, 32.0], [0, 50.0, 24.0], [0, 0, 1]])

    scene = make_scene(tmp_path)

    def calibrate(recorded):
        rig = Cameras(
            {
                name: Camera(
                    name,
                    camera2ego_rotation=extrinsics[i, :3, :3],
                    camera2ego_translation=extrinsics[i, :3, 3],
                    intrinsics=intrinsics,
                )
                for i, name in enumerate(names)
            }
        )
        return replace(recorded, cameras=[rig] * len(recorded.timestamps_ns))

    edit_recording(scene, calibrate)
    index_path = scene / "t4scene" / "manifest.json"
    index = json.loads(index_path.read_text())
    index["cameras"] = {"names": names}
    index_path.write_text(json.dumps(index))

    gradient = np.linspace(0, 255, 64, dtype=np.uint8)
    image = np.broadcast_to(gradient[None, :, None], (48, 64, 3))
    for name in names:
        (scene / "data" / name).mkdir(parents=True)
        Image.fromarray(image).save(scene / "data" / name / "00007.jpg")
    return scene
