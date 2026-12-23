"""Recorded planning records, sources, drivers and Scenes for open-loop tests."""

from pathlib import Path

import numpy as np
from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import EgoSequence, EgoShape
from t4scene.data.objects import BoxObjects, Objects, ObjectSequence
from t4scene.requirements import SceneRequirements

from e2e_devkit.drivers.contract import SessionDriver
from e2e_devkit.evaluation.base.episode_evaluator import PlanningRecord
from e2e_devkit.evaluation.evaluators.proposal_score.constants import PDM_HORIZON_FRAMES
from tests.fixtures.maps import scene_with_native_map
from tests.fixtures.objects import scene_boxes
from tests.fixtures.plans import ego_plan, plan_of, recorded_future

#: What the test Drivers read: the ego history of the standard 111-row Scene.
EGO_HISTORY = SceneRequirements(fields=frozenset({"ego"}), history_frames=30)


def record(offset=0, *, missing_evidence=False):
    scene = scene_with_native_map()
    scene.timestamps_ns += round(offset * 1e9)
    for row in scene.routes.rows:
        row.timestamp_ns += round(offset * 1e9)
    scene.global_origin_3d[0, 3] += offset * 5
    scene.scene_metadata.recording_id = "recording"
    scene.scene_metadata.scene_id = f"sample-{offset}"
    empty = Objects(
        boxes=BoxObjects(
            positions=np.empty((0, 3)),
            dimensions=np.empty((0, 3)),
            headings=np.empty(0),
            velocities=np.empty((0, 2)),
            labels=np.empty(0, dtype=int),
        )
    )
    scene.annotations = ObjectSequence.from_frames([empty] * len(scene.timestamps_ns))
    if missing_evidence:
        scene.routes = scene.traffic_lights = None
    return PlanningRecord(
        timestamp_ns=int(scene.current_frame.timestamp_ns),
        planning_scene=scene,
        planner_output=ego_plan(recorded_future(scene, 40, 0.1, current_ego_local=True), scene),
    )


def observed_record(offset=0):
    current = record(offset)
    scene = current.planning_scene
    scene.ego.odometry_timestamps_ns = scene.timestamps_ns.copy()
    scene.ego.turn_indicators = np.ones(len(scene.timestamps_ns), dtype=np.int64)
    scene.ego.turn_indicators[scene.current_index + 2 : scene.current_index + 7] = 2
    scene.annotations = ObjectSequence.from_frames(
        [
            scene_boxes(
                np.array([[15 + (i - scene.current_index) * 0.3, 0, 0, 2, 4, 1, 0, 3, 0]]),
                np.array([0]),
            )
            for i in range(len(scene.timestamps_ns))
        ]
    )
    return current


class Source:
    calls = []

    def __init__(self, times=(0, 0.1, 0.2, 0.4, 0.5, 0.6), recording_count=1):
        self.scenes = [record(t).planning_scene for t in times]
        for i, scene in enumerate(self.scenes):
            scene.scene_metadata.recording_id = f"recording-{i // 3 % recording_count}"

    def __len__(self):
        return len(self.scenes)

    def sample_recording_id(self, index):
        return self.sample_metadata(index).recording_id

    def sample_metadata(self, index):
        return self.scenes[index].scene_metadata

    def get_scene(self, index, *, fields):
        self.calls.append(fields)
        return self.scenes[index]

    def close(self):
        pass


class Driver(SessionDriver):
    """Recorded-reference predictions that stand in for a torch model in scorer tests."""

    calls = []
    runs_torch = True
    requirements = EGO_HISTORY

    def __init__(self, *, device):
        super().__init__()
        self.device = device

    def plan_batch(self, scenes, sessions, *, model_batch=None):
        self.calls.append(len(scenes))
        return [
            ego_plan(
                recorded_future(scene, 40, 0.1, current_ego_local=True),
                timestamp_ns=int(scene.timestamps_ns[scene.current_index]),
            )
            for scene in scenes
        ]


SOURCE_HZ = 10.0


def write_predictions(tmp_path: Path, data_list):
    """Replay only the selected rows."""
    from e2e_devkit.data.t4.datalists import load_data_list
    from e2e_devkit.data.t4.plan_files import row_plans, write_ego_plans
    from e2e_devkit.data.t4.stored import StoredScene

    list_path = data_list.write(tmp_path / "windows.datalist.json")
    listing = load_data_list(list_path)
    (recording,) = listing.scene_dirs
    plans_path = tmp_path / "predictions"
    stored = StoredScene(listing.absolute_scene_dir(recording), recording)
    history = listing.temporal.history_span + 1
    future = listing.temporal.future_span
    try:
        poses = [
            recorded_future(
                stored.window(stored.row(center), history, future), PDM_HORIZON_FRAMES, 0.1
            )
            for _, center in listing
        ]
    finally:
        stored.close()
    write_ego_plans(
        plans_path,
        row_plans(listing, list(listing), np.stack(poses), interval_s=1 / SOURCE_HZ),
    )
    return list_path, plans_path


def scene(identity="sample", speed=1.0, future=80):
    """A Scene of 30 history rows, the current row and `future` recorded rows at 10 Hz.

    The ego drives `speed` along +x.
    """
    rows = 31 + future
    times = np.arange(rows, dtype=np.int64) * 100_000_000
    x = (np.arange(rows) - 30) * 0.1 * speed
    return T4Scene(
        SceneMetadata(identity, "recording"),
        times,
        30,
        ego=EgoSequence.from_planar(
            poses=np.column_stack((x, np.zeros((rows, 2)))),
            shape=EgoShape(
                length=4.0,
                width=2.0,
                wheel_base=2.5,
                base_link_to_front=3.0,
                base_link_to_rear_axle=0.0,
            ),
        ),
        global_origin_3d=np.eye(4),
    )


def prediction(speed=1.0, scene=None):
    """A straight 8 s plan at ``speed``, the plan of ``scene`` at its anchor when given."""
    return ego_plan(
        plan_of(np.column_stack((np.arange(1, 81) * 0.1 * speed, np.zeros((80, 2))))),
        scene,
    )
