"""Simulator recordings read on the clock and rows of the recorded Scenes they replay."""

import json
from concurrent.futures import Future
from concurrent.futures.process import BrokenProcessPool
from contextlib import closing
from dataclasses import replace

import numpy as np
import pytest

pytest.importorskip("rosbag2_py")

import rosbag2_py
from autoware_perception_msgs.msg import ObjectClassification, Shape, TrackedObject, TrackedObjects
from nav_msgs.msg import Odometry
from rclpy.serialization import serialize_message

from e2e_devkit.cli import main as cli_main
from e2e_devkit.cli import store_executed_scenes
from e2e_devkit.data.rosbag.execution import INPUTS, executed_scene, off_row_times_unknown
from e2e_devkit.data.t4.source import SceneSource
from e2e_devkit.data.t4.writer import SceneDatasetWriter
from e2e_devkit.evaluation.closed_loop.margin import RecordedMarginEpisode
from e2e_devkit.evaluation.recording import EvaluationRunReader
from e2e_devkit.evaluation.runner import EvaluationRunner
from tests.fixtures.margin import RIGHT, SHAPE, TICKS, ego_poses, road_user, scene
from tests.fixtures.rosbag import BASE, stamp, topic_metadata, write_bag

ROW_NS = 100_000_000
#: The simulator's clock runs this far ahead of the recording it replays.
OFFSET_NS = 86_400_000_000_123
SPEED = 5.0  # m/s along +x, as ego_poses(lateral=RIGHT) drives


def odometry(time, x, y, yaw, child="base_link"):
    message = stamp(Odometry(), time)
    message.header.frame_id, message.child_frame_id = "map", child
    message.pose.pose.position.x, message.pose.pose.position.y = float(x), float(y)
    message.pose.pose.orientation.z = float(np.sin(yaw / 2))
    message.pose.pose.orientation.w = float(np.cos(yaw / 2))
    message.twist.twist.linear.x = SPEED
    return message


def car(time, x, y):
    obj = TrackedObject()
    obj.object_id.uuid[0] = 7
    obj.existence_probability = 1.0
    obj.classification = [ObjectClassification(label=ObjectClassification.CAR, probability=1.0)]
    obj.kinematics.pose_with_covariance.pose.position.x = float(x)
    obj.kinematics.pose_with_covariance.pose.position.y = float(y)
    obj.kinematics.pose_with_covariance.pose.orientation.w = 1.0
    obj.shape.type = Shape.BOUNDING_BOX
    obj.shape.dimensions.x, obj.shape.dimensions.y, obj.shape.dimensions.z = 4.5, 1.8, 1.5
    message = stamp(TrackedObjects(objects=[obj]), time)
    message.header.frame_id = "map"
    return message


def recorded_scene():
    """The recorded drive: the ego on the right lane at 5 m/s, a car parked 30 m ahead."""
    recorded = scene(
        ego_poses(lateral=lambda t: np.full_like(t, RIGHT)),
        [road_user("parked", 1, 30.0, -RIGHT)],
    )
    return replace(
        recorded,
        scene_metadata=replace(recorded.scene_metadata, recording_id="drive-a", tags=("a:b",)),
        timestamps_ns=BASE + np.arange(TICKS, dtype=np.int64) * ROW_NS,
    )


def simulator_bag(
    path, *, start_s=-0.5, end_s=(TICKS - 1) * 0.1, period_s=0.02, gap_s=None, car_speed=0.0
):
    """The simulator's recording: the ego drives the recorded path; odometry at 50 Hz and
    the car at 30 Hz, both off the 0.1 s rows, all on the simulator's clock."""
    rows = []
    for t in np.arange(start_s, end_s + 1e-9, period_s) + 0.003:
        if gap_s is not None and gap_s[0] < t < gap_s[1]:
            continue
        time = BASE + OFFSET_NS + round(t * 1e9)
        rows.append((INPUTS["odometry"], odometry(time, SPEED * t, RIGHT, 0.0), time))
    for t in np.arange(start_s, end_s, 1 / 30) + 0.011:
        time = BASE + OFFSET_NS + round(t * 1e9)
        rows.append((INPUTS["annotations"], car(time, 30.0 + car_speed * t, -RIGHT), time))
    return write_bag(path, rows)


def unknown_objects_bag(path):
    """A recording whose objects topic has a message type this environment does not have."""
    writer = rosbag2_py.SequentialWriter()
    writer.open(
        rosbag2_py.StorageOptions(uri=str(path), storage_id="sqlite3"),
        rosbag2_py.ConverterOptions("", ""),
    )
    writer.create_topic(topic_metadata(INPUTS["odometry"], "nav_msgs/msg/Odometry"))
    writer.create_topic(topic_metadata(INPUTS["annotations"], "missing_msgs/msg/Objects"))
    for t in np.arange(-0.5, 4.0, 0.02) + 0.003:
        time = BASE + OFFSET_NS + round(t * 1e9)
        writer.write(
            INPUTS["odometry"], serialize_message(odometry(time, SPEED * t, RIGHT, 0.0)), time
        )
        writer.write(INPUTS["annotations"], bytes(8), time)
    del writer
    return path


def recorded_dataset(path, names):
    """The recorded drive stored once per Scene ID."""
    recorded = recorded_scene()
    writer = SceneDatasetWriter(
        path, profile={"mode": "window", "grid": {"interval_ns": 100000000}}
    )
    for name in names:
        writer.write(
            replace(recorded, scene_metadata=replace(recorded.scene_metadata, scene_id=name)),
            name=name,
        )
    writer.finish()
    return path / "index.json"


def test_an_executed_scene_joins_its_recording_for_the_judges(tmp_path):
    recorded = recorded_scene()
    run, notes = executed_scene(
        recorded,
        simulator_bag(tmp_path / "run"),
        clock_offset_ns=OFFSET_NS,
        max_gap_s=0.2,
    )
    assert np.array_equal(run.timestamps_ns, recorded.timestamps_ns)
    # The recording's identity, with the origin of the objects the generator made.
    assert run.scene_metadata == replace(recorded.scene_metadata, object_annotation_source="online")
    assert run.ego.shape == SHAPE
    np.testing.assert_allclose(run.ego.poses, recorded.ego.poses, atol=1e-9)
    # The car arrives every 1/30 s, never on a row: its batch times are unknown.
    assert np.ma.getmaskarray(run.annotations.timestamps_ns).all()
    assert notes["rows"] == notes["annotation_times_made_unknown"] == TICKS
    assert notes["truncated"] is False
    episode = RecordedMarginEpisode(recorded, kind="avoidance")
    assert (
        episode.join(run).inputs.executed_scene.annotations is not None
    )  # the alignment checks pass


def test_moving_executed_objects_keep_the_scene_grid_and_storage(tmp_path):
    """A nonzero clock offset and history preserve moving objects on the Scene grid and in storage."""
    recorded = replace(recorded_scene(), current_index=4)
    bag = simulator_bag(tmp_path / "moving", car_speed=2.0)
    options = {"clock_offset_ns": OFFSET_NS, "max_gap_s": 0.2}
    run, _ = executed_scene(recorded, bag, **options)
    assert run.current_index == recorded.current_index
    np.testing.assert_array_equal(run.timestamps_ns, recorded.timestamps_ns)
    positions = run.annotations.values.boxes.positions
    assert positions[-1, 0] > positions[0, 0]

    writer = SceneDatasetWriter(
        tmp_path / "stored", profile={"mode": "window", "grid": {"interval_ns": 100000000}}
    )
    writer.write(run)
    writer.finish()
    with closing(SceneSource(tmp_path / "stored")) as source:
        restored = source.get_scene(0, fields={"annotations"})
        assert restored.to_proto().annotations == run.to_proto().annotations


@pytest.mark.parametrize(
    ("run", "refusal"),
    [
        ({"start_s": 0.05}, "starts after the recorded Scene's first row"),
        # 0.28 s without odometry; rows 21 and 22 lie within 0.2 s of a sample on each side.
        ({"gap_s": (2.02, 2.27)}, r"gap over 0.2 s at rows \[21, 22\]"),
    ],
    ids=["starts late", "stalls"],
)
def test_a_run_that_does_not_cover_its_rows_is_refused(tmp_path, run, refusal):
    with pytest.raises(ValueError, match=refusal):
        executed_scene(
            recorded_scene(),
            simulator_bag(tmp_path / "run", **run),
            clock_offset_ns=OFFSET_NS,
            max_gap_s=0.2,
        )


def test_off_row_batch_times_of_a_recorded_scene_become_unknown():
    recorded = recorded_scene()
    rows = recorded.timestamps_ns
    times = np.ma.masked_array(rows.copy(), mask=np.arange(TICKS) == 5)
    times[3] += 5_000_000  # a batch 5 ms after its row
    with_times = replace(recorded, annotations=replace(recorded.annotations, timestamps_ns=times))
    scene, counts = off_row_times_unknown(with_times)
    assert counts == {"annotation_times_made_unknown": 1, "signal_times_made_unknown": 0}
    unknown = np.ma.getmaskarray(scene.annotations.timestamps_ns)
    assert np.flatnonzero(unknown).tolist() == [3, 5]
    assert np.array_equal(scene.annotations.timestamps_ns.compressed(), np.delete(rows, [3, 5]))


def test_the_command_stores_runs_in_order_and_lists_refusals(tmp_path):
    simulator_bag(tmp_path / "run-b", end_s=4.0)
    unknown_objects_bag(tmp_path / "run-e")
    (tmp_path / "b.xml").write_text(
        "<testsuites><testsuite><testcase><failure/></testcase></testsuite></testsuites>"
    )
    (tmp_path / "d.xml").write_text("<testsuites><testsuite><testcase>")  # cut off
    runs = {
        "b": {"bag": "run-b", "clock_offset_ns": OFFSET_NS, "junit": "b.xml"},
        "a": {"bag": "run-b", "clock_offset_ns": 0},  # the wrong clock
        "c": {"bag": "run-b", "clock_offset_ns": OFFSET_NS},
        "e": {"bag": "run-e", "clock_offset_ns": OFFSET_NS},
        "d": {"bag": "run-b", "clock_offset_ns": OFFSET_NS, "junit": "d.xml"},
    }
    (tmp_path / "runs.json").write_text(json.dumps(runs))
    argv = ["--recorded", str(recorded_dataset(tmp_path / "recorded", runs)), "--runs"]
    argv += [str(tmp_path / "runs.json"), "--output-dir", str(tmp_path / "out"), "--workers", "2"]
    assert cli_main(["store-executed-scenes", *argv]) == 1
    report = json.loads((tmp_path / "out/report.json").read_text())
    assert report["refused"] == ["a", "e"]
    assert report["runs"]["a"]["refused"].startswith("ValueError: the run's ego odometry starts")
    assert report["runs"]["e"]["refused"].startswith("ValueError: unexpected type")
    assert "traceback" not in report["runs"]["a"] and "traceback" not in report["runs"]["e"]
    assert report["runs"]["b"]["rows"] == 41 and report["runs"]["b"]["truncated"] is True
    assert report["runs"]["d"]["simulator_result"] == "error"
    assert "is not a JUnit report" in report["runs"]["d"]["simulator_result_note"]
    stored = SceneSource(tmp_path / "out/index.json")
    assert [stored.sample_metadata(i).scene_id for i in range(len(stored))] == ["b", "c", "d"]
    assert stored.sample_metadata(0).tags == ("a:b", "simulator_result:failure")
    assert stored.sample_metadata(1).tags == ("a:b",)  # no JUnit report given
    assert stored.sample_metadata(2).tags == ("a:b", "simulator_result:error")
    index = json.loads((tmp_path / "out/index.json").read_text())
    assert len(index["maps"]) == 1 and {s["map_id"] for s in index["samples"]} == set(index["maps"])
    for position in range(3):
        executed = stored.get_scene(position, fields={"ego", "map"})
        assert executed.map is not None and len(executed.timestamps_ns) == 41

    reader = EvaluationRunReader(tmp_path / "out/evaluation/run.json")
    cases = list(reader)
    assert [case.case_id for case in cases] == list(runs)
    assert [case.status for case in cases] == ["failed", "error", "completed", "error", "error"]
    assert all(not case.errors for case in cases)
    assert cases[0].reference_scene.map is not None and cases[0].executed_scene.map is not None
    assert cases[1].executed_scene is None
    assert cases[1].tags == ("a:b",)
    health = EvaluationRunner({"health": {"type": "simulation_health"}}).evaluate(reader)
    summary = health["summary"]["health"]
    assert summary["unavailable"] == 4
    assert summary["aggregate"]["attempted"] == summary["aggregate"]["completed"] == 1


class PoolWhoseWorkerDies:
    """A process pool run in this process; its worker dies on the run "dies", which
    breaks the pool for every run not finished by then, as a dead worker process does."""

    def __init__(self, workers, initializer, initargs):
        initializer(*initargs)
        self.broken = False

    def __enter__(self):
        return self

    def __exit__(self, *_):
        return False

    def submit(self, fn, job):
        future = Future()
        self.broken = self.broken or job[1] == "dies"
        if self.broken:
            future.set_exception(BrokenProcessPool("a worker died"))
        else:
            future.set_result(fn(job))
        return future


def test_a_worker_that_dies_keeps_the_runs_stored_before_it(tmp_path, monkeypatch):
    import torch

    monkeypatch.setattr(store_executed_scenes, "process_pool", PoolWhoseWorkerDies)
    monkeypatch.setattr(store_executed_scenes, "_WORKER", None)
    monkeypatch.setattr(
        torch, "set_num_threads", lambda _: None
    )  # the worker's, not this process's
    simulator_bag(tmp_path / "run", end_s=4.0)
    runs = {name: {"bag": "run", "clock_offset_ns": OFFSET_NS} for name in ("a", "dies", "c")}
    (tmp_path / "runs.json").write_text(json.dumps(runs))
    argv = ["--recorded", str(recorded_dataset(tmp_path / "recorded", runs)), "--runs"]
    argv += [str(tmp_path / "runs.json"), "--output-dir", str(tmp_path / "out")]
    assert cli_main(["store-executed-scenes", *argv]) == 1
    report = json.loads((tmp_path / "out/report.json").read_text())
    assert report["refused"] == ["c", "dies"] and report["stored"] == 1
    assert report["runs"]["c"]["refused"] == "BrokenProcessPool: a worker died"
    stored = SceneSource(tmp_path / "out/index.json")
    assert [stored.sample_metadata(i).scene_id for i in range(len(stored))] == ["a"]
