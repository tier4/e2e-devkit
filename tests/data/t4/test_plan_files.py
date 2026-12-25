"""Planning outputs of a T4Scene `PlanningOutputs` batch (converts, stores and replays), and the constant-velocity floor agent."""

import numpy as np
import pytest
import torch
from t4scene import (
    OutputProducer,
    PlanningOutput,
    PlanningOutputMetadata,
    PlanningOutputs,
    SceneMetadata,
    T4Scene,
)
from t4scene.data.ego import EgoSequence

from e2e_devkit.data.t4 import plan_files
from e2e_devkit.data.t4.plan_files import (
    link_plan_files,
    plan_index,
    read_ego_plans,
    read_plan_files,
    write_ego_plans,
)
from e2e_devkit.data.window_id import plan_key
from e2e_devkit.drivers.stored_plans import EgoPlansDriver
from e2e_devkit.evaluation.runtime.construction import factory
from tests.drivers.test_scene_open_loop import (  # noqa: F401
    Planner,
    errors,
    planned,
    prediction,
    scene,
)
from tests.fixtures.datalist import identified
from tests.fixtures.plans import ego_plan


def test_poses_become_the_plan_of_a_scene_anchor():
    from e2e_devkit.data.t4.plan_files import batch_plans

    poses = prediction(count=3, offset=0.25).poses[0]
    (batch,) = batch_plans([("recording@500ms", 500_000_000)], poses[None], interval_s=0.5)
    batch.validate()
    (plan,) = batch.outputs
    assert batch.meta.scene_id == "recording@500ms"
    assert (plan.timestamp_ns, plan.interval_ns) == (500_000_000, 500_000_000)
    # One candidate; its poses are the given ones, in the same axes and on the same grid.
    assert plan.poses.shape == (1, 3, 3)
    assert plan.timestamps_ns().tolist() == [1_000_000_000, 1_500_000_000, 2_000_000_000]
    np.testing.assert_array_equal(plan.poses[0], poses)
    # 1/3 s is not a whole number of nanoseconds: the grid is refused, not rounded.
    with pytest.raises(ValueError, match="whole number of nanoseconds"):
        batch_plans([("s", 0)], poses[None], interval_s=1 / 3)


def test_stored_plans_score_like_the_planner_that_made_them(scene, tmp_path):  # noqa: F811
    planner = Planner(prediction(offset=3.0))
    direct = errors(planned(planner, scene), scene)

    producer = OutputProducer("fixture-planner", "r1")
    plan = ego_plan(prediction(offset=3.0), scene)
    batch = PlanningOutputs(PlanningOutputMetadata(scene.scene_metadata.scene_id, producer), [plan])
    path = write_ego_plans(tmp_path / "plans", [batch])
    assert [stored.meta.producer for stored in read_ego_plans(path)] == [producer]
    # The same factory form a `driver:` configuration uses.
    driver = factory(
        {
            "factory": "e2e_devkit.drivers.stored_plans:EgoPlansDriver.from_directory",
            "kwargs": {"path": str(path)},
        },
        device="cpu",
    )
    assert driver.name == "fixture-planner" and not driver.requirements.requested_fields
    assert errors(planned(driver, scene), scene) == direct


def test_a_scene_without_a_stored_plan_is_an_error(scene):  # noqa: F811
    plans = [
        PlanningOutputs(
            PlanningOutputMetadata("another-recording"),
            [PlanningOutput(500_000_000, 500_000_000, np.zeros((1, 2, 3)))],
        )
    ]
    with pytest.raises(ValueError, match="no stored ego plan for Scene 'recording@500ms'"):
        EgoPlansDriver(plans).drive_batch([scene])
    assert EgoPlansDriver(plans).name == "ego-plans"


def test_batch_plans_key_plans_as_the_scene_windows_are(tmp_path):
    from e2e_devkit.data.t4.plan_files import batch_plans, row_plans
    from e2e_devkit.data.t4.source import SceneSource
    from tests.fixtures.scene import make_scene, window_manifest

    recording = make_scene(tmp_path).relative_to(tmp_path).as_posix()
    rows = [(recording, 35), (recording, 30)]
    listing = identified(root=tmp_path, rows=rows, manifest=window_manifest(31, 80))
    poses = np.random.default_rng(0).normal(size=(2, 5, 4)).astype(np.float32)

    with SceneSource(listing, verify_scenes=False) as source:
        windows = [source.window(recording, frame) for _, frame in rows]
        stored = source.stored(recording)
        stored_anchors = [stored.anchor(stored.row(frame)) for _, frame in rows]
    anchors = [
        (window.scene_metadata.scene_id, window.timestamps_ns[window.current_index])
        for window in windows
    ]
    assert stored_anchors == [(i, int(t)) for i, t in anchors]
    plans = plan_index(batch_plans(anchors, poses, interval_s=0.1))

    # The anchor a window carries is the one a data-list row is converted to.
    by_key = plan_index(row_plans(listing, rows, poses, interval_s=0.1))
    # A tensor as a model's validation step has it, still on the graph.
    tensor = torch.from_numpy(poses).requires_grad_()
    by_tensor = plan_index(row_plans(listing, rows, tensor, interval_s=0.1))
    flat = {(window, anchor): plan for window, at in plans.items() for anchor, plan in at.items()}
    assert set(flat) == {plan_key(window) for window in windows}
    for (window, anchor), plan in flat.items():
        plan.validate()
        np.testing.assert_array_equal(plan.poses, by_key[window][anchor].poses)
        np.testing.assert_array_equal(plan.poses, by_tensor[window][anchor].poses)


def test_batch_plans_resample_a_slower_model_onto_the_scene_grid():
    import numpy as np

    from e2e_devkit.data.t4.plan_files import batch_plans

    poses = np.stack([np.arange(1, 5) * 1.0, np.zeros(4), np.zeros(4)], axis=-1)[None]
    (batch,) = batch_plans(
        [("scene", 0)],
        poses,
        interval_s=0.5,
        resample_to=(20, 0.1),
    )
    (plan,) = batch.outputs
    assert plan.interval_ns == 100_000_000 and plan.poses.shape == (1, 20, 3)
    np.testing.assert_allclose(plan.poses[0, -1], [2 * 1.0 * 2.0, 0, 0], atol=1e-5)


def test_a_plan_directory_holds_one_batch_per_scene(tmp_path):
    batch = PlanningOutputs(
        PlanningOutputMetadata("scene@1"), [PlanningOutput(0, 100_000_000, np.zeros((1, 2, 3)))]
    )
    directory = write_ego_plans(tmp_path / "plans", [batch])
    assert [stored.meta.scene_id for stored in read_ego_plans(directory)] == ["scene@1"]
    with pytest.raises(ValueError, match="two plan batches for Scene 'scene@1'"):
        write_ego_plans(tmp_path / "twice", [batch, batch])
    # A stale directory is never written into; a missing one is never read as empty.
    with pytest.raises(FileExistsError):
        write_ego_plans(directory, [batch])
    with pytest.raises(ValueError, match="not a plan directory"):
        read_ego_plans(tmp_path / "missing")


def _batch(scene_id, producer=None):
    return PlanningOutputs(
        PlanningOutputMetadata(scene_id, producer),
        [PlanningOutput(0, 100_000_000, np.zeros((1, 2, 3)))],
    )


def test_plan_reader_rejects_a_decodable_batch_with_an_invalid_time_grid(tmp_path):
    """Validate prediction rows even when all Scene identifiers are unique."""
    message = _batch("scene@1").to_proto()
    message.outputs[0].interval_ns = 0
    (tmp_path / "plans.pb").write_bytes(message.SerializeToString())
    with pytest.raises(ValueError, match="interval_ns"):
        read_plan_files([tmp_path])


def test_a_failed_export_leaves_no_plan_set_and_can_be_retried(tmp_path, monkeypatch):
    batches = [_batch("scene@1"), _batch("scene@2")]
    write = plan_files.write_bytes_atomic
    calls = []

    def fail_second(path, value):
        calls.append(path)
        if len(calls) == 2:
            raise OSError("disk full")
        return write(path, value)

    monkeypatch.setattr(plan_files, "write_bytes_atomic", fail_second)
    with pytest.raises(OSError, match="disk full"):
        write_ego_plans(tmp_path / "plans", batches)
    assert list(tmp_path.iterdir()) == []

    monkeypatch.setattr(plan_files, "write_bytes_atomic", write)
    directory = write_ego_plans(tmp_path / "plans", batches)
    assert {stored.meta.scene_id for stored in read_ego_plans(directory)} == {"scene@1", "scene@2"}
    assert [path.name for path in tmp_path.iterdir()] == ["plans"]


def _merge(shards, destination):
    return link_plan_files(read_plan_files(shards), destination)


def test_plan_sets_merge_by_linking_their_files_with_their_producers(tmp_path):
    producer = OutputProducer("model", "r7")
    first = write_ego_plans(tmp_path / "a", [_batch("scene@1", producer)])
    second = write_ego_plans(tmp_path / "b", [_batch("scene@2", producer)])
    empty = write_ego_plans(tmp_path / "empty", [])

    merged = _merge([first, second, empty], tmp_path / "merged")

    batches = {stored.meta.scene_id: stored for stored in read_ego_plans(merged)}
    assert set(batches) == {"scene@1", "scene@2"}
    assert all(stored.meta.producer == producer for stored in batches.values())
    with pytest.raises(ValueError, match="two plan batches for Scene 'scene@1'"):
        _merge([first, first], tmp_path / "twice")
    assert not (tmp_path / "twice").exists()


def test_a_merge_refuses_a_missing_shard(tmp_path):
    first = write_ego_plans(tmp_path / "a", [_batch("scene@1")])
    with pytest.raises(ValueError, match="not a plan directory"):
        _merge([first, tmp_path / "missing"], tmp_path / "merged")
    assert not (tmp_path / "merged").exists()


def test_merged_files_are_named_by_their_scene_not_their_source_file(tmp_path):
    first = write_ego_plans(tmp_path / "a", [_batch("scene@1")])
    second = write_ego_plans(tmp_path / "b", [_batch("scene@2")])
    for shard in (first, second):
        (file,) = shard.glob("*.pb")
        file.rename(shard / "output.pb")

    merged = _merge([first, second], tmp_path / "merged")

    assert {stored.meta.scene_id for stored in read_ego_plans(merged)} == {"scene@1", "scene@2"}


def test_two_publishers_never_both_succeed_even_over_an_empty_set(tmp_path, monkeypatch):
    destination = tmp_path / "plans"
    write = plan_files.write_bytes_atomic

    def publish_second_writer_first(path, value):
        monkeypatch.setattr(plan_files, "write_bytes_atomic", write)
        write_ego_plans(destination, [])  # the other writer publishes between our check and rename
        return write(path, value)

    monkeypatch.setattr(plan_files, "write_bytes_atomic", publish_second_writer_first)
    with pytest.raises(FileExistsError):
        write_ego_plans(destination, [_batch("scene@1")])

    assert read_ego_plans(destination) == []
    assert [path.name for path in tmp_path.iterdir()] == ["plans"]


SPEC = {
    "factory": "e2e_devkit.drivers.constant_velocity:constant_velocity_driver",
    "kwargs": {"num_poses": 4},
}


def scene_moving(scene_id, velocity, step_ns=100_000_000):
    return T4Scene(
        SceneMetadata(scene_id),
        np.arange(3, dtype=np.int64) * step_ns,
        1,
        ego=EgoSequence.from_planar(
            poses=np.zeros((3, 3)), velocities=np.tile(np.asarray(velocity, float), (3, 1))
        ),
    )


def test_every_scene_gets_its_own_straight_line_plan_in_order():
    driver = factory(SPEC, device="cpu")
    scenes = [
        scene_moving("a", (10.0, 0.0)),
        scene_moving("b", (3.0, 4.0)),
        scene_moving("c", (0, 0)),
    ]
    plans = driver.drive_batch(scenes)
    assert [plan.timestamp_ns for plan in plans] == [100_000_000] * 3
    times = 0.1 * np.arange(1, 5)
    expected = [(10.0, 0.0), (3.0, 4.0), (0.0, 0.0)]
    for plan, (vx, vy) in zip(plans, expected, strict=True):
        assert plan.interval_ns == 100_000_000
        np.testing.assert_allclose(plan.poses[0, :, 0], vx * times, atol=1e-6)
        np.testing.assert_allclose(plan.poses[0, :, 1], vy * times, atol=1e-6)
        np.testing.assert_allclose(plan.poses[0, :, 2], 0.0)


def test_a_scene_without_the_ego_is_refused():
    bare = T4Scene(SceneMetadata("x"), np.arange(3, dtype=np.int64) * 100_000_000, 1)
    with pytest.raises(ValueError):
        factory(SPEC).drive(bare)


def test_the_plan_is_spaced_by_the_scenes_own_interval():
    (plan,) = factory(SPEC, device="cpu").drive_batch([scene_moving("a", (10.0, 0.0), 200_000_000)])
    assert plan.interval_ns == 200_000_000
    np.testing.assert_allclose(plan.poses[0, :, 0], 10.0 * 0.2 * np.arange(1, 5), atol=1e-6)
