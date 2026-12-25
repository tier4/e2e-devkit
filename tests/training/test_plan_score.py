"""The plan score callback merges the ranks' validation plans into one plan directory."""

import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
from t4scene import OutputProducer

from e2e_devkit.data.t4 import plan_files
from e2e_devkit.data.t4.plan_files import batch_plans, read_ego_plans
from e2e_devkit.evaluation.open_loop import job
from e2e_devkit.training.plan_score import PlanScoreCallback, group_metrics, publish_score_report
from tests.fixtures.datalist import identified
from tests.fixtures.scene import make_scene, window_manifest


def _plans(count, *, rank, interval=0.1, producer=None):
    cos_sin = np.zeros((count, 4, 4), dtype=np.float32)
    cos_sin[..., 0] = rank
    cos_sin[..., 2] = 1.0  # heading 0
    anchors = [(f"scene@{rank}{index}", 1_000 * (rank * count + index)) for index in range(count)]
    return batch_plans(anchors, cos_sin, interval_s=interval, producer=producer)


def _callback(tmp_path):
    callback = PlanScoreCallback(tmp_path / "list.json", tmp_path / "out")
    callback._active = True
    return callback


def _write_rank(callback, directory, rank, plans):
    callback._plans, callback._error = plans, None
    directory.mkdir(parents=True, exist_ok=True)
    callback._write_rank_plans(directory, rank)


def test_rank_plans_merge_into_one_directory(tmp_path):
    callback = _callback(tmp_path)
    directory = tmp_path / "validation"
    producer = OutputProducer("model", "r7")
    _write_rank(callback, directory, 0, _plans(2, rank=0, producer=producer))
    _write_rank(callback, directory, 1, _plans(1, rank=1, producer=producer))
    _write_rank(callback, directory, 2, [])  # a rank with no batches

    assert callback._merge_plans(directory, 3, directory / "plans") == {
        "count": 3,
        "interval_ns": 100_000_000,
        "steps": 4,
    }

    batches = {batch.meta.scene_id: batch for batch in read_ego_plans(directory / "plans")}
    assert set(batches) == {"scene@00", "scene@01", "scene@10"}
    assert all(batch.meta.producer == producer for batch in batches.values())
    (plan,) = batches["scene@10"].outputs
    plans = {"scene@10": plan}
    assert plans["scene@10"].timestamp_ns == 1_000
    assert plans["scene@10"].interval_ns == 100_000_000
    np.testing.assert_array_equal(plans["scene@10"].poses[0, :, 0], 1.0)
    np.testing.assert_array_equal(plans["scene@10"].poses[0, :, 2], 0.0)  # heading from (cos, sin)


def test_ranks_must_share_one_producer(tmp_path):
    callback = _callback(tmp_path)
    directory = tmp_path / "validation"
    _write_rank(callback, directory, 0, _plans(1, rank=0, producer=OutputProducer("model", "r7")))
    _write_rank(callback, directory, 1, _plans(1, rank=1, producer=OutputProducer("model", "r8")))
    with pytest.raises(RuntimeError, match="disagree on the plan producer"):
        callback._merge_plans(directory, 2, directory / "plans")
    assert not (directory / "plans").exists()


def test_validation_step_outputs_are_collected_and_a_missing_contract_fails_the_epoch(tmp_path):
    callback = _callback(tmp_path)
    plans = _plans(2, rank=0)
    callback.on_validation_batch_end(None, None, {"loss": 1.0, "ego_plans": plans}, None, 0)
    callback.on_validation_batch_end(None, None, None, None, 1)  # an empty rank's placeholder
    assert callback._plans == plans and callback._error is None

    callback.on_validation_batch_end(None, None, {"loss": 1.0}, None, 2)
    directory = tmp_path / "validation"
    directory.mkdir()
    callback._write_rank_plans(directory, 0)
    with pytest.raises(RuntimeError, match="rank 0: .*'ego_plans'"):
        callback._merge_plans(directory, 1, directory / "plans")


def test_one_bad_rank_fails_the_merge_naming_it(tmp_path):
    callback = _callback(tmp_path)
    directory = tmp_path / "validation"
    _write_rank(callback, directory, 0, _plans(1, rank=0))
    bad = _plans(1, rank=1)
    bad[0].outputs[0].poses[0, 0, 0] = np.nan
    _write_rank(callback, directory, 1, bad)

    with pytest.raises(RuntimeError, match="rank 1: .*finite"):
        callback._merge_plans(directory, 2, directory / "plans")


def test_ranks_must_share_one_grid_and_one_anchor_each(tmp_path):
    callback = _callback(tmp_path)
    directory = tmp_path / "validation"
    _write_rank(callback, directory, 0, _plans(1, rank=0))
    _write_rank(callback, directory, 1, _plans(1, rank=1, interval=0.2))
    with pytest.raises(RuntimeError, match="interval and length"):
        callback._merge_plans(directory, 2, directory / "plans")

    shutil.rmtree(callback._rank_path(directory, 1))
    _write_rank(callback, directory, 1, _plans(1, rank=0))
    with pytest.raises(ValueError, match="two plan batches for Scene 'scene@00'"):
        callback._merge_plans(directory, 2, directory / "plans")


def test_validation_scores_and_logs_without_reloading_plans_for_configuration(
    tmp_path, monkeypatch
):
    """Score displacement over the model's full five-second horizon."""
    root = tmp_path / "root"
    scene = make_scene(root).relative_to(root).as_posix()
    listing = identified(root, [(scene, i) for i in (30, 31, 32)], manifest=window_manifest(31, 80))
    poses = np.zeros((len(listing), 50, 3))
    poses[..., 0] = np.arange(1, 51) * 0.5  # The recorded ego travels at 5 m/s.
    plans = plan_files.row_plans(listing, listing, poses, interval_s=0.1)
    callback = PlanScoreCallback(
        listing.write(tmp_path / "windows.json"),
        tmp_path / "out",
        batch_size=2,
        metric_names=("ego_progress",),
        tag_groups=("vehicle",),
    )
    logged = []
    sink = SimpleNamespace(log_metrics=lambda metrics, step: logged.append((metrics, step)))
    trainer = SimpleNamespace(current_epoch=1, global_step=8, loggers=[sink])
    read = plan_files.decode_plan_file
    decoded = []
    monkeypatch.setattr(
        plan_files, "decode_plan_file", lambda file: decoded.append(file) or read(file)
    )

    callback.on_validation_epoch_start(trainer, None)
    callback.on_validation_batch_end(trainer, None, {"ego_plans": plans}, None, 0)
    callback.on_validation_epoch_end(trainer, None)

    report = json.loads(callback.last_report_path.read_text())
    assert report["groups"]["vehicle:vehicle-a"]["displacement"]["ade_m"]["mean"] == pytest.approx(
        0, abs=1e-6
    )
    ((metrics, step),) = logged
    assert step == 8 and metrics["devkit/ade_m"] == pytest.approx(0, abs=1e-6)
    assert metrics["devkit/num_poses"] == 50 and metrics["devkit/horizon_s"] == 5
    assert len(decoded) == 2 * len(plans)  # Once for merge validation and once for scoring.


@pytest.mark.parametrize("groups", [{}, {"all": {"pdms": {"num_scenes": 0, "comfort": None}}}])
def test_no_scores_fail_the_epoch_and_point_to_the_report(tmp_path, monkeypatch, groups):
    """An empty aggregate must not replace the last scored report."""
    callback = _callback(tmp_path)
    previous = callback.report_path(0, 4)
    callback.last_report_path = previous
    trainer = SimpleNamespace(current_epoch=1, global_step=8)
    monkeypatch.setattr(job, "run", lambda config: None)
    monkeypatch.setattr(job, "merge", lambda config: {"groups": groups})
    callback.on_validation_batch_end(trainer, None, {"ego_plans": _plans(1, rank=0)}, None, 0)
    callback.on_validation_epoch_end(trainer, None)

    failure = (callback.validation_dir(1, 8) / "score-failed").read_text()
    assert "no validation metrics" in failure and str(callback.report_path(1, 8)) in failure
    assert callback.last_report_path == previous


def test_group_metrics_are_keyed_by_metric_name():
    group = {
        "pdms": {"num_scenes": 3.0, "score": 0.5, "comfort": None},
        "displacement": {"ade_m": {"mean": 0.4, "sum": 1.2, "count": 3}},
    }
    assert group_metrics(group) == {"score": 0.5, "ade_m": 0.4}


def test_group_metrics_refuse_one_name_from_two_evaluators():
    group = {"near": {"ade_m": {"mean": 0.4}}, "far": {"ade_m": {"mean": 1.9}}}
    with pytest.raises(ValueError, match="evaluators 'near' and 'far' both report 'ade_m'"):
        group_metrics(group)


@pytest.mark.parametrize("value", [float("nan"), {"mean": float("inf")}])
def test_group_metrics_refuse_a_nonfinite_value(value):
    with pytest.raises(ValueError, match="evaluator 'near' reports a nonfinite 'ade_m'"):
        group_metrics({"near": {"ade_m": value}})


def test_a_failing_logger_does_not_fail_the_scored_epoch(caplog):
    """Telemetry is best effort: a logger that raises is logged and skipped, and the
    loggers after it still get the report."""

    class Broken:
        def log_metrics(self, metrics, step):
            raise OSError("disk full")

    class Kept:
        logged = None

        def log_metrics(self, metrics, step):
            self.logged = metrics

    kept = Kept()
    trainer = type("Trainer", (), {"loggers": [Broken(), kept], "global_step": 3})()
    publish_score_report(trainer, 1, {"score": 0.5})
    assert kept.logged == {"devkit/score": 0.5, "epoch": 1}
    assert "official devkit report logger failed" in caplog.text
