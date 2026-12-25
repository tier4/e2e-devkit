"""The shared CLI keeps original case evidence across unequal rank layouts, and recording ownership stays disjoint with interleaved Source indices."""

import json
from collections import Counter
from dataclasses import replace

import numpy as np
import pytest
import yaml
from t4scene import SceneMetadata

from e2e_devkit.cli import main
from e2e_devkit.drivers.contract import ModelDriver
from e2e_devkit.evaluation.open_loop.pipeline import _shard
from e2e_devkit.evaluation.open_loop.policy import CaseOptions
from e2e_devkit.evaluation.open_loop.results import case_records
from e2e_devkit.evaluation.runner import EvaluationRunner
from tests.fixtures.planners import Model, SensorAdapter, Source


class RankSource(Source):
    def __len__(self):
        return 7

    def sample_metadata(self, index):
        recording = "a" if index < 4 else "b" if index < 6 else "c"
        return SceneMetadata(
            f"case-{index}", recording, tags=("cohort:all", f"recording:{recording}")
        )

    def get_scene(self, index, *, fields):
        if index == 1:
            raise OSError("recorded source failure")
        scene = super().get_scene(index, fields=fields)
        return replace(
            scene, timestamps_ns=scene.timestamps_ns + (10 + index - self.history) * 100_000_000
        )


class RankAdapter(SensorAdapter):
    def _build_input(self, scene):
        if scene.scene_metadata.scene_id == "case-4":
            raise ValueError("recorded preparation failure")
        return super()._build_input(scene)


def build_driver(*, sensor, history, device):
    return ModelDriver(Model(), RankAdapter(sensor, history))


def build_policy():
    def select(sample):
        names = ("error", "missing_future") if sample.scene_id == "case-6" else ("error",)
        return CaseOptions(evaluators=names)

    return select


def run_cli(path, *arguments):
    assert main(["evaluate-scene-open-loop", str(path), *arguments]) == 0


def recorded_job(output, times=(0,), driver="Driver"):
    """A job that scores and records one generated Scene per time."""
    from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig

    module = "tests.fixtures.open_loop"
    return SceneOpenLoopConfig(
        source={"factory": f"{module}:Source", "kwargs": {"times": list(times)}},
        driver={"factory": f"{module}:{driver}"},
        evaluators={"error": {"type": "prediction_error", "horizon_s": 4.0}},
        recording="portable",
        output=str(output),
        visualize="none",
        device="cpu",
    )


def test_a_recording_is_kept_and_an_empty_one_does_not_block_the_next_run(tmp_path):
    from e2e_devkit.evaluation.open_loop import job

    with pytest.raises(AttributeError, match="Missing"):
        job.run(recorded_job(tmp_path, driver="Missing"))
    # The failed run recorded nothing. This one stops at its second case.
    with pytest.raises(ValueError, match="duplicate case"):
        job.run(recorded_job(tmp_path, times=(0, 0)))
    recorded = sorted(tmp_path.glob("rank-0/recording/cases/0/*"))
    assert recorded
    with pytest.raises(FileExistsError, match="contains a recording. Choose a fresh"):
        job.run(recorded_job(tmp_path))
    assert sorted(tmp_path.glob("rank-0/recording/cases/0/*")) == recorded


def test_recorded_rank_cannot_be_replaced_by_a_new_report(tmp_path):
    """A new job cannot leave an earlier run's predictions beside its own report."""
    from e2e_devkit.evaluation.open_loop import job

    config = recorded_job(tmp_path)
    job.run(config)
    job.merge(config)
    rank = tmp_path / "rank-0"
    original = (tmp_path / "report.json").read_bytes()
    for mode, rank_id, size in (("none", 0, 1), ("none", 1, 2), ("portable", 1, 2)):
        with pytest.raises(FileExistsError, match="recording"):
            job.run(replace(config, recording=mode, rank=rank_id, world_size=size))
    with pytest.raises(ValueError):
        job.merge(replace(config, recording="none"))
    assert (tmp_path / "report.json").read_bytes() == original
    assert (rank / "recording/run.json").is_file()
    assert json.loads((rank / "config.json").read_text())["recording"] == "portable"


@pytest.mark.parametrize("sensor,history", [("cameras", 3), ("lidar", 7)])
def test_inference_reload_unequal_merge_and_reports_keep_case_evidence(tmp_path, sensor, history):
    module = "tests.evaluation.open_loop.test_rank_lifecycle"
    output = tmp_path / "run"
    config = {
        "source": {"factory": f"{module}:RankSource", "kwargs": {"history": history, "future": 1}},
        "driver": {
            "factory": f"{module}:build_driver",
            "kwargs": {"sensor": sensor, "history": history},
        },
        "case_policy": {"factory": f"{module}:build_policy"},
        "tag_groups": ["cohort", "recording"],
        "batch_size": 1,
        "visualize": "none",
        "evaluators": {
            "error": {"type": "prediction_error", "horizon_s": 0.1},
            "missing_future": {"type": "prediction_error", "horizon_s": 2.0},
        },
    }
    path = tmp_path / "evaluation.yaml"
    path.write_text(yaml.safe_dump(config))
    run_cli(path, "--output-dir", str(output))
    run_cli(path, "--output-dir", str(output), "--action", "merge")
    baseline = json.loads((output / "report.json").read_text())
    assert baseline["expected"] == baseline["completed"] == 7
    assert baseline["errors"] == 3
    assert baseline["group_counts"]["cohort:all"] == baseline["group_counts"]["all"]
    stats = baseline["groups"]["all"]["error"]["ade_m"]
    assert stats["count"] == 5
    assert stats["mean"] == pytest.approx(13.2 * np.sqrt(2))
    for workers, expected_counts in ((2, [3, 4]), (4, [0, 1, 2, 4])):
        run_cli(path, "--output-dir", str(output), "--launch-ranks", str(workers))
        assert json.loads((output / "report.json").read_text()) == baseline
        ranks = [
            json.loads((output / f"rank-{rank}/summary.json").read_text())
            for rank in range(workers)
        ]
        assert sorted(rank["completed"] for rank in ranks) == expected_counts
        records = {}
        for rank, summary in enumerate(ranks):
            saved = case_records(output / f"rank-{rank}")
            assert set(saved) == set(summary["case_ids"])
            assert not saved.keys() & records.keys()
            records.update(saved)
        assert set(records) == {f"case-{index}" for index in range(7)}
        assert "source" in records["case-1"]["errors"]
        assert "runtime.prediction" in records["case-4"]["errors"]
        assert "evaluator.missing_future" in records["case-6"]["errors"]
        assert "error" in records["case-6"]["evaluators"]
        report = json.loads((output / "report.json").read_text())
        assert report["groups"]["all"]["error"]["ade_m"]["mean"] == pytest.approx(stats["mean"])
        details = [
            json.loads(row)
            for row in (output / "details/error/details.jsonl").read_text().splitlines()
        ]
        assert [row["case_id"] for row in details] == [f"case-{i}" for i in (0, 2, 3, 5, 6)]
        assert all("h5_path" not in row for row in details)


def _all(source, world_size):
    return [_shard(source, rank, world_size) for rank in range(world_size)]


class MetadataSource:
    def __init__(self, recordings):
        self.recordings = recordings

    def __len__(self):
        return len(self.recordings)

    def sample_recording_id(self, index):
        return self.recordings[index]

    def sample_metadata(self, index):
        pytest.fail("rank assignment must not materialize the anchor metadata")

    def get_scene(self, *args, **kwargs):
        pytest.fail("partitioning must not load a Scene")


def test_recording_ownership_coverage_order_and_balance():
    source = MetadataSource(["a", "b", "a", "c", "b", "a", "d", "e", "a", "b"])
    shards = _all(source, 3)
    assert shards == _all(source, 3)
    assert Counter(i for shard in shards for i in shard) == Counter(range(len(source)))
    owners = {}
    for rank, shard in enumerate(shards):
        for index in shard:
            identity = source.recordings[index]
            assert owners.setdefault(identity, rank) == rank
        for identity in set(source.recordings):
            selected = [i for i in shard if source.recordings[i] == identity]
            assert selected == sorted(selected)
        # Once a recording finishes, it is never revisited on this worker.
        runs = [source.recordings[i] for i in shard]
        collapsed = [v for i, v in enumerate(runs) if i == 0 or runs[i - 1] != v]
        assert len(collapsed) == len(set(collapsed))
    assert sorted(map(len, shards)) == [3, 3, 4]


def test_more_workers_than_recordings_and_empty_source():
    # One recording is one group; it goes whole to the rank of its midpoint item.
    assert _all(MetadataSource(["bag"] * 4), 3) == [[], [0, 1, 2, 3], []]
    assert _all(MetadataSource([]), 3) == [[], [], []]


def test_single_worker_supports_source_without_metadata():
    assert _all([object(), object()], 1) == [[0, 1]]


@pytest.mark.parametrize("source", [[object()], MetadataSource([None]), MetadataSource([""])])
def test_parallel_source_requires_recording_metadata(source):
    with pytest.raises(ValueError, match="recording_id"):
        _all(source, 2)


def test_empty_rank_does_not_initialize_model(tmp_path, monkeypatch):
    from e2e_devkit.evaluation.open_loop import job
    from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig

    source = MetadataSource(["one-bag"] * 3)
    closed = []
    source.close = lambda: closed.append(True)

    def factory(spec, **kwargs):
        assert "device" not in kwargs, "empty worker must not load a model"
        return source

    monkeypatch.setattr("e2e_devkit.evaluation.runtime.construction.factory", factory)
    config = SceneOpenLoopConfig(
        source={},
        driver={},
        evaluators={"departure": {"type": "departure"}},
        output=str(tmp_path),
        rank=1,
        world_size=2,
    )
    result = job.run(config)
    assert result["expected"] == result["completed"] == 0
    assert result["case_ids"] == []
    assert closed == [True]


def test_an_empty_rank_builds_its_runner_with_a_cuda_scorer():
    """A rank with no Scenes has no driver; a CUDA proposal scorer, which decides whether
    scoring overlaps the driver, must not need one."""
    from e2e_devkit.evaluation.open_loop.runner import SceneBatchOpenLoopRunner

    evaluation = EvaluationRunner({"pdms": {"type": "proposal_score", "device": "cpu"}})
    scorer = evaluation.evaluators["pdms"]
    object.__setattr__(scorer.config, "device", "cuda:0")  # no CUDA needed to build the runner
    runner = SceneBatchOpenLoopRunner(driver=None, evaluation=evaluation)
    assert runner.gpu_scoring and runner.scoring_card is None
