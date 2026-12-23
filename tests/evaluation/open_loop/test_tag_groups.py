"""A Scene open-loop report gives each metric per Scene tag value."""

import textwrap

import pytest
from t4scene import SceneMetadata

from e2e_devkit.evaluation.evaluators.aggregation import tag_groups
from e2e_devkit.evaluation.open_loop import job
from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig
from e2e_devkit.evaluation.recording import EvaluationRunReader
from e2e_devkit.evaluation.runner import EvaluationRunner

TOY = """
import numpy as np
from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import EgoSequence
from t4scene import PlanningOutput
from t4scene.requirements import SceneRequirements

TAGS = [("lateral:turn_left", "event:turning_start"), ("lateral:turn_left",),
        ("lateral:follow_lane", "lateral:turn_right"), ()]

class Source:
    def __len__(self): return 4
    def sample_metadata(self, index):
        return SceneMetadata(f"scene-{index}", "bag", tags=TAGS[index])
    def get_scene(self, index, *, fields):
        x = (np.arange(111) - 30) * 0.2
        return T4Scene(self.sample_metadata(index), np.arange(111, dtype=np.int64) * 100000000,
            30, ego=EgoSequence.from_planar(poses=np.column_stack((x, np.zeros((111, 2))))))
    def close(self): pass

from e2e_devkit.drivers.contract import SessionDriver
class Planner(SessionDriver):
    requirements = SceneRequirements(fields=frozenset({"ego"}), history_frames=30)
    \"\"\"Scene i plans i metres to the left of the recording.\"\"\"
    def __init__(self, *, device): super().__init__()
    def plan_batch(self, scenes, sessions, *, model_batch=None):
        out = []
        for scene in scenes:
            offset = float(scene.scene_metadata.scene_id.split("-")[1])
            poses = np.column_stack((np.arange(1, 81) * 0.2, np.full(80, offset), np.zeros(80)))
            anchor = int(scene.timestamps_ns[scene.current_index])
            out.append(PlanningOutput(anchor, 100_000_000, poses[None]))
        return out
"""


def test_tag_groups_list_each_prefix_or_its_absence():
    scene = SceneMetadata(
        "s",
        tags=("event:stopped", "lateral:turn_left", "lateral:follow_lane", "vehicle:tag"),
        vehicle_id="car",
    )
    assert tag_groups(scene, ("lateral", "longitudinal", "vehicle", "lateral")) == [
        "lateral:turn_left",
        "lateral:follow_lane",
        "longitudinal:none",
        "vehicle:car",
    ]
    assert tag_groups(scene, ()) == []
    unknown = SceneMetadata("s", tags=("vehicle:tag", "event_type:stopped"))
    assert tag_groups(unknown, ("vehicle", "event")) == ["vehicle:none", "event:none"]


def test_the_report_has_one_group_per_tag_value(tmp_path, monkeypatch):
    (tmp_path / "toy_tags.py").write_text(textwrap.dedent(TOY))
    monkeypatch.syspath_prepend(str(tmp_path))
    settings = {
        "source": {"factory": "toy_tags:Source"},
        "driver": {"factory": "toy_tags:Planner"},
        "evaluators": {"error": {"type": "prediction_error"}},
        "visualize": "none",
    }
    plain = SceneOpenLoopConfig(output=str(tmp_path / "plain"), **settings)
    grouped = SceneOpenLoopConfig(
        output=str(tmp_path / "grouped"), tag_groups=("lateral",), recording="portable", **settings
    )
    # Tag groups only add report groups: the configuration check still matches older ranks.
    assert job.config_fingerprint(plain) == job.config_fingerprint(
        SceneOpenLoopConfig(output=str(tmp_path / "plain"), tag_groups=(), **settings)
    )
    job.run(grouped)
    report = job.merge(grouped)
    replay = EvaluationRunReader(tmp_path / "grouped/rank-0/recording/run.json")
    rescored = EvaluationRunner(grouped.evaluators).evaluate(replay, tag_groups=grouped.tag_groups)
    assert rescored["groups"] == report["groups"]
    assert rescored["balanced"] == report["balanced"]
    counts = {group: value["completed"] for group, value in report["group_counts"].items()}
    assert counts == {
        "all": 4,
        "lateral:turn_left": 2,
        "lateral:follow_lane": 1,
        "lateral:turn_right": 1,
        "lateral:none": 1,
    }
    fde = {group: metrics["error"]["fde_m"]["mean"] for group, metrics in report["groups"].items()}
    assert fde["lateral:turn_left"] == pytest.approx(0.5)  # scenes 0 and 1
    assert fde["lateral:turn_right"] == pytest.approx(2.0)
    assert fde["lateral:none"] == pytest.approx(3.0)
    assert fde["all"] == pytest.approx(1.5)
    # Class-balanced: every lateral tag counts once, whatever its case count; none is left out.
    balanced = report["balanced"]["lateral"]["error"]["fde_m"]
    expected = (
        fde["lateral:turn_left"] + fde["lateral:follow_lane"] + fde["lateral:turn_right"]
    ) / 3
    assert balanced == {"mean": pytest.approx(expected), "groups": 3}

    with pytest.raises(ValueError, match="without ':'"):
        SceneOpenLoopConfig(output=str(tmp_path / "x"), tag_groups=("lateral:",), **settings)
