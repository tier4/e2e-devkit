"""Stored plans are scored by the one open-loop job: a directory of PlanningOutputs files is a Driver; prediction fixtures build only the selected windows."""

import json
from dataclasses import replace

import numpy as np
import pytest
from t4scene import PlanningOutputMetadata, PlanningOutputs

from e2e_devkit.data.t4.plan_files import read_ego_plans, write_ego_plans
from e2e_devkit.data.t4.stored import StoredScene
from e2e_devkit.evaluation.open_loop import job
from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig
from e2e_devkit.evaluation.open_loop.results import case_records
from tests.fixtures.datalist import identified
from tests.fixtures.open_loop import Driver, Source, write_predictions
from tests.fixtures.scene import make_scene, window_manifest

EVALUATORS = {
    "pdms": {
        "type": "proposal_score",
        "version": "v2",
        "observation_interval_s": 0.1,
        "human_penalty_filter": False,
    },
    "displacement": {"type": "prediction_error", "horizon_s": 4.0},
}


def _config(tmp_path, name, driver, **settings):
    return SceneOpenLoopConfig(
        source={"factory": f"{__name__}:Source"},
        driver=driver,
        evaluators=EVALUATORS,
        output=str(tmp_path / name),
        visualize="none",
        **settings,
    )


def _plans():
    """The plans the recorded-reference Driver makes for the Source's Scenes, keyed by Scene."""
    scenes = Source().scenes
    plans = [d.planning for d in Driver(device="cpu").drive_batch(scenes)]
    return [
        PlanningOutputs(PlanningOutputMetadata(scene.scene_metadata.scene_id), [plan])
        for plan, scene in zip(plans, scenes, strict=True)
    ]


def _records(directory):
    return {case_id: record["evaluators"] for case_id, record in case_records(directory).items()}


def test_a_stored_plan_directory_scores_like_the_model_that_made_it(tmp_path):
    plans = _plans()
    path = write_ego_plans(tmp_path / "plans", plans)
    live = _config(tmp_path, "live", {"factory": f"{__name__}:Driver"})
    stored = _config(
        tmp_path,
        "stored",
        {
            "factory": "e2e_devkit.drivers.stored_plans:EgoPlansDriver.from_directory",
            "kwargs": {"path": str(path)},
        },
    )
    expected, report = job.run(live), job.run(stored)
    assert report["errors"] == 0 and report["completed"] == len(plans)
    assert report["groups"] == expected["groups"]
    assert _records(tmp_path / "stored" / "rank-0") == _records(tmp_path / "live" / "rank-0")
    # The anchors at 0 and 0.4 s have no predecessor 0.1 s earlier; the report says how many were paired.
    assert report["proposal_context"]["all"]["pdms"]["paired"] == 4


def test_the_merged_report_carries_what_the_run_scored(tmp_path):
    plans = _plans()
    path = write_ego_plans(tmp_path / "plans", plans)
    stored = _config(
        tmp_path,
        "stored",
        {
            "factory": "e2e_devkit.drivers.stored_plans:EgoPlansDriver.from_directory",
            "kwargs": {"path": str(path)},
        },
    )
    job.run(stored)
    report = job.merge(stored)
    on_disk = json.loads((tmp_path / "stored" / "report.json").read_text())
    assert on_disk["groups"] == report["groups"]
    group = report["groups"]["all"]
    # Full metric names, from the evaluators that own them.
    assert {"score", "no_at_fault_collisions", "ego_progress"} <= group["pdms"].keys()
    assert {"ade_m", "fde_m", "fde_2s_m", "fde_4s_m"} <= group["displacement"].keys()
    assert group["displacement"]["ade_m"]["mean"] == pytest.approx(0.0, abs=1e-6)


def test_a_scene_without_a_stored_plan_is_an_error_not_a_default(tmp_path):
    plans = _plans()[:-1]
    path = write_ego_plans(tmp_path / "plans", plans)
    config = _config(
        tmp_path,
        "stored",
        {
            "factory": "e2e_devkit.drivers.stored_plans:EgoPlansDriver.from_directory",
            "kwargs": {"path": str(path)},
        },
        batch_size=1,
    )
    report = job.run(replace(config))
    assert report["errors"] == 1 and report["completed"] == len(plans) + 1
    assert np.isfinite(report["groups"]["all"]["pdms"]["score"])


def test_prediction_writer_reads_only_selected_rows(tmp_path, monkeypatch):
    root = tmp_path / "root"
    scene = make_scene(root)
    relative = scene.relative_to(root).as_posix()
    listing = identified(
        root=root,
        rows=[(relative, 30), (relative, 35)],
        manifest=window_manifest(3, 40, center_stride=5),
    )
    built = []
    original = StoredScene.row

    def observe(self, frame):
        built.append(frame)
        return original(self, frame)

    monkeypatch.setattr(StoredScene, "row", observe)
    _, predictions = write_predictions(tmp_path, listing)

    batches = read_ego_plans(predictions)
    plans = [plan for batch in batches for plan in batch.outputs]
    assert sorted(set(built)) == [30, 35]
    assert {batch.meta.scene_id for batch in batches} == {
        f"{scene}@{center}@{listing.manifest['scene_identity'][scene][:12]}"
        for scene, center in listing
    }
    for plan in plans:
        np.testing.assert_allclose(plan.poses[0, :, 0], np.arange(1, 41) * 0.5)
        np.testing.assert_array_equal(plan.poses[0, :, 1:], 0)
