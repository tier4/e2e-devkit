"""Executed recordings retain their cadence and become selectable continuous Scene ranges."""

import json
from concurrent.futures import Future
from contextlib import contextmanager
from types import SimpleNamespace

import numpy as np
import pytest
from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import EgoSequence

from e2e_devkit.cli import main, store_executed_scenes
from e2e_devkit.data.rosbag import execution
from e2e_devkit.data.t4.datalists import RangeDataList
from e2e_devkit.data.t4.references import RangeRef
from e2e_devkit.data.t4.source import SceneSource
from e2e_devkit.data.t4.writer import SceneDatasetWriter
from e2e_devkit.evaluation.recording import EvaluationRunReader


@pytest.mark.parametrize("mode", ["window", "range", "selection"])
def test_the_command_stores_full_and_truncated_runs_as_one_range_dataset(
    tmp_path, monkeypatch, mode
):
    recorded, output = tmp_path / "recorded", tmp_path / "output"
    step = 100_000_000
    rows = 7 if mode == "selection" else 6
    profile = {"mode": "range" if mode == "selection" else mode, "grid": {"interval_ns": step}}
    writer = SceneDatasetWriter(recorded, profile=profile)
    for name in ("short", "full"):
        writer.write(
            T4Scene(
                SceneMetadata(name),
                np.arange(rows) * step,
                2,
                ego=EgoSequence(poses_3d=np.tile(np.eye(4), (rows, 1, 1))),
            )
        )
    writer.finish()
    if mode == "selection":
        recorded = RangeDataList(
            recorded / "index.json", [RangeRef("short", 1, 6), RangeRef("full", 1, 6)]
        ).write(tmp_path / "selection.json")
    manifest = tmp_path / "runs.json"
    manifest.write_text(
        json.dumps({name: {"bag": name, "clock_offset_ns": 0} for name in ("full", "short")})
    )
    observed = []

    def convert(scene, bag, **options):
        observed.append((scene.scene_metadata.scene_id, len(scene.timestamps_ns)))
        count = 4 if scene.scene_metadata.scene_id == "short" else 6
        return scene.slice_time(0, count), {"rows": count}

    @contextmanager
    def local_pool(workers, initializer, initargs):
        initializer(*initargs)

        def submit(function, *args):
            future = Future()
            try:
                future.set_result(function(*args))
            except BaseException as error:
                future.set_exception(error)
            return future

        try:
            yield SimpleNamespace(submit=submit)
        finally:
            store_executed_scenes._WORKER[0].close()
            store_executed_scenes._WORKER = None

    monkeypatch.setattr(execution, "executed_run", convert)
    monkeypatch.setattr(store_executed_scenes, "process_pool", local_pool)
    assert (
        main(
            [
                "store-executed-scenes",
                "--recorded",
                str(recorded),
                "--runs",
                str(manifest),
                "--output-dir",
                str(output),
                "--workers",
                "2",
            ]
        )
        == 0
    )
    assert observed == [("full", 6), ("short", 6)]
    assert json.loads((output / "metadata.json").read_text())["profile"] == {
        "mode": "range",
        "grid": {"interval_ns": step},
    }
    selection = RangeDataList(
        output / "index.json", [RangeRef("full", 0, 6), RangeRef("short", 0, 4)]
    )
    with SceneSource(selection) as source:
        assert [len(source.get_scene(i).timestamps_ns) for i in range(len(source))] == [6, 4]

    full, short = EvaluationRunReader(output / "evaluation/run.json")
    for case, name, count in ((full, "full", 6), (short, "short", 4)):
        assert not case.errors
        assert case.case_id == case.reference_scene.scene_metadata.scene_id == name
        assert case.executed_scene.scene_metadata.scene_id == name
        assert len(case.reference_scene.timestamps_ns) == 6
        assert len(case.executed_scene.timestamps_ns) == count
        assert case.reference_scene.timestamps_ns[0] == (step if mode == "selection" else 0)
        assert case.simulation_context is None
    assert not list((output / "evaluation").rglob("*.pb"))
