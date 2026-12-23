"""Required byte-valid T4 → scene → trajectory → scoring contract, without the corpus."""

import numpy as np
import pytest

from e2e_devkit.data.t4.source import SceneSource
from e2e_devkit.evaluation.evaluators.trajectory.error import compute_open_loop_metrics
from tests.fixtures.datalist import identified
from tests.fixtures.plans import ego_plan, plan_of, recorded_future
from tests.fixtures.scene import make_scene


@pytest.mark.parametrize("access", ["recording", "datalist"])
def test_fixture_recording_is_read_planned_and_scored(tmp_path, access):
    recording = make_scene(tmp_path)
    relative = recording.relative_to(tmp_path).as_posix()
    data_list = identified(tmp_path, [(relative, 5)])
    if access == "datalist":
        data_list = data_list.write(tmp_path / "fixture.datalist.json")
    with SceneSource(data_list, history=3, future=8, verify_scenes=False) as source:
        assert len(source) > 0
        scene = source.get_scene(0, fields={"ego"})
    scene.validate()
    plan = ego_plan(plan_of(recorded_future(scene, 8, 0.1, current_ego_local=True)), scene)
    perfect = compute_open_loop_metrics(plan, scene)
    assert perfect.ade_m == pytest.approx(0, abs=1e-6)
    assert perfect.fde_m == pytest.approx(0, abs=1e-6)
    shifted = np.asarray(plan.poses[0]).copy()
    shifted[:, 1] += 3
    wrong = compute_open_loop_metrics(ego_plan(plan_of(shifted), scene), scene)
    assert wrong.ade_m == pytest.approx(3, abs=1e-6)
    assert wrong.miss_rate == 1
