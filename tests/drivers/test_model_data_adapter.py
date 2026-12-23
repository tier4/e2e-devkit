"""Exercise the public interface with incompatible model-owned dictionaries."""

import numpy as np
import pytest
from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import TurnIndicator
from t4scene.requirements import SceneRequirements

from e2e_devkit.data.window_id import plan_key
from e2e_devkit.drivers.contract import PlannerDataAdapter
from tests.fixtures.plans import anchored, ego_plan, plan_of


class ImageAdapter(PlannerDataAdapter):
    @property
    def requirements(self):
        return SceneRequirements()

    def _build_input(self, scene):
        return {"image": scene.scene_metadata.scene_id, "key": plan_key(scene)}

    def collate_inputs(self, inputs):
        return {
            "images": [item["image"] for item in inputs],
            "keys": [item["key"] for item in inputs],
        }

    def convert_output(self, model_output, batch):
        assert len(model_output) == len(batch["images"])
        return [
            anchored(plan_of(poses), key[1])
            for poses, key in zip(model_output, batch["keys"], strict=True)
        ]


class GraphAdapter(PlannerDataAdapter):
    @property
    def requirements(self):
        return SceneRequirements()

    def _build_input(self, scene):
        return {"graph": {"nodes": scene.scene_metadata.scene_id}, "key": plan_key(scene)}

    def collate_inputs(self, inputs):
        return {
            "graphs": tuple(item["graph"] for item in inputs),
            "keys": [item["key"] for item in inputs],
        }

    def convert_output(self, model_output, batch):
        assert len(model_output["paths"]) == len(batch["graphs"])
        return [
            anchored(plan_of(poses), key[1])
            for poses, key in zip(model_output["paths"], batch["keys"], strict=True)
        ]


def test_model_owned_batches_preserve_order_and_duplicates():
    scenes = [T4Scene(SceneMetadata(str(i)), np.array([0]), 0) for i in range(2)]
    scenes.append(scenes[0])
    keys = [(scene.scene_metadata.scene_id, 0) for scene in scenes]
    assert ImageAdapter().build_input_batch(scenes) == {
        "images": [scene.scene_metadata.scene_id for scene in scenes],
        "keys": keys,
    }
    assert GraphAdapter().build_input_batch(scenes) == {
        "graphs": tuple({"nodes": scene.scene_metadata.scene_id} for scene in scenes),
        "keys": keys,
    }


def test_explicit_preparation_matches_convenience_path():
    adapter = GraphAdapter()
    scenes = [T4Scene(SceneMetadata(str(i)), np.array([0]), 0) for i in range(2)]
    prepared = [adapter.build_input(scene) for scene in scenes]
    assert adapter.collate_inputs(prepared) == adapter.build_input_batch(scenes)


def test_abstract_and_empty_inputs():
    with pytest.raises(TypeError):
        PlannerDataAdapter()
    with pytest.raises(ValueError, match="empty"):
        ImageAdapter().build_input_batch([])


def test_model_owned_outputs_convert_through_the_same_interface():
    plans = np.zeros((2, 3, 3), dtype=np.float32)
    plans[1, :, 0] = 1
    for adapter, raw in ((ImageAdapter(), plans), (GraphAdapter(), {"paths": plans})):
        batch = adapter.build_input_batch(
            [T4Scene(SceneMetadata(str(i)), np.array([0]), 0) for i in range(2)]
        )
        output = adapter.convert_output(raw, batch)
        assert len(output) == 2
        np.testing.assert_array_equal(output[1].poses[0][:, 0], 1)
        assert [p.timestamp_ns for p in output] == [0, 0]


def test_output_conversion_is_required():
    class InputOnlyAdapter(PlannerDataAdapter):
        requirements = ImageAdapter.requirements
        _build_input = ImageAdapter._build_input
        collate_inputs = ImageAdapter.collate_inputs

    with pytest.raises(TypeError, match="convert_output"):
        InputOnlyAdapter()


def test_requirements_must_be_declared():
    class Undeclared(PlannerDataAdapter):
        _build_input = ImageAdapter._build_input
        collate_inputs = ImageAdapter.collate_inputs
        convert_output = ImageAdapter.convert_output

    with pytest.raises(TypeError, match="requirements"):
        Undeclared()


def test_planner_composes_prepared_and_scene_paths():
    from e2e_devkit.drivers.contract import ModelDriver
    from e2e_devkit.drivers.contract import Planner as BasePlanner

    class Planner(BasePlanner):
        def plan_batch(self, batch):
            return np.zeros((len(batch["images"]), 3, 3), np.float32)

    planner = ModelDriver(Planner(), ImageAdapter())
    from t4scene import SceneMetadata, T4Scene

    scenes = [T4Scene(SceneMetadata("sample"), np.array([0]), 0) for _ in range(2)]
    assert len(planner.predict_batch(planner.adapter.build_input_batch(scenes))) == 2
    assert len(planner.drive_batch(scenes)) == 2
    assert planner.drive(scenes[0]).planning.poses.shape == (1, 3, 3)
    with pytest.raises(TypeError):
        BasePlanner()


def test_planner_preserves_selected_plan_and_turn_decision():
    from e2e_devkit.drivers.contract import ModelDriver
    from e2e_devkit.drivers.contract import Planner as BasePlanner

    trajectory = plan_of(np.zeros((2, 3)))
    outputs = [
        ego_plan(trajectory, turn_indicator=TurnIndicator.LEFT),
        ego_plan(trajectory),
    ]

    class OutputAdapter(ImageAdapter):
        def convert_output(self, model_output, batch):
            return model_output

    class Planner(BasePlanner):
        def plan_batch(self, batch):
            return [outputs[index] for index in batch["images"]]

    planner = ModelDriver(Planner(), OutputAdapter())
    actual = planner.predict_batch({"images": [1, 0, 1]})
    assert [item is outputs[index] for item, index in zip(actual, [1, 0, 1], strict=True)] == [
        True
    ] * 3
    assert planner.predict_batch({"images": [0]})[0].turn_indicator is TurnIndicator.LEFT
    assert planner.predict_batch({"images": [1]})[0].turn_indicator is None


def test_absent_indicator_is_distinct_from_disabled():
    trajectory = plan_of(np.zeros((2, 3)))
    absent = ego_plan(trajectory)
    disabled = ego_plan(trajectory, turn_indicator=TurnIndicator.DISABLED)
    assert absent.turn_indicator is None
    assert disabled.turn_indicator is TurnIndicator.DISABLED
