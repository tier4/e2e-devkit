"""Independent tools: public evidence, durable predictions, failures and aggregation."""

import json
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
import torch
from shapely.geometry import LineString, Point
from t4scene import SceneMetadata
from t4scene.data.ego import planar_pose_3d
from t4scene.data.route import RouteSequence

from e2e_devkit.cli import main
from e2e_devkit.common.launch import RankInfo, write_rank_record
from e2e_devkit.drivers.contract import StatelessDriver
from e2e_devkit.evaluation.base.evaluator import EvaluatorInput, EvaluatorResult
from e2e_devkit.evaluation.base.result import EvaluationResult
from e2e_devkit.evaluation.evaluators.behavior.arrival import ArrivalEvaluator
from e2e_devkit.evaluation.evaluators.behavior.departure import DepartureEvaluator
from e2e_devkit.evaluation.evaluators.behavior.metrics import (
    evaluate_arrival,
    evaluate_departure,
    evaluate_object_avoidance,
)
from e2e_devkit.evaluation.evaluators.trajectory.prediction_error import PredictionErrorEvaluator
from e2e_devkit.evaluation.open_loop.results import (
    ResultWriter,
    case_records,
    stored_results,
    summarize,
)
from e2e_devkit.evaluation.open_loop.runner import (
    OpenLoopCase,
    SceneBatchOpenLoopRunner,
)
from e2e_devkit.evaluation.runner import EvaluationRunner
from e2e_devkit.geometry.angles import xy_yaw_to_xy_cos_sin
from e2e_devkit.geometry.arrays import float64
from tests.fixtures.open_loop import EGO_HISTORY, prediction, scene
from tests.fixtures.plans import ego_plan, plan_of


def draw_in_a_thread(monkeypatch, draw):
    """Make the job draw with `draw` (in place of `draw_case`) on one thread of this process instead
    of in drawing processes, which could not build the test's in-memory Source.
    """
    from e2e_devkit.evaluation.open_loop import visualization

    monkeypatch.setattr(visualization, "drawing_processes", lambda source: ThreadPoolExecutor(1))
    monkeypatch.setattr(visualization, "draw_case", draw)


class Planner(StatelessDriver):
    def __init__(self):
        self.calls = []

    requirements = EGO_HISTORY

    def drive_batch(self, scenes):
        self.calls.append(scenes)
        return [prediction(scene=scene) for scene in scenes]


def test_ml_scores_the_driver_output(tmp_path):
    model = Planner()
    item = scene()
    item.model_data = {"opaque_future": np.ones(8)}
    case = OpenLoopCase(case_id="case", scene=item, evaluators=("error",))
    runner = SceneBatchOpenLoopRunner(
        driver=model,
        evaluation=EvaluationRunner({"error": {"type": "prediction_error"}}),
    )
    (result,) = runner.run_batch([case])
    assert not result.errors
    assert result.evaluators["error"].metrics["ade_m"] == pytest.approx(0)
    assert len(model.calls) == 1
    assert model.calls[0][0] is item
    assert len(item.timestamps_ns) == 111
    assert item.model_data is not None


def test_evaluator_failure_preserves_successful_sibling(tmp_path):
    evaluators = {
        "arrival": {"type": "arrival"},
        "too_long": {"type": "prediction_error", "horizon_s": 9},
    }
    (result,) = SceneBatchOpenLoopRunner(
        driver=Planner(), evaluation=EvaluationRunner(evaluators)
    ).run_batch([OpenLoopCase(case_id="x", scene=scene(), evaluators=tuple(evaluators))])
    assert result.evaluators["arrival"].passed is True
    assert "evaluator.too_long" in result.errors
    assert result.passed is None


def test_a_case_span_judges_the_behavior_evaluators_over_it(tmp_path):
    """A case's `span_s` (from the case policy) reaches every behavior evaluator: a plan moving 1
    m/s departs within the 5 s horizon but not within a 0.5 s span; without a span the details
    report the 5 s horizon.
    """
    inputs = EvaluatorInput(planning_scene=scene(), planner_output=prediction())
    plain = DepartureEvaluator().evaluate(inputs)
    spanned = DepartureEvaluator().evaluate(replace(inputs, span_s=0.5))
    assert plain.passed is True and spanned.passed is False
    details = [r.diagnostics["departure"]["details"]["departure"] for r in (plain, spanned)]
    assert [d["horizon_s"] for d in details] == pytest.approx([5.0, 0.5])
    case = OpenLoopCase(case_id="x", scene=scene(), evaluators=("departure",), span_s=0.5)
    (result,) = SceneBatchOpenLoopRunner(
        driver=Planner(),
        evaluation=EvaluationRunner({"departure": {"type": "departure"}}),
    ).run_batch([case])
    assert result.evaluators["departure"].passed is False


def still_then_moving(seconds=8.0, still_s=5.0, moved_m=2.0):
    """A plan of `seconds` that stands for `still_s` and then moves `moved_m` along +x."""
    count = round(seconds / 0.1)
    times = np.arange(1, count + 1) * 0.1
    x = np.where(times <= still_s, 0.0, (times - still_s) / (seconds - still_s) * moved_m)
    return ego_plan(plan_of(np.column_stack((x, np.zeros((count, 2))))))


def test_a_case_span_replaces_the_horizon_before_the_prediction_is_cut():
    """A span longer than the configured horizon is judged whole, and a prediction that covers the
    span but not the horizon is judged, with the verdict the tensor metric gives the same plan
    and span.
    """
    plan = still_then_moving()
    inputs = EvaluatorInput(planning_scene=scene(), planner_output=plan, span_s=8.0)
    longer = DepartureEvaluator().evaluate(inputs)
    assert longer.passed is True
    assert longer.diagnostics["departure"]["details"]["departure"]["horizon_s"] == 8.0
    direct = evaluate_departure(
        xy_yaw_to_xy_cos_sin(float64(plan.poses[0]))[None],
        {
            "ego_current_state": torch.zeros(1, 4, dtype=torch.float64),
            "step_s": torch.tensor([0.1], dtype=torch.float64),
        },
        DepartureEvaluator.defaults,
        spans=torch.tensor([8.0]),
    )
    assert direct.scores["success_rate_percent"].item() == 100.0
    assert DepartureEvaluator().evaluate(replace(inputs, span_s=None)).passed is False
    short = replace(inputs, planner_output=prediction_of(3.0), span_s=3.0)
    assert DepartureEvaluator().evaluate(short).passed is True
    with pytest.raises(ValueError, match="span"):
        DepartureEvaluator().evaluate(replace(short, span_s=4.0))


def prediction_of(seconds, speed=1.0):
    """A plan of `seconds` at `speed` along +x."""
    count = round(seconds / 0.1)
    return ego_plan(
        plan_of(np.column_stack((np.arange(1, count + 1) * 0.1 * speed, np.zeros((count, 2)))))
    )


def test_a_case_span_cuts_the_recorded_future_as_the_tensor_metric_does():
    """Arrival over a 3 s span looks at the recorded pose at 3 s, as the tensor metric does over the
    whole recorded future, so a plan that matches it for 3 s and then drifts passes on both.
    """
    poses = prediction().poses[0].copy()
    poses[30:, 1] = 5.0
    drifting = ego_plan(plan_of(poses))
    inputs = EvaluatorInput(planning_scene=scene(), planner_output=drifting, span_s=3.0)
    assert ArrivalEvaluator().evaluate(inputs).passed is True
    assert ArrivalEvaluator().evaluate(replace(inputs, span_s=None)).passed is False
    recorded = xy_yaw_to_xy_cos_sin(float64(prediction().poses[0]))[None]
    direct = evaluate_arrival(
        xy_yaw_to_xy_cos_sin(float64(poses))[None],
        {"ego_agent_future": recorded, "step_s": torch.tensor([0.1], dtype=torch.float64)},
        ArrivalEvaluator.defaults,
        spans=torch.tensor([3.0]),
    )
    assert direct.scores["success_rate_percent"].item() == 100.0


def test_behavior_formulas_use_scene_not_model_data():
    recorded = scene()
    recorded.model_data = {"ego_agent_future": np.full((80, 4), 999.0)}
    inputs = EvaluatorInput(planning_scene=recorded, planner_output=prediction())
    result = ArrivalEvaluator().evaluate(inputs)
    assert result.passed is True
    assert result.diagnostics["arrival"]["details"]["arrival"]["final_displacement_error_m"] == 0
    assert DepartureEvaluator().evaluate(inputs).passed is True
    short = ego_plan(plan_of(np.zeros((2, 3))))
    with pytest.raises(ValueError, match="horizon"):
        DepartureEvaluator().evaluate(replace(inputs, planner_output=short))


def test_ml_job_loads_once_and_counts_missing_source(tmp_path, monkeypatch):
    from e2e_devkit.evaluation.open_loop import job
    from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig

    class Source:
        calls = []
        closed = False

        def __len__(self):
            return 3

        def get_scene(self, index, *, fields):
            self.calls.append(index)
            if index == 1:
                raise FileNotFoundError("missing bag")
            return scene(str(index))

        def close(self):
            self.closed = True

    source = Source()
    monkeypatch.setattr(
        "e2e_devkit.evaluation.runtime.construction.factory",
        lambda spec, **kw: Planner() if "device" in kw else source,
    )
    written = []
    original_write = ResultWriter.write_result

    def write_once(writer, result, metadata):
        written.append(result.case_id)
        return original_write(writer, result, metadata)

    monkeypatch.setattr(ResultWriter, "write_result", write_once)
    config = SceneOpenLoopConfig(
        source={},
        driver={},
        evaluators={"arrival": {"type": "arrival"}},
        output=str(tmp_path),
        batch_size=2,
    )
    report = job.run(config)
    assert source.calls == [0, 1, 2]
    assert sorted(written) == ["0", "1", "2"]
    assert source.closed
    assert report["expected"] == report["completed"] == 3
    assert report["errors"] == 1
    assert report["group_counts"]["all"]["completed"] == 3
    assert report["group_counts"]["all"]["errors"] == 1
    assert report["groups"]["all"]["arrival"]["success_rate_percent"]["count"] == 2


def test_external_driver_gets_the_manual_rank_and_optional_osm_loader(monkeypatch):
    from types import SimpleNamespace

    from e2e_devkit.evaluation.runtime import construction

    class ExportDriver(Planner):
        def bind_rank(self, rank):
            self.rank = rank

        def bind_map_resources(self, loader):
            self.loader = loader

    driver = ExportDriver()
    monkeypatch.setattr(construction, "factory", lambda *args, **kwargs: driver)
    source = SimpleNamespace(source=SimpleNamespace(osm_resource=lambda scene_id: scene_id))
    config = SimpleNamespace(driver={}, source={}, device="cpu", rank=3)
    bound, _ = construction.build_scene_driver(config, source)
    assert bound.rank == 3
    assert bound.loader("test") == "test"
    assert source.driver_fields == driver.requirements.requested_fields


@pytest.mark.parametrize(
    ("source_limit", "driver_limit", "first_maps"),
    [(None, None, ["a", "b", "c"]), (1, 3, ["a"]), (3, 2, ["a", "b"])],
)
def test_preparing_native_maps_preserves_cases_and_uses_the_ordered_reader(
    tmp_path, monkeypatch, caplog, source_limit, driver_limit, first_maps
):
    from threading import get_ident
    from types import SimpleNamespace

    from t4scene.requirements import SceneRequirements

    from e2e_devkit.evaluation.open_loop import job
    from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig

    keys = ("a", "b", "a", "c", "c", None)
    prepared, readers, key_reads = set(), set(), []

    map_reads = []
    first_window_reads = []

    class Source:
        map_prefetch_limit = source_limit

        def __len__(self):
            return len(keys)

        def sample_metadata(self, index):
            return SceneMetadata(str(index))

        def sample_map_key(self, index):
            key_reads.append(index)
            return keys[index]

        def get_scene(self, index, *, fields):
            readers.add(get_ident())
            if fields == {"map"}:
                map_reads.append(keys[index])
                return SimpleNamespace(map=keys[index])
            if index == 0:
                first_window_reads.append(map_reads.copy())
            return replace(scene(), scene_metadata=self.sample_metadata(index))

        def close(self):
            readers.add(get_ident())

    class MapPlanner(Planner):
        map_prefetch_limit = driver_limit
        requirements = SceneRequirements(fields=EGO_HISTORY.fields | {"map"})

        def prepare_map(self, window):
            if window.map == "c":
                raise OSError("synthetic warmup failure")
            prepared.add((window.map, get_ident()))

    monkeypatch.setattr(
        "e2e_devkit.evaluation.runtime.construction.factory",
        lambda _, **kwargs: MapPlanner() if kwargs else Source(),
    )
    settings = SceneOpenLoopConfig(
        source={},
        driver={},
        evaluators={"departure": {"type": "departure"}},
        output=str(tmp_path),
        visualize="none",
        batch_size=2,
    )
    ordinary = job.run(settings)
    assert key_reads == []
    readers.clear()
    warm = job.run(replace(settings, map_workers=2))
    assert first_window_reads == [[], first_maps]
    assert ordinary == warm
    assert warm["case_ids"] == [str(i) for i in range(len(keys))]
    assert warm["errors"] == 0
    assert caplog.text.count("Could not prewarm map c") == 1
    assert {key for key, _ in prepared} == {"a", "b"}
    assert len(readers) == 1 and readers.isdisjoint({thread for _, thread in prepared})

    def broken_key(self, index):
        raise OSError("map header unavailable")

    with monkeypatch.context() as patch:
        patch.setattr(Source, "sample_map_key", broken_key)
        with pytest.raises(OSError, match="map header unavailable"):
            job.run(replace(settings, map_workers=2))

    class PlainPlanner(Planner):  # a driver that does not prepare maps: no warming
        requirements = MapPlanner.requirements

    monkeypatch.setattr(
        "e2e_devkit.evaluation.runtime.construction.factory",
        lambda _, **kwargs: PlainPlanner() if kwargs else Source(),
    )
    key_reads.clear()
    assert job.run(replace(settings, map_workers=2)) == ordinary
    assert key_reads == []


def test_aggregation_rejects_duplicates_and_uses_evaluator_policy():
    evaluation = EvaluationRunner({"error": {"type": "prediction_error"}})
    score = EvaluatorResult(metrics={"ade_m": 2.0})
    row = EvaluationResult(case_id="x", evaluators={"error": score}), {}
    assert summarize([row], evaluation)["groups"]["all"]["error"]["ade_m"]["mean"] == 2
    with pytest.raises(ValueError, match="duplicate"):
        summarize([row, row], evaluation)


@pytest.mark.parametrize("visualize", ["none", "all", "failures"])
def test_ml_job_requests_render_fields_from_source(tmp_path, monkeypatch, visualize):
    from e2e_devkit.evaluation.open_loop import job, visualization
    from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig

    item = scene()
    requested = []
    rendered = []

    class Source:
        def __len__(self):
            return 1

        def sample_metadata(self, index):
            return item.scene_metadata

        def get_scene(self, index, *, fields):
            requested.append(fields)
            return item

        def close(self):
            pass

    monkeypatch.setattr(
        "e2e_devkit.evaluation.runtime.construction.factory",
        lambda spec, **kw: Planner() if "device" in kw else Source(),
    )
    draw_in_a_thread(monkeypatch, lambda *args: rendered.append(args))
    config = SceneOpenLoopConfig(
        source={},
        driver={},
        evaluators={"departure": {"type": "departure"}},
        output=str(tmp_path),
        visualize=visualize,
    )
    report = job.run(config)
    rendered_fields = {"ego", "map", "annotations"}
    expected = {"ego"} if visualize == "none" else rendered_fields
    assert requested == [frozenset(expected)]
    assert len(rendered) == (1 if visualize == "all" else 0)
    if rendered:
        # The drawing reads the case again at its Source index, with the fields its Scene holds.
        assert rendered[0][:2] == (0, visualization.drawn_fields(item))
    assert report["errors"] == 0
    assert DepartureEvaluator().requirements.planning_scene.fields == frozenset({"ego"})


def test_the_run_stops_when_its_drawing_processes_cannot_open_the_source(tmp_path, monkeypatch):
    from e2e_devkit.evaluation.open_loop import job
    from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig

    class Source:
        def __len__(self):
            return 2

        def sample_metadata(self, index):
            return SceneMetadata(str(index), "recording")

        def get_scene(self, index, *, fields):
            return replace(scene(str(index)), scene_metadata=self.sample_metadata(index))

        def close(self):
            pass

    # Only this process builds the in-memory Source; a drawing process cannot.
    monkeypatch.setattr(
        "e2e_devkit.evaluation.runtime.construction.factory",
        lambda spec, **kw: Planner() if kw else Source(),
    )
    config = SceneOpenLoopConfig(
        source={},
        driver={},
        output=str(tmp_path),
        evaluators={"departure": {"type": "departure"}},
        batch_size=1,
        scoring_batch_size=1,
        visualize="all",
    )
    with pytest.raises(RuntimeError, match="drawing processes stopped") as stopped:
        job.run(config)
    assert type(stopped.value.__cause__).__name__ == "BrokenProcessPool"
    assert not (tmp_path / "rank-0" / "summary.json").exists()


def test_stop_line_public_map_matches_devkit_formula(monkeypatch):
    from lanelet2.core import Lanelet, LaneletMap, LineString3d, Point3d
    from t4scene.data.map import MapData
    from t4scene.data.route import RouteData, RouteSegment

    from e2e_devkit.evaluation.evaluators.behavior.evidence import (
        evidence,
        evidence_bases,
        shared_map_evidence,
    )
    from e2e_devkit.evaluation.evaluators.behavior.stop_line import StopLineEvaluator
    from e2e_devkit.evaluation.evaluators.behavior.stop_line_rules import evaluate_stop_line

    ids = iter(range(1, 100))

    def line(xy):
        return LineString3d(
            next(ids), [Point3d(next(ids), x, y, 0) for x, y in xy], {"type": "line_thin"}
        )

    lane = Lanelet(
        next(ids), line([(-20, 2), (30, 2)]), line([(-20, -2), (30, -2)]), {"subtype": "road"}
    )
    stop = line([(10, -2), (10, 2)])
    stop.attributes["type"] = "stop_line"
    native = LaneletMap()
    native.add(lane)
    native.add(stop)
    recorded = scene()
    recorded.map = MapData(
        lanelet_map=native, global_origin_3d=np.eye(4), scope="full", has_elevation=False
    )
    recorded.routes = RouteSequence(
        rows=[RouteData([RouteSegment([lane.id], preferred_lane_id=lane.id)], timestamp_ns=0)],
        indices=np.zeros(111, dtype=np.int64),
    )
    evaluator = StopLineEvaluator()
    _, anchors = evidence_bases([recorded])
    (map_data,) = shared_map_evidence(recorded, anchors[0], anchors)
    for speed, passed in [(0.0, True), (2.0, False)]:
        output = prediction(speed)
        result = evaluator.evaluate(EvaluatorInput(planning_scene=recorded, planner_output=output))
        assert result.passed is passed

        data = evidence(
            recorded,
            evaluator.case_steps(None, 100_000_000),
            map_data=map_data,
            shape=True,
        )
        legacy = evaluate_stop_line(
            xy_yaw_to_xy_cos_sin(float64(output.poses[0]))[None], data, evaluator.parameters
        )
        assert (
            result.metrics["success_rate_percent"]
            == legacy.scores["success_rate_percent"][0].item()
        )
        diagnostic = result.diagnostics["stop_line"]
        assert diagnostic["details"]["stop_line"]["stop_line_found"] == 1
        assert diagnostic["details"]["stop_line"]["stop_line_distance_m"] == pytest.approx(10)

    # Unused full-map evidence must not inflate durable per-case records.
    from e2e_devkit.evaluation.evaluators.behavior import base
    from e2e_devkit.evaluation.runtime.artifacts import encode

    small = json.dumps(encode(result))
    data["lanes"] = data["lanes"][:, :, :1].expand(1, 128, 512, 8)
    monkeypatch.setattr(base, "evidence", lambda *args, **kwargs: data)
    expanded = evaluator.evaluate(EvaluatorInput(planning_scene=recorded, planner_output=output))
    assert json.dumps(encode(expanded)) == small
    assert len(small.encode()) < 4096


def test_object_observation_clock_is_not_silently_retimed(monkeypatch):
    from t4scene.data.objects import BoxObjects, Objects, ObjectSequence

    from e2e_devkit.evaluation.evaluators.behavior.object_avoidance import (
        ObjectAvoidanceEvaluator,
    )

    recorded = scene()
    recorded.annotations = ObjectSequence.from_frames(
        [
            Objects(
                boxes=BoxObjects(
                    positions=np.array([[20.0, 0.0, 0.0]]),
                    headings=np.array([0.0]),
                    dimensions=np.array([[2.0, 4.0, 2.0]]),
                ),
                timestamp_ns=int(t) - 50_000_000,
            )
            for t in recorded.timestamps_ns
        ]
    )
    inputs = EvaluatorInput(planning_scene=recorded, planner_output=prediction())
    evaluator = ObjectAvoidanceEvaluator()
    score = evaluator.function
    observed = {}

    def capture(poses, data, parameters):
        observed["time"] = data["object_times_s"][0, 0].item()
        observed["position"] = poses[0, 0, 0].item()
        return score(poses, data, parameters)

    monkeypatch.setattr(evaluator, "function", capture)
    evaluator.evaluate(inputs)
    assert observed["time"] == pytest.approx(0.05)
    assert observed["position"] == pytest.approx(0.05)
    with pytest.raises(ValueError, match="alignment tolerance"):
        ObjectAvoidanceEvaluator(timestamp_tolerance_s=0).evaluate(inputs)


def test_object_avoidance_reads_future_public_boxes():
    from t4scene.data.objects import BoxObjects, Objects, ObjectSequence

    from e2e_devkit.evaluation.evaluators.behavior.object_avoidance import (
        ObjectAvoidanceEvaluator,
    )

    recorded = scene()
    for x, passed in [(20.0, True), (5.0, False)]:
        frames = [
            Objects(
                boxes=BoxObjects(
                    positions=np.array([[x, 0.0, 0.0]]),
                    headings=np.array([0.0]),
                    dimensions=np.array([[2.0, 4.0, 2.0]]),
                ),
                timestamp_ns=int(t),
            )
            for t in recorded.timestamps_ns
        ]
        recorded.annotations = ObjectSequence.from_frames(frames)
        result = ObjectAvoidanceEvaluator().evaluate(
            EvaluatorInput(planning_scene=recorded, planner_output=prediction())
        )
        assert result.passed is passed


def test_the_runner_checks_a_case_s_recorded_future_over_its_span(tmp_path):
    """The runner asks a Scene for the recorded future over the case's span, not the configured
    horizon: a Scene with 3 s of recorded future is scored over a 3 s span and refused without
    one.
    """
    short = scene(future=30)
    runner = EvaluationRunner({"arrival": {"type": "arrival"}})
    inputs = EvaluatorInput(
        planning_scene=short,
        planner_output=replace(prediction(), timestamp_ns=int(short.current_frame.timestamp_ns)),
    )
    result, plain = runner.score_batch(
        [
            ("spanned", ["arrival"], replace(inputs, span_s=3.0)),
            ("plain", ["arrival"], inputs),
        ]
    )
    assert not result.errors
    assert result.evaluators["arrival"].passed is True
    assert "future 30/80" in plain.errors["evaluator.arrival"]


def test_a_neighbour_seen_only_after_the_span_leaves_it_unmeasured_on_both_paths():
    """With every annotation frame valid but empty until a neighbour appears after 3 s, a 2 s span
    has nothing to hit: the Scene evaluator passes with `status_code` 2 and an unmeasured
    clearance, as the tensor metric `evaluate_object_avoidance` does; over the whole 8 s the
    neighbour is hit.
    """
    from t4scene.data.objects import BoxObjects, Objects, ObjectSequence

    from e2e_devkit.evaluation.evaluators.behavior.object_avoidance import (
        ObjectAvoidanceEvaluator,
    )

    recorded = scene()
    appears = 30 + 30  # the current row plus 3 s
    box = BoxObjects(
        positions=np.array([[5.0, 0.0, 0.0]]),
        headings=np.array([0.0]),
        dimensions=np.array([[2.0, 4.0, 2.0]]),
    )
    recorded.annotations = ObjectSequence.from_frames(
        [
            Objects(boxes=box if row > appears else None, timestamp_ns=int(t))
            for row, t in enumerate(recorded.timestamps_ns)
        ]
    )
    inputs = EvaluatorInput(planning_scene=recorded, planner_output=prediction(), span_s=2.0)
    spanned = ObjectAvoidanceEvaluator().evaluate(inputs)
    details = spanned.diagnostics["object_avoidance"]["details"]["object_avoidance"]
    assert spanned.passed is True
    assert details["status_code"] == 2
    assert np.isnan(details["min_clearance_m"])
    assert ObjectAvoidanceEvaluator().evaluate(replace(inputs, span_s=None)).passed is False
    future = torch.zeros(1, 1, 80, 4, dtype=torch.float64)
    future[0, 0, appears - 30 :] = torch.tensor([5.0, 0.0, 1.0, 0.0])
    direct = evaluate_object_avoidance(
        xy_yaw_to_xy_cos_sin(float64(prediction().poses[0]))[None],
        {
            "ego_shape": torch.tensor([[3.0, 4.0, 2.0]], dtype=torch.float64),
            "neighbor_agents_future": future,
            "agent_shape": torch.tensor([[[2.0, 4.0]]], dtype=torch.float64),
            "step_s": torch.tensor([0.1], dtype=torch.float64),
        },
        {},
        spans=torch.tensor([2.0]),
    )
    assert direct.details["object_avoidance"]["status_code"].item() == 2


def annotated(recorded, frames):
    """`recorded` with one annotation frame per row:

    `frames(row, t_ns)` gives (boxes, cylinders, observation time).
    """
    from t4scene.data.objects import Objects, ObjectSequence

    rows = []
    for row, t in enumerate(recorded.timestamps_ns):
        boxes, cylinders, observed = frames(row, int(t))
        rows.append(Objects(boxes=boxes, cylinders=cylinders, timestamp_ns=observed))
    recorded.annotations = ObjectSequence.from_frames(rows)
    return recorded


def box_at(x, width=2.0, length=4.0):
    from t4scene.data.objects import BoxObjects

    return BoxObjects(
        positions=np.array([[x, 0.0, 0.0]]),
        headings=np.array([0.0]),
        dimensions=np.array([[width, length, 2.0]]),
    )


def test_a_span_takes_the_neighbours_observed_within_it_by_their_own_clocks():
    """The only neighbour is on the row of 2.1 s but was observed at 1.9 s (the stream lags 0.2 s
    from there, within the tolerance), where a 1 m/s ego overlaps it: a 2 s span judges it by its
    observation time and finds the collision, as the whole 8 s does.
    """
    from e2e_devkit.evaluation.evaluators.behavior.object_avoidance import (
        ObjectAvoidanceEvaluator,
    )

    row = 30 + 21  # the current row plus 2.1 s

    def frames(r, t):
        lag = 0 if r < row - 1 else 100_000_000 if r == row - 1 else 200_000_000
        return (box_at(3.0) if r == row else None, None, t - lag)

    inputs = EvaluatorInput(
        planning_scene=annotated(scene(), frames), planner_output=prediction(), span_s=2.0
    )
    spanned = ObjectAvoidanceEvaluator().evaluate(inputs)
    details = spanned.diagnostics["object_avoidance"]["details"]["object_avoidance"]
    assert spanned.passed is False
    assert details["status_code"] == 1 and details["min_clearance_m"] <= 0.0
    assert ObjectAvoidanceEvaluator().evaluate(replace(inputs, span_s=None)).passed is False
    # observed after the span (2.15 s), it is left out of it
    late = annotated(
        scene(), lambda r, t: (box_at(3.0), None, t + 50_000_000) if r == row else (None, None, t)
    )
    after = ObjectAvoidanceEvaluator().evaluate(replace(inputs, planning_scene=late))
    assert after.passed is True
    assert after.diagnostics["object_avoidance"]["details"]["object_avoidance"]["status_code"] == 2


def test_a_horizon_setting_does_not_change_whether_a_spanned_case_is_scored():
    """With a neighbour recorded only after 4 s, a 2 s span is judged as nothing measured whatever
    the horizon setting, on both paths: the recorded neighbour is looked for in the whole
    recorded future, not up to the horizon.
    """
    from e2e_devkit.evaluation.evaluators.behavior.object_avoidance import (
        ObjectAvoidanceEvaluator,
    )

    appears = 30 + 40
    recorded = annotated(scene(), lambda r, t: (box_at(5.0) if r > appears else None, None, t))
    inputs = EvaluatorInput(planning_scene=recorded, planner_output=prediction(), span_s=2.0)
    future = torch.zeros(1, 1, 80, 4, dtype=torch.float64)
    future[0, 0, appears - 30 :] = torch.tensor([5.0, 0.0, 1.0, 0.0])
    data = {
        "ego_shape": torch.tensor([[3.0, 4.0, 2.0]], dtype=torch.float64),
        "neighbor_agents_future": future,
        "agent_shape": torch.tensor([[[2.0, 4.0]]], dtype=torch.float64),
        "step_s": torch.tensor([0.1], dtype=torch.float64),
    }
    for parameters in ({}, {"horizon_s": 3.0}):
        result = ObjectAvoidanceEvaluator(**parameters).evaluate(inputs)
        details = result.diagnostics["object_avoidance"]["details"]["object_avoidance"]
        assert result.passed is True and details["status_code"] == 2
        direct = evaluate_object_avoidance(
            xy_yaw_to_xy_cos_sin(float64(prediction().poses[0]))[None],
            data,
            parameters,
            spans=torch.tensor([2.0]),
        )
        assert direct.details["object_avoidance"]["status_code"].item() == 2


def test_objects_after_the_span_are_not_projected_or_checked():
    """Boxes within a 2 s span are scored even when the Scene records cylinders (not supported by
    the box metric) only after 3 s; a cylinder within the span is still refused.
    """
    from t4scene.data.objects import CylinderObjects

    from e2e_devkit.evaluation.evaluators.behavior.object_avoidance import (
        ObjectAvoidanceEvaluator,
    )

    cylinder = CylinderObjects(
        positions=np.array([[30.0, 0.0, 0.0]]), dimensions=np.array([[1.0, 1.0, 1.0]])
    )

    def frames(after):
        return lambda r, t: (box_at(30.0), cylinder if r > 30 + after else None, t)

    inputs = EvaluatorInput(
        planning_scene=annotated(scene(), frames(30)), planner_output=prediction(), span_s=2.0
    )
    assert ObjectAvoidanceEvaluator().evaluate(inputs).passed is True
    # A cylinder is a footprint like a box: one on the ego's path inside the span is hit.
    within = replace(
        inputs, planning_scene=annotated(scene(), lambda r, t: (None, cylinder_at(1.0), t))
    )
    assert ObjectAvoidanceEvaluator().evaluate(within).passed is False


def cylinder_at(x):
    from t4scene.data.objects import CylinderObjects

    return CylinderObjects(
        positions=np.array([[x, 0.0, 0.0]]), dimensions=np.array([[2.0, 4.0, 2.0]])
    )


def test_polygons_are_no_road_users_to_avoid_and_are_left_out():
    """Real windows carry polygon annotations (e.g. hazard areas) beside the boxes: the polygon on
    the ego's path is not an obstacle and does not refuse the window, the box ahead is judged; a
    Scene with only polygons has no neighbour and is refused like one with none.
    """
    from t4scene.data.objects import Objects, ObjectSequence

    from e2e_devkit.evaluation.evaluators.behavior.object_avoidance import (
        ObjectAvoidanceEvaluator,
    )
    from tests.fixtures.objects import polygon

    def with_polygons(box):
        hazard = polygon()
        hazard.positions[:] = [[1.0, 0.0, 0.0]]
        hazard.vertices = np.array([[0.0, -1.0], [3.0, -1.0], [3.0, 1.0], [0.0, 1.0]])
        recorded = scene()
        recorded.annotations = ObjectSequence.from_frames(
            [
                Objects(boxes=box, polygons=hazard, timestamp_ns=int(t))
                for t in recorded.timestamps_ns
            ]
        )
        return recorded

    evaluator = ObjectAvoidanceEvaluator()
    assert evaluator.evaluate(
        EvaluatorInput(planning_scene=with_polygons(box_at(30.0)), planner_output=prediction())
    ).passed
    assert not evaluator.evaluate(
        EvaluatorInput(planning_scene=with_polygons(box_at(3.0)), planner_output=prediction())
    ).passed
    with pytest.raises(ValueError, match="no observed objects"):
        evaluator.evaluate(
            EvaluatorInput(planning_scene=with_polygons(None), planner_output=prediction())
        )


def test_a_first_observation_slightly_before_the_anchor_is_judged_not_refused():
    """Real perception clocks jitter around their rows: the first future row observed 15 ms before
    the anchor (115 ms before its row, within the 0.2 s tolerance) is scored with the plan held
    at its origin, not refused.
    """
    from e2e_devkit.evaluation.evaluators.behavior.object_avoidance import (
        ObjectAvoidanceEvaluator,
    )

    inputs = EvaluatorInput(
        planning_scene=annotated(
            scene(), lambda r, t: (box_at(30.0), None, t - 115_000_000 if r == 31 else t)
        ),
        planner_output=prediction(),
    )
    assert ObjectAvoidanceEvaluator().evaluate(inputs).passed is True


def avoidance_details(result):
    return result.diagnostics["object_avoidance"]["details"]["object_avoidance"]


def test_a_span_with_no_row_observed_within_it_is_unmeasured_through_the_runner(tmp_path):
    """Every object row is observed 0.05 s after its row (within the 0.2 s tolerance), so the first
    is at 0.15 s and a 0.1 s span keeps none: the runner scores it as nothing measured over 0.1
    s, not as an error.
    """

    ahead = annotated(scene(), lambda r, t: (box_at(30.0), None, t + 50_000_000))
    runner = EvaluationRunner({"object_avoidance": {"type": "object_avoidance"}})
    inputs = EvaluatorInput(
        planning_scene=ahead,
        planner_output=replace(prediction(), timestamp_ns=int(ahead.current_frame.timestamp_ns)),
        span_s=0.1,
    )
    (result,) = runner.score_batch([("x", ["object_avoidance"], inputs)])
    assert not result.errors
    details = avoidance_details(result.evaluators["object_avoidance"])
    assert result.evaluators["object_avoidance"].passed is True
    assert details["status_code"] == 2 and np.isnan(details["min_clearance_m"])
    assert details["horizon_s"] == pytest.approx(0.1)


def test_the_time_judged_is_the_span_not_the_number_of_rows_observed_within_it():
    """Rows observed 0.2 s after their rows leave 18 observations (0.3 s to 2.0 s) within a 2 s
    span: the case is judged, and reported, over 2 s.
    """
    from e2e_devkit.evaluation.evaluators.behavior.evidence import object_evidence
    from e2e_devkit.evaluation.evaluators.behavior.object_avoidance import (
        ObjectAvoidanceEvaluator,
    )

    ahead = annotated(scene(), lambda r, t: (box_at(30.0), None, t + 200_000_000))
    inputs = EvaluatorInput(planning_scene=ahead, planner_output=prediction(), span_s=2.0)
    result = ObjectAvoidanceEvaluator().evaluate(inputs)
    details = avoidance_details(result)
    assert result.passed is True and details["status_code"] == 0
    assert details["horizon_s"] == pytest.approx(2.0)
    data = object_evidence(ahead, 20, 0.2, 100_000_000)
    assert data["object_times_s"].shape[-1] == 18


def test_a_row_observed_after_the_span_does_not_have_its_clock_checked():
    """Aligned boxes through 2.1 s, then a row of 2.2 s observed at 2.5 s (0.3 s late, past the 0.2
    s tolerance): it is after a 2 s span, so the full Scene is judged as its 2 s slice is. The same
    lateness on a row within the span is still refused.
    """
    from e2e_devkit.evaluation.evaluators.behavior.object_avoidance import (
        ObjectAvoidanceEvaluator,
    )

    def late_at(row):
        return lambda r, t: (box_at(30.0), None, t + 300_000_000 if r == row else t)

    full = EvaluatorInput(
        planning_scene=annotated(scene(), late_at(30 + 22)),
        planner_output=prediction(),
        span_s=2.0,
    )
    cut = replace(full, planning_scene=annotated(scene(future=20), late_at(30 + 22)))
    judged, sliced = (
        ObjectAvoidanceEvaluator().evaluate(full),
        ObjectAvoidanceEvaluator().evaluate(cut),
    )
    assert judged.passed is True and sliced.passed is True
    assert avoidance_details(judged) == avoidance_details(sliced)
    within = replace(full, planning_scene=annotated(scene(), late_at(30 + 10)))
    with pytest.raises(ValueError, match="alignment tolerance"):
        ObjectAvoidanceEvaluator().evaluate(within)


@pytest.mark.parametrize("recording_count", [1, 2])
def test_spawned_workers_merge_complete_case_set(tmp_path, monkeypatch, recording_count):
    import os

    import yaml

    module = tmp_path / "toy_scene_integration.py"
    module.write_text("""
import numpy as np
from t4scene.data.ego import EgoSequence
from t4scene import PlanningOutput
from t4scene import SceneMetadata, T4Scene
from t4scene.requirements import SceneRequirements
from e2e_devkit.evaluation.open_loop.policy import CaseOptions
def build_case_policy():
    def policy(metadata):
        return CaseOptions(evaluators=("error",), output_name="sample_" + metadata.scene_id)
    return policy
class Source:
    def __len__(self): return 4
    def sample_recording_id(self, index): return "bag" + str(index // 2 % RECORDING_COUNT)
    def sample_metadata(self, index):
        bag = self.sample_recording_id(index)
        return SceneMetadata(str(index), bag, tags=("recording:" + bag,))
    def get_scene(self, index, *, fields):
        return T4Scene(self.sample_metadata(index), np.arange(111, dtype=np.int64)*100000000,
            30, ego=EgoSequence.from_planar(poses=np.zeros((111, 3))))
    def close(self): pass
from e2e_devkit.drivers.contract import StatelessDriver
class Planner(StatelessDriver):
    def __init__(self, *, device): self.device = device
    requirements = SceneRequirements(fields=frozenset({"ego"}), history_frames=30)

    def drive_batch(self, scenes):
        return [
            PlanningOutput(
                int(scene.timestamps_ns[scene.current_index]), 100_000_000, np.zeros((1, 80, 3))
            )
            for scene in scenes
        ]
""")
    module.write_text(module.read_text().replace("RECORDING_COUNT", str(recording_count)))
    output = tmp_path / "results"
    config = {
        "source": {"factory": "toy_scene_integration:Source"},
        "driver": {"factory": "toy_scene_integration:Planner"},
        "case_policy": {"factory": "toy_scene_integration:build_case_policy"},
        "tag_groups": ["recording"],
        "evaluators": {"error": {"type": "prediction_error"}},
        "batch_size": 2,
    }
    config_path = tmp_path / "config.yaml"
    config_path.write_text(yaml.safe_dump(config))
    # Only the launched ranks import the factories; they inherit the environment.
    monkeypatch.setenv("PYTHONPATH", str(tmp_path) + os.pathsep + os.environ.get("PYTHONPATH", ""))
    command = ["evaluate-scene-open-loop", str(config_path), "--output-dir", str(output)]
    assert main([*command, "--launch-ranks", "2"]) == 0
    report_path = output / "report.json"
    report = json.loads(report_path.read_text())
    assert report["expected"] == report["completed"] == 4
    assert report["errors"] == 0
    assert report["group_counts"]["recording:bag0"]["completed"] == (
        4 if recording_count == 1 else 2
    )
    # A recording goes whole to the rank of its midpoint case: one recording of 4 cases is
    # rank 1's, two of 2 cases are one each.
    first = "rank-1" if recording_count == 1 else "rank-0"
    assert "0" in case_records(output / first)
    assert report["groups"]["all"]["error"]["ade_m"]["mean"] == 0.0
    assert not (output / "summary.json").exists()
    ranks = [
        json.loads((output / f"rank-{rank}" / "summary.json").read_text()) for rank in range(2)
    ]
    assert ranks[0]["case_ids"] == ([] if recording_count == 1 else ["0", "1"])
    assert ranks[1]["case_ids"] == (["0", "1", "2", "3"] if recording_count == 1 else ["2", "3"])


def test_behavior_png_writes_the_stored_verdict_without_rerunning_evaluators(tmp_path):
    from PIL import Image

    from e2e_devkit.evaluation.open_loop.visualization import (
        case_text,
        render_case,
        result_notes,
    )
    from e2e_devkit.viz.render.canvas import SIZE

    stored = EvaluatorResult(metrics={"success_rate_percent": 12.5, "count": 3}, passed=False)
    result = EvaluationResult(
        case_id="plot", evaluators={"arrival": stored}, errors={"source": "late"}
    )
    path = tmp_path / "nested" / "behavior.png"
    render_case(scene(), prediction().poses[0], *case_text(result), path)
    assert Image.open(path).size == (SIZE, SIZE)
    assert result_notes(result) == (
        "arrival passed=False: success_rate_percent=12.5, count=3",
        "source error: late",
    )


def test_a_drawing_process_reads_the_case_again_and_writes_the_same_png(tmp_path):
    from e2e_devkit.evaluation.open_loop import visualization
    from tests.fixtures.open_loop import Source

    case = Source().scenes[0]
    poses = prediction(scene=case).poses[0]
    text = visualization.case_text(EvaluationResult(case_id="0"))
    source = {"factory": "tests.fixtures.open_loop:Source"}
    with visualization.drawing_processes(source) as drawers:
        drawers.submit(
            visualization.draw_case,
            0,
            visualization.drawn_fields(case),
            poses,
            *text,
            tmp_path / "process" / "case.png",
        ).result()
    visualization.render_case(case, poses, *text, tmp_path / "here.png")
    assert (tmp_path / "process" / "case.png").read_bytes() == (tmp_path / "here.png").read_bytes()


def test_native_route_keeps_origin_vertex_and_stop_line_endpoint():
    from e2e_devkit.evaluation.evaluators.behavior.stop_line_rules import stop_line_positions
    from e2e_devkit.evaluation.evaluators.behavior.stop_overshoot_rules import route_chain

    # Dropping (0, 0) would replace this corner by a diagonal shortcut.
    lanes = torch.tensor([[[[-1.0, 0.0], [0.0, 0.0], [0.0, 2.0]]]])
    chain = route_chain(lanes, zero_is_padding=False)
    assert chain.count.tolist() == [2]
    assert chain.ends[0, 0].tolist() == [0.0, 0.0]
    # A real stop-line endpoint at the origin is not tensor padding either.
    route = route_chain(torch.tensor([[[[-1.0, 0.0], [1.0, 0.0]]]]), zero_is_padding=False)
    stops = torch.tensor([[[[0.0, 0.0], [0.0, 1.0]]]])
    ego_s = torch.zeros(1, dtype=torch.float64)
    assert stop_line_positions(stops, route, ego_s, zero_is_padding=False).tolist() == [1.0]
    assert (
        stop_line_positions(stops, route, ego_s).isnan().all()
    )  # the default treats a zero point as padding


def test_a_stop_line_through_a_joint_of_the_route_is_found():
    """A stop line through the joint of two route lanes, which rounding has left 1e-12 m apart,
    between them: it crosses neither lane within its ends, and is found at the joint.
    """
    from e2e_devkit.evaluation.evaluators.behavior.stop_line_rules import stop_line_positions
    from e2e_devkit.evaluation.evaluators.behavior.stop_overshoot_rules import route_chain

    joint = 10.0
    lanes = torch.tensor(
        [[[[0.0, 0.0], [joint, 0.0]], [[joint + 1e-12, 0.0], [20.0, 0.0]]]], dtype=torch.float64
    )
    chain = route_chain(lanes, zero_is_padding=False)
    stops = torch.tensor([[[[joint + 5e-13, -2.0], [joint + 5e-13, 2.0]]]], dtype=torch.float64)
    ego_s = torch.zeros(1, dtype=torch.float64)
    (found,) = stop_line_positions(stops, chain, ego_s, zero_is_padding=False).tolist()
    assert found == pytest.approx(joint)


def test_current_route_ignores_a_point_only_lane_nearer_than_a_drivable_lane():
    from e2e_devkit.evaluation.evaluators.behavior.stop_overshoot_rules import route_chain

    lanes = torch.tensor([[[[0.0, 0.0], [0.0, 0.0]], [[20.0, 0.0], [40.0, 0.0]]]])
    chain = route_chain(lanes, zero_is_padding=False)
    assert chain.starts[0].tolist() == [[20.0, 0.0]]
    assert chain.ends[0].tolist() == [[40.0, 0.0]]
    assert not route_chain(lanes[:, :1], zero_is_padding=False).found.any()


def test_route_chain_reverses_a_lane_ending_at_the_chain_end_and_stops_at_a_gap():
    from e2e_devkit.evaluation.evaluators.behavior.stop_overshoot_rules import route_chain

    lanes = torch.tensor(
        [
            [[-50.0, 0.0], [-40.0, 0.0]],
            [[-5.0, 0.0], [5.0, 0.0]],
            [[15.0, 0.0], [6.0, 0.0]],
            [[15.0, 0.0], [25.0, 0.0]],
            [[40.0, 0.0], [50.0, 0.0]],
            [[50.0, 0.0], [60.0, 0.0]],
        ]
    )
    chain = route_chain(lanes[None], zero_is_padding=False)
    assert chain.starts[0, :, 0].tolist() == [-5.0, 6.0, 15.0]
    assert chain.ends[0, :, 0].tolist() == [5.0, 15.0, 25.0]
    assert chain.cumulative[0].tolist() == [0.0, 10.0, 19.0]


def test_detail_reports_drop_evaluators_without_current_results(tmp_path):
    from e2e_devkit.evaluation.open_loop.results import write_details

    record = {
        "case_id": "x",
        "metadata": {},
        "logs": {},
        "evaluators": {"arrival": {"passed": True}},
    }
    write_details(tmp_path, [record])
    path = tmp_path / "details" / "arrival" / "details.jsonl"
    assert path.exists()
    write_details(tmp_path, [{**record, "evaluators": {}}])
    assert not path.exists()
    write_details(tmp_path, [record])
    write_details(tmp_path, [])
    assert not path.exists()


def test_object_slots_preserve_changing_sizes_and_match_independent_boxes():
    import torch
    from t4scene.data.objects import BoxObjects, Objects, ObjectSequence

    from e2e_devkit.evaluation.evaluators.behavior.evidence import evidence, tensor
    from e2e_devkit.evaluation.evaluators.behavior.metrics import evaluate_object_avoidance

    recorded = scene()
    frames = []
    # Same slot changes occupant/size; some frames have no objects at all.
    for index, timestamp in enumerate(recorded.timestamps_ns):
        count = index % 3
        frames.append(
            Objects(
                boxes=BoxObjects(
                    positions=np.tile([5.0, 0.0, 0.0], (count, 1)),
                    headings=np.zeros(count),
                    dimensions=np.tile([2.0, 2.0 + index % 7, 2.0], (count, 1)),
                ),
                timestamp_ns=int(timestamp),
            )
        )
    recorded.annotations = ObjectSequence.from_frames(frames)
    packed = evidence(recorded, 80, objects=True, shape=True)
    assert packed["neighbor_agents_future"].shape == (1, 2, 80, 4)
    assert packed["agent_shape"].shape == (1, 2, 80, 2)

    # Independently score each observed box as a static-size track, as the tensor metric reads it.
    tracks, sizes = [], []
    for t, frame in enumerate(frames[31:]):
        for j in range(len(frame.boxes)):
            track = np.zeros((80, 4))
            track[t] = [5.0, 0.0, 1.0, 0.0]
            tracks.append(track)
            sizes.append(frame.boxes.dimensions[j, :2])
    legacy = {
        **packed,
        "neighbor_agents_future": tensor(np.stack(tracks)),
        "agent_shape": tensor(np.stack(sizes)),
    }
    trajectory = xy_yaw_to_xy_cos_sin(float64(prediction(0.0).poses[0]))[None]
    current = evaluate_object_avoidance(trajectory, packed, {})
    expected = evaluate_object_avoidance(trajectory, legacy, {})
    for section in ("scores", "details"):
        left, right = getattr(current, section), getattr(expected, section)
        if section == "scores":
            for key in left:
                torch.testing.assert_close(left[key], right[key])
        else:
            for category in left:
                for key in left[category]:
                    torch.testing.assert_close(left[category][key], right[category][key])


def test_summary_preserves_evaluator_diagnostics_for_custom_aggregation():
    from e2e_devkit.evaluation.runtime.artifacts import encode

    class WeightedEvaluator(PredictionErrorEvaluator):
        def aggregate(self, results):
            return {"observations": sum(int(r.diagnostics["weights"].sum()) for r in results)}

    row = {
        "case_id": "weighted",
        "errors": {},
        "passed": None,
        "metadata": {},
        "evaluators": {
            "weighted": encode(EvaluatorResult(diagnostics={"weights": np.array([2, 3])}))
        },
    }
    evaluation = EvaluationRunner({"weighted": {"type": "prediction_error"}})
    evaluation.evaluators["weighted"] = WeightedEvaluator()
    summary = summarize(stored_results([row], evaluation), evaluation)
    assert summary["groups"]["all"]["weighted"] == {"observations": 5}


def test_grouped_reports_keep_raw_diagnostics_and_use_evaluator_reductions():
    """Grouped reports preserve user-owned results and each reducer’s denominator."""
    from e2e_devkit.evaluation.evaluators.aggregation import aggregate_groups

    evaluation = EvaluationRunner(
        {"error": {"type": "prediction_error"}, "health": {"type": "simulation_health"}}
    )
    result = EvaluationResult(
        case_id="test",
        evaluators={
            "error": EvaluatorResult(metrics={"ade_m": 2}, diagnostics={"trace": [1, 2]}),
            "health": EvaluatorResult(passed=False, diagnostics={"error_code": "timeout"}),
        },
    )
    report = aggregate_groups(evaluation, {"suite:smoke": [result]}, ("suite",))
    assert report["groups"]["suite:smoke"]["health"]["error_codes"] == {"timeout": 1}
    assert report["balanced"]["suite"] == {"error": {"ade_m": {"mean": 2, "groups": 1}}}
    assert result.evaluators["error"].diagnostics == {"trace": [1, 2]}


def test_macro_aggregation_uses_observation_counts_not_worker_means():
    from e2e_devkit.evaluation.evaluators.aggregation import macro_average

    results = [EvaluatorResult(metrics={"error": v}) for v in (1, 2, 9, None)]
    results.append(EvaluatorResult())
    assert macro_average(results) == {"error": {"sum": 12, "count": 3, "mean": 4}}
    assert macro_average([EvaluatorResult(metrics={"error": None})]) == {}
    with pytest.raises(ValueError, match="nonfinite"):
        macro_average([EvaluatorResult(metrics={"error": float("nan")})])


def test_explicit_report_groups_combine_samples_across_recordings():
    rows = [
        (
            EvaluationResult(
                case_id=str(i),
                evaluators={"error": EvaluatorResult(metrics={"ade_m": i})},
            ),
            {
                "recording_id": bag,
                "tags": ["weather:rain"],
                "groups": ["case:intersection_1", "weather:rain"],
            },
        )
        for i, bag in enumerate(("bag_a", "bag_b"))
    ]
    report = summarize(rows, EvaluationRunner({"error": {"type": "prediction_error"}}))
    assert report["groups"]["case:intersection_1"]["error"]["ade_m"]["count"] == 2
    assert report["groups"]["weather:rain"]["error"]["ade_m"]["mean"] == 0.5
    assert report["group_counts"]["case:intersection_1"]["completed"] == 2


def png_pixel(image, payload, xy):
    """The RGB of the case PNG pixel that holds the anchor-frame point `xy`."""
    from e2e_devkit.viz.render.canvas import SUPERSAMPLE, PilCanvas
    from e2e_devkit.viz.render.style import RenderOptions

    canvas = PilCanvas(payload, RenderOptions(view_half_m=payload.view_half_m))
    column, row = canvas.px(np.asarray(xy, dtype=np.float64)) / SUPERSAMPLE
    return np.array(image.getpixel((int(column), int(row))), dtype=float)


def blended(color, alpha):
    """`color` at `alpha` over the plot ground."""
    from e2e_devkit.viz.render.canvas import rgb
    from e2e_devkit.viz.render.style import AXES

    return alpha * np.array(rgb(color)) + (1 - alpha) * np.array(rgb(AXES))


@pytest.mark.parametrize("heading", [np.pi / 3, None])
def test_case_png_draws_objects_ego_and_plan_in_the_anchor_frame(tmp_path, heading):
    from PIL import Image
    from t4scene.data.objects import (
        BoxObjects,
        CylinderObjects,
        Objects,
        ObjectSequence,
        PolygonObjects,
    )

    from e2e_devkit.evaluation.open_loop.visualization import case_text, render_case
    from e2e_devkit.viz.render import style
    from e2e_devkit.viz.render.scene import scene_payload

    yaw = 0.7

    def turned(xy):
        return np.asarray(xy, dtype=float) @ np.array(
            [[np.cos(yaw), np.sin(yaw)], [-np.sin(yaw), np.cos(yaw)]]
        )

    ring = np.array([[30.0, 5.0], [34.0, 5.0], [32.0, 8.0]])
    annotations = Objects(
        boxes=BoxObjects(
            positions=np.array([[*turned([10.0, 3.0]), 0.0]]),
            headings=np.array([yaw]),
            dimensions=np.array([[2.0, 4.0, 2.0]]),
            track_ids=["car"],
        ),
        cylinders=CylinderObjects(
            positions=np.array([[*turned([20.0, 4.0]), 0.0]]),
            dimensions=np.ma.array([[3.0, 3.0, 0.0]], mask=[[False, False, True]]),
            headings=None if heading is None else np.array([heading + yaw]),
        ),
        polygons=PolygonObjects(
            positions=np.column_stack((turned([[32.0, 6.0], [40.0, 1.0]]), np.zeros(2))),
            headings=np.array([1.0 + yaw, yaw]),
            vertices=turned(ring),
            offsets=np.array([0, 3, 3]),
            footprint_available=np.array([True, False]),
        ),
    )
    recorded = scene()
    poses = recorded.ego.poses.copy()
    poses[:, :2] = turned(poses[:, :2])
    poses[:, 2] += yaw
    recorded.ego.poses_3d = planar_pose_3d(poses)
    recorded.annotations = ObjectSequence.from_frames([annotations] * 111)
    payload = scene_payload(recorded, prediction().poses[0])
    np.testing.assert_allclose(payload.agents.current[:, :2], [[10.0, 3.0], [20.0, 4.0]])
    np.testing.assert_allclose(payload.ego_plan[:, :2], prediction().poses[0][:, :2])
    np.testing.assert_allclose(
        payload.recorded_future[:, :2], np.arange(81)[:, None] * [0.1, 0.0], atol=1e-9
    )
    np.testing.assert_allclose(payload.object_polygons.points, [ring], atol=1e-9)
    path = tmp_path / "mixed-objects.png"
    render_case(
        recorded, prediction().poses[0], *case_text(EvaluationResult(case_id="mixed")), path
    )
    image = Image.open(path).convert("RGB")
    for xy, color, alpha in (
        ((1.0, 0.6), style.EGO, 0.85),
        ((9.0, 3.5), payload.agents.colors[0], 0.55),
        ((19.3, 4.6), payload.agents.colors[1], 0.55),
        ((32.0, 6.0), style.OBJECT, 0.55),
    ):
        np.testing.assert_allclose(png_pixel(image, payload, xy), blended(color, alpha), atol=30)
    plan, beside = png_pixel(image, payload, (6.0, 0.0)), png_pixel(image, payload, (6.0, 1.5))
    assert plan.sum() < beside.sum() - 150


def test_case_payload_of_an_empty_polygon_group_has_no_object_polygons():
    from t4scene.data.objects import Objects, ObjectSequence, PolygonObjects

    from e2e_devkit.viz.render.scene import scene_payload

    empty = PolygonObjects(
        positions=np.zeros((0, 3)),
        vertices=np.zeros((0, 2)),
        offsets=np.array([0]),
        footprint_available=np.zeros(0, dtype=bool),
    )
    recorded = scene()
    recorded.annotations = ObjectSequence.from_frames([Objects(polygons=empty)] * 111)
    payload = scene_payload(recorded, prediction().poses[0])
    assert len(payload.object_polygons.points) == 0
    assert len(payload.agents.slots) == 0


def test_case_png_of_a_scene_without_ego_dimensions_is_written(tmp_path):
    from e2e_devkit.evaluation.open_loop.visualization import case_text, render_case
    from e2e_devkit.viz.render.scene import scene_payload

    recorded = scene()
    recorded.ego = replace(recorded.ego, shape=None)
    assert scene_payload(recorded, prediction().poses[0]).ego_shape is None
    path = tmp_path / "no-shape.png"
    render_case(
        recorded, prediction().poses[0], *case_text(EvaluationResult(case_id="no-shape")), path
    )
    assert path.stat().st_size > 0


def test_a_trajectory_without_an_ego_shape_is_drawn_as_a_line(tmp_path):
    from PIL import Image

    from e2e_devkit.viz.render import style
    from e2e_devkit.viz.render.layers import FootprintLayer, render_png
    from e2e_devkit.viz.render.scene import scene_payload

    recorded = scene()
    recorded.ego = replace(recorded.ego, shape=None)
    payload = scene_payload(recorded, prediction().poses[0])
    path = tmp_path / "recorded-line.png"
    layer = FootprintLayer(source="recorded_future", color=style.RECORDED_EGO, filled=False)
    render_png(payload, path, (layer,))
    image = Image.open(path).convert("RGB")
    line, beside = png_pixel(image, payload, (4.0, 0.0)), png_pixel(image, payload, (4.0, 1.5))
    assert np.abs(line - beside).sum() > 60


def test_case_payload_uses_the_interpolated_anchor_when_its_ego_row_is_missing():
    from e2e_devkit.viz.render.scene import scene_payload

    recorded = scene()
    available = np.ones(len(recorded.timestamps_ns), dtype=bool)
    available[recorded.current_index] = False
    recorded.ego = replace(recorded.ego, available=available)
    assert recorded.current_frame.ego_status is None
    payload = scene_payload(recorded, prediction().poses[0])
    assert np.isnan(payload.ego.speed)
    assert payload.ego_shape is not None


def test_case_png_skips_agent_history_steps_without_a_position(tmp_path):
    from t4scene.data.objects import BoxObjects, Objects, ObjectSequence

    from e2e_devkit.evaluation.open_loop.visualization import case_text, render_case
    from e2e_devkit.viz.render.scene import scene_payload

    def box(positions):
        return Objects(
            boxes=BoxObjects(
                positions=positions,
                headings=np.array([0.0]),
                dimensions=np.array([[2.0, 4.0, 2.0]]),
                track_ids=["car"],
            )
        )

    recorded = scene()
    frames = [box(np.array([[10.0, 3.0, 0.0]]))] * 111
    frames[recorded.current_index - 5] = box(
        np.ma.array([[10.0, 3.0, 0.0]], mask=[[True, True, False]])
    )
    recorded.annotations = ObjectSequence.from_frames(frames)
    step_valid = scene_payload(recorded, prediction().poses[0]).agents.step_valid[0]
    assert not step_valid[-6] and step_valid[-1]
    path = tmp_path / "masked-history.png"
    render_case(
        recorded, prediction().poses[0], *case_text(EvaluationResult(case_id="masked")), path
    )
    assert path.stat().st_size > 0


def test_case_trails_follow_visible_ids_across_geometry_groups_and_missing_observations():
    from t4scene.data.objects import BoxObjects, CylinderObjects, Objects, ObjectSequence

    from e2e_devkit.viz.render.scene import scene_payload

    def group(kind, positions, tracks, *, headings=None):
        count = len(tracks)
        return kind(
            positions=np.column_stack((positions, np.zeros((count, 2)))),
            headings=np.zeros(count) if headings is None else headings,
            dimensions=np.ones((count, 3)),
            track_ids=tracks,
        )

    recorded = scene(future=0)
    past = Objects(
        boxes=group(BoxObjects, [5, 11], ["outside", "crossing"]),
        cylinders=group(CylinderObjects, [7], ["moving"], headings=np.ma.masked_all(1)),
    )
    anchor = Objects(
        boxes=group(BoxObjects, [1000, 9], ["outside", "moving"]),
        cylinders=group(CylinderObjects, [13, 15], ["crossing", None]),
    )
    recorded.annotations = ObjectSequence.from_frames([None] * 28 + [past, None, anchor])
    agents = scene_payload(recorded, None).agents
    assert agents.slots.tolist() == [1, 2, 3]
    assert agents.step_valid[:, -3:].tolist() == [
        [True, False, True],
        [True, False, True],
        [False, False, True],
    ]
    assert agents.history[:, -3, 0].tolist() == [7, 11, 0]
    assert agents.history[:, -1, 0].tolist() == [9, 13, 15]
    assert agents.history[0, -3, 2:].tolist() == [1, 0]


def test_case_payload_keeps_the_stop_lines_that_scoring_reads_through_regulatory_elements():
    from e2e_devkit.evaluation.evaluators.behavior.evidence import (
        evidence_bases,
        shared_map_evidence,
    )
    from e2e_devkit.viz.render.scene import scene_payload
    from tests.fixtures.maps import scene_with_native_map

    recorded = scene_with_native_map()
    _, anchors = evidence_bases([recorded])
    (map_data,) = shared_map_evidence(recorded, anchors[0], anchors, keys=("stop_lines",))
    scored = map_data["stop_lines"]
    drawn = scene_payload(recorded, prediction().poses[0]).stop_lines.points
    assert scored.shape[1] == len(drawn) == 1


def test_case_png_keeps_crossing_boundaries_and_skips_distant_lanes(tmp_path):
    from lanelet2.core import Lanelet, LaneletMap, LineString3d, Point3d
    from PIL import Image
    from t4scene.data.map import MapData

    from e2e_devkit.evaluation.open_loop.visualization import case_text, render_case
    from e2e_devkit.viz.render.scene import scene_payload

    identities = iter(range(1, 100))

    def boundary(y):
        return LineString3d(
            next(identities),
            [Point3d(next(identities), x, y, 0) for x in (-1000, 1000)],
            {"type": "line_thin"},
        )

    native = LaneletMap()
    native.add(Lanelet(next(identities), boundary(198), boundary(202), {"subtype": "road"}))
    native.add(Lanelet(next(identities), boundary(998), boundary(1002), {"subtype": "road"}))
    recorded = scene()
    _planar_poses = recorded.ego.poses.copy()
    _planar_poses[:, :2] += [100, 200]
    recorded.ego.poses_3d = planar_pose_3d(_planar_poses)
    recorded.map = MapData(
        lanelet_map=native, global_origin_3d=np.eye(4), scope="full", has_elevation=False
    )
    payload = scene_payload(recorded, prediction().poses[0])
    assert len(payload.lanes.center) == 1
    np.testing.assert_allclose(payload.lanes.left[0][[0, -1]], [[-1100, -2], [900, -2]])
    np.testing.assert_allclose(payload.lanes.right[0][[0, -1]], [[-1100, 2], [900, 2]])
    path = tmp_path / "local-report.png"
    render_case(recorded, prediction().poses[0], *case_text(EvaluationResult(case_id="view")), path)
    image = Image.open(path).convert("RGB")
    border = min(png_pixel(image, payload, (30.0, y)).sum() for y in np.linspace(-2.5, -1.5, 11))
    assert border < png_pixel(image, payload, (30.0, -5.0)).sum() - 60


def test_case_payload_keeps_a_lane_whose_boundary_alone_is_in_view():
    from lanelet2.core import Lanelet, LaneletMap, LineString3d, Point3d
    from t4scene.data.map import MapData

    from e2e_devkit.viz.render.scene import scene_payload

    identities = iter(range(1, 100))

    def boundary(y):
        return LineString3d(
            next(identities),
            [Point3d(next(identities), x, y, 0) for x in (-1000, 1000)],
            {"type": "line_thin"},
        )

    native = LaneletMap()
    native.add(Lanelet(next(identities), boundary(263), boundary(259), {"subtype": "road"}))
    recorded = scene()
    poses = recorded.ego.poses.copy()
    poses[:, :2] += [100, 200]
    recorded.ego.poses_3d = planar_pose_3d(poses)
    recorded.map = MapData(
        lanelet_map=native, global_origin_3d=np.eye(4), scope="full", has_elevation=False
    )
    payload = scene_payload(recorded, prediction().poses[0])
    assert len(payload.lanes.center) == 1


def test_case_payload_draws_the_map_s_own_lane_boundary_points():
    """A lane with a straight right boundary and a left boundary bending out to y = 8 m keeps that
    bend in the drawn boundary, where the lane row's resampled side would be straight.
    """
    from lanelet2.core import Lanelet, LaneletMap, LineString3d, Point3d
    from t4scene.data.map import MapData

    from e2e_devkit.viz.render.scene import scene_payload

    identities = iter(range(1, 100))

    def line(points):
        return LineString3d(
            next(identities),
            [Point3d(next(identities), x, y, 0) for x, y in points],
            {"type": "line_thin"},
        )

    native = LaneletMap()
    native.add(
        Lanelet(
            next(identities),
            line([(0.0, 3.0), (10.0, 8.0), (20.0, 3.0)]),
            line([(0.0, -3.0), (20.0, -3.0)]),
            {"subtype": "road"},
        )
    )
    recorded = scene()
    recorded.map = MapData(
        lanelet_map=native, global_origin_3d=np.eye(4), scope="full", has_elevation=False
    )
    payload = scene_payload(recorded, prediction().poses[0])
    drawn = payload.lane_boundaries.points[payload.lane_boundaries.point_valid].numpy()
    left = LineString([(0.0, 3.0), (10.0, 8.0), (20.0, 3.0)])
    # Drawn points are the boundary resampled by arc length: on it, ends included, and no
    # farther than a sampling step from its corner.
    assert max(left.distance(Point(*xy)) for xy in drawn[:, :2] if xy[1] > 0) < 1e-9
    assert np.isclose(drawn, [0.0, 3.0], atol=1e-9).all(-1).any()
    assert np.isclose(drawn, [20.0, 3.0], atol=1e-9).all(-1).any()
    assert np.linalg.norm(drawn - [10.0, 8.0], axis=-1).min() < 0.3


def test_case_payload_has_no_goal_when_the_current_row_is_masked():
    """A goal recorded at another row does not appear at a masked anchor."""
    from e2e_devkit.viz.render.scene import scene_payload

    recorded = scene()
    recorded.goal_poses_3d = np.ma.array(
        np.broadcast_to(np.eye(4), (len(recorded.timestamps_ns), 4, 4)), mask=False
    )
    recorded.goal_poses_3d[recorded.current_index] = np.ma.masked
    assert scene_payload(recorded, prediction().poses[0]).goal is None


def test_case_png_draws_no_heading_arrow_for_a_cylinder_without_a_heading(tmp_path):
    """A cylinder 8 m across, 20 m ahead and without a heading gets no arrow: the arrow layer
    renders the same image as no layer.
    """
    from t4scene.data.objects import CylinderObjects, Objects, ObjectSequence

    from e2e_devkit.viz.render.layers import AgentArrowLayer, render_png
    from e2e_devkit.viz.render.scene import scene_payload

    recorded = scene()
    cylinder = Objects(
        cylinders=CylinderObjects(
            positions=np.array([[20.0, 0.0, 0.0]]),
            dimensions=np.ma.array([[8.0, 8.0, 0.0]], mask=[[False, False, True]]),
            headings=None,
        )
    )
    recorded.annotations = ObjectSequence.from_frames([cylinder] * len(recorded.timestamps_ns))
    payload = scene_payload(recorded, prediction().poses[0])
    assert payload.agents.oriented.tolist() == [False]
    render_png(payload, tmp_path / "arrows.png", (AgentArrowLayer(),))
    render_png(payload, tmp_path / "blank.png", ())
    assert (tmp_path / "arrows.png").read_bytes() == (tmp_path / "blank.png").read_bytes()


def test_case_png_draws_a_cylinder_as_a_circle(tmp_path):
    """A cylinder 8 m across, 20 m ahead, fills its centre but not the corner of the square around
    it, 4.67 m away.
    """
    from PIL import Image
    from t4scene.data.objects import CylinderObjects, Objects, ObjectSequence

    from e2e_devkit.viz.render.layers import AgentBoxLayer, render_png
    from e2e_devkit.viz.render.scene import scene_payload

    recorded = scene()
    cylinder = Objects(
        cylinders=CylinderObjects(
            positions=np.array([[20.0, 0.0, 0.0]]),
            dimensions=np.ma.array([[8.0, 8.0, 0.0]], mask=[[False, False, True]]),
            headings=None,
        )
    )
    recorded.annotations = ObjectSequence.from_frames([cylinder] * len(recorded.timestamps_ns))
    payload = scene_payload(recorded, prediction().poses[0])
    assert payload.agents.round.tolist() == [True]
    path = tmp_path / "cylinder.png"
    render_png(payload, path, (AgentBoxLayer(),))
    image = Image.open(path).convert("RGB")
    inside, corner = png_pixel(image, payload, (21.0, 0.0)), png_pixel(image, payload, (23.3, 3.3))
    assert inside.sum() < corner.sum() - 60


def test_a_trajectory_line_breaks_where_steps_are_missing():
    from e2e_devkit.viz.render.layers import valid_runs

    poses = torch.tensor([0.0, 0.0, 1.0, 0.0], dtype=torch.float64).repeat(6, 1)
    poses[:, 0] = torch.arange(6)
    poses[2] = torch.nan
    poses[3, 2:] = 0.0
    runs = valid_runs(poses)
    assert [run[:, 0].tolist() for run in runs] == [[0.0, 1.0], [4.0, 5.0]]


def test_interrupted_rerun_cannot_merge_previous_completion(tmp_path, monkeypatch):
    from e2e_devkit.evaluation.open_loop import job
    from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig

    state = {"interrupt": False}

    class Source:
        def __len__(self):
            return 2

        def sample_metadata(self, index):
            return scene(str(index)).scene_metadata

        def get_scene(self, index, **kwargs):
            if state["interrupt"] and index == 1:
                raise KeyboardInterrupt
            return scene(str(index))

        def close(self):
            pass

    class Planner(StatelessDriver):
        requirements = EGO_HISTORY

        def drive_batch(self, scenes):
            return [prediction(1, scene) for scene in scenes]

    monkeypatch.setattr(
        "e2e_devkit.evaluation.runtime.construction.factory",
        lambda config, **kw: Source() if config["factory"] == "source" else Planner(),
    )
    config = SceneOpenLoopConfig(
        source={"factory": "source"},
        driver={"factory": "planner"},
        evaluators={"error": {"type": "prediction_error"}},
        output=str(tmp_path),
        batch_size=1,
    )
    job.run(config)
    job.merge(config)
    state["interrupt"] = True
    with pytest.raises(KeyboardInterrupt):
        job.run(config)
    assert not (tmp_path / "summary.json").exists()
    assert not (tmp_path / "rank-0/summary.json").exists()
    with pytest.raises(FileNotFoundError):
        job.merge(config)


def test_prefetch_overlaps_inference_and_confines_source_lifetime(tmp_path, monkeypatch):
    from threading import Event, get_ident

    from e2e_devkit.evaluation.open_loop import job
    from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig

    second_loaded = Event()
    reads, threads = [], []
    main_thread = get_ident()

    class Source:
        def __init__(self):
            threads.append(get_ident())

        def __len__(self):
            threads.append(get_ident())
            return 3

        def get_scene(self, index, *, fields):
            threads.append(get_ident())
            reads.append(index)
            if index == 1:
                second_loaded.set()
            return scene(str(index))

        def close(self):
            threads.append(get_ident())

    class Model(StatelessDriver):
        calls = 0

        requirements = EGO_HISTORY

        def drive_batch(self, scenes):
            assert get_ident() == main_thread
            if self.calls == 0:
                assert second_loaded.wait(5), "next batch was not read during inference"
                assert reads == [0, 1], "prefetch must stop at one batch ahead"
            self.calls += 1
            return [prediction(scene=scene) for scene in scenes]

    monkeypatch.setattr(
        "e2e_devkit.evaluation.runtime.construction.factory",
        lambda spec, **kw: Model() if kw else Source(),
    )
    config = SceneOpenLoopConfig(
        source={},
        driver={},
        output=str(tmp_path),
        evaluators={"departure": {"type": "departure"}},
        batch_size=1,
        visualize="none",
    )
    result = job.run(config)
    assert result["completed"] == 3
    assert len(set(threads)) == 1 and threads[0] != main_thread
    assert reads == [0, 1, 2]


def test_prefetch_closes_source_on_read_interruption(tmp_path, monkeypatch):
    from threading import get_ident

    from e2e_devkit.evaluation.open_loop import job
    from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig

    events = []

    class Source:
        def __len__(self):
            return 2

        def get_scene(self, index, *, fields):
            events.append(("read", get_ident()))
            raise KeyboardInterrupt("stop")

        def close(self):
            events.append(("close", get_ident()))

    monkeypatch.setattr(
        "e2e_devkit.evaluation.runtime.construction.factory",
        lambda spec, **kw: Planner() if kw else Source(),
    )
    config = SceneOpenLoopConfig(
        source={},
        driver={},
        output=str(tmp_path),
        evaluators={"departure": {"type": "departure"}},
        batch_size=1,
    )
    with pytest.raises(KeyboardInterrupt):
        job.run(config)
    assert [kind for kind, _ in events] == ["read", "close"]
    assert events[0][1] == events[1][1]
    assert not (tmp_path / "rank-0/summary.json").exists()


def test_background_drawing_overlaps_next_inference_and_records_failure(tmp_path, monkeypatch):
    from threading import Event, get_ident

    from e2e_devkit.evaluation.open_loop import job
    from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig

    started, release = Event(), Event()
    main_thread = get_ident()
    rendered = []

    class Source:
        def __len__(self):
            return 2

        def get_scene(self, index, *, fields):
            return scene(str(index))

        def close(self):
            pass

    class Model(StatelessDriver):
        calls = 0

        requirements = EGO_HISTORY

        def drive_batch(self, scenes):
            if self.calls == 1:
                try:
                    assert started.wait(5), "drawing should already run in background"
                    assert not (tmp_path / "rank-0/summary.json").exists()
                finally:
                    release.set()
            self.calls += 1
            return [prediction(scene=scene) for scene in scenes]

    def render(index, fields, poses, title, notes, path):
        assert get_ident() != main_thread
        case_id = title.split()[0]
        rendered.append(case_id)
        if case_id == "0":
            started.set()
            assert release.wait(5), "inference blocked on drawing"
            raise OSError("drawing failed")
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"png")

    monkeypatch.setattr(
        "e2e_devkit.evaluation.runtime.construction.factory",
        lambda spec, **kw: Model() if kw else Source(),
    )
    draw_in_a_thread(monkeypatch, render)
    config = SceneOpenLoopConfig(
        source={},
        driver={},
        output=str(tmp_path),
        evaluators={"departure": {"type": "departure"}},
        batch_size=1,
        scoring_batch_size=1,
        visualize="all",
    )
    result = job.run(config)
    assert rendered == ["0", "1"]
    assert result["completed"] == 2 and result["errors"] == 0
    assert result["passed"] == 2 and result["unjudged"] == 0
    record = case_records(tmp_path / "rank-0")["0"]
    assert "drawing failed" in record["logs"]["visualization_error"]
    assert "visualization_path" not in record["logs"]


@pytest.mark.parametrize("absolute_output", [False, True])
def test_rank_visualizations_survive_relocation(tmp_path, monkeypatch, absolute_output):
    import shutil

    from e2e_devkit.evaluation.open_loop import job
    from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig

    class Source:
        def __len__(self):
            return 2

        def sample_recording_id(self, index):
            return self.sample_metadata(index).recording_id

        def sample_metadata(self, index):
            return SceneMetadata(str(index), f"recording-{index}")

        def get_scene(self, index, *, fields):
            return replace(scene(str(index)), scene_metadata=self.sample_metadata(index))

        def close(self):
            pass

    def render(index, fields, poses, title, notes, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(title.split()[0].encode())

    original = tmp_path / "inference"
    original.mkdir()
    monkeypatch.chdir(original)
    monkeypatch.setattr(
        "e2e_devkit.evaluation.runtime.construction.factory",
        lambda spec, **kw: Planner() if kw else Source(),
    )
    draw_in_a_thread(monkeypatch, render)
    config = SceneOpenLoopConfig(
        source={},
        driver={},
        output=str(original / "results") if absolute_output else "results",
        evaluators={"departure": {"type": "departure"}},
        world_size=2,
        visualize="all",
    )
    for rank in range(config.world_size):
        summary = job.run(replace(config, rank=rank))
        folder = original / "results" / f"rank-{rank}"
        records = case_records(folder)
        assert list(records) == summary["case_ids"]
        for record in records.values():
            image = Path(record["logs"]["visualization_path"])
            assert not image.is_absolute()
            assert (folder / image).read_bytes() == record["case_id"].encode()

    collected = tmp_path / "merge"
    collected.mkdir()
    moved = collected / "results"
    shutil.move(original / "results", moved)
    monkeypatch.chdir(collected)
    config = replace(config, output=str(moved) if absolute_output else "results")
    with pytest.raises(ValueError, match="different runs"):
        job.merge(replace(config, driver={"different": True}))
    report = job.merge(config)
    assert report["completed"] == 2 and report["errors"] == 0
    records = [
        json.loads(line)
        for line in (moved / "details/departure/details.jsonl").read_text().splitlines()
    ]
    assert len(records) == 2
    for record in records:
        image = Path(record["logs"]["visualization_path"])
        assert not image.is_absolute()
        assert (moved / image).read_bytes() == record["case_id"].encode()


def test_unused_image_names_cannot_block_recording(tmp_path, monkeypatch):
    """Distinct cases can share a display name and anchor when the job draws no PNGs."""
    from e2e_devkit.evaluation.open_loop.policy import CaseOptions
    from e2e_devkit.evaluation.recording import EvaluationRunReader

    _, records = span_policy_run(
        tmp_path,
        monkeypatch,
        lambda sample, stamp: None,
        case_policy=lambda sample: CaseOptions(output_name="departure"),
        count=2,
        recording="portable",
    )
    replay = EvaluationRunReader(tmp_path / "rank-0/recording/run.json")
    assert [case.case_id for case in replay] == list(records) == ["sample-0", "sample-1"]


def test_readable_image_names_reject_collisions(tmp_path):
    """Two cases with one output name and anchor cannot share a visualization name."""
    info = {"case_id": "opaque-id", "output_name": "departure_1", "frame_time_ns": 3_000_000_000}
    writer = ResultWriter(tmp_path)
    assert writer.visualization_path(info).name == "departure_1__3000000000.png"
    with pytest.raises(ValueError, match="duplicate artifact name"):
        writer.visualization_path({**info, "case_id": "another-recording"})


def test_merged_report_preserves_evaluator_aggregates_and_diagnostics(tmp_path):
    from e2e_devkit.evaluation.open_loop.report import write_report

    records = []
    for i, success in enumerate([0.0, 100.0, 100.0]):
        records.append(
            {
                "case_id": str(i),
                "passed": bool(success),
                "errors": {},
                "logs": {},
                "metadata": {
                    "h5_path": "data/frames.h5",
                    "frame_index": i + 5,
                    "frame_time_ns": 123 + i,
                    "tags": [],
                },
                "evaluators": {
                    "departure": {
                        "metrics": {"success_rate_percent": success},
                        "passed": bool(success),
                        "events": {},
                        "diagnostics": {
                            "departure": {
                                "schema_version": 2,
                                "parameters": {},
                                "details": {"departure": {"departed": bool(success)}},
                            }
                        },
                    }
                },
            }
        )
    image = tmp_path / "rank-0/visualization/departure_1__123.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"png")
    records[0]["logs"]["visualization_path"] = str(image)
    evaluation = EvaluationRunner({"departure": {"type": "departure"}})
    report = summarize(stored_results(records, evaluation), evaluation)
    output = write_report(tmp_path, records, report)
    assert output == report
    assert not (tmp_path / "summary.json").exists()
    assert json.loads((tmp_path / "report.json").read_text())["completed"] == 3
    rows = [
        json.loads(line)
        for line in (tmp_path / "details/departure/details.jsonl").read_text().splitlines()
    ]
    assert [row["case_id"] for row in rows] == ["0", "1", "2"]
    assert rows[0]["diagnostics"]["departure"]["details"]["departure"] == {"departed": False}
    assert rows[0]["metadata"]["h5_path"] == "data/frames.h5"
    assert rows[0]["metadata"]["frame_index"] == 5
    assert rows[0]["metrics"] == {"success_rate_percent": 0.0}
    assert (tmp_path / rows[0]["logs"]["visualization_path"]).read_bytes() == b"png"
    assert "visualization_path" not in rows[1]["logs"]
    import shutil

    moved = tmp_path / "relocated"
    shutil.copytree(tmp_path / "details", moved / "details")
    shutil.copytree(tmp_path / "visualization", moved / "visualization")
    relocated_row = json.loads(
        (moved / "details/departure/details.jsonl").read_text().splitlines()[0]
    )
    assert not Path(relocated_row["logs"]["visualization_path"]).is_absolute()
    assert (moved / relocated_row["logs"]["visualization_path"]).read_bytes() == b"png"


def test_merge_uses_case_counts_and_restores_source_order(tmp_path):
    from e2e_devkit.evaluation.open_loop import job
    from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig

    config = SceneOpenLoopConfig(
        source={},
        driver={},
        output=str(tmp_path),
        world_size=2,
        evaluators={"departure": {"type": "departure"}},
    )
    # Rank 0 has one failure; rank 1 has two successes. Rank means would give 50%.
    for rank, samples in enumerate([[(2, 0.0)], [(0, 100.0), (1, 100.0)]]):
        directory = tmp_path / f"rank-{rank}"
        writer = ResultWriter(directory)
        records = []
        for index, score in samples:
            case_id = str(index)
            result = EvaluationResult(
                case_id=case_id,
                evaluators={
                    "departure": EvaluatorResult(
                        metrics={"success_rate_percent": score},
                        passed=bool(score),
                    )
                },
            )
            info = {"source_index": index, "tags": []}
            writer.write_result(result, info)
            records.append((result, info))
        writer.flush()
        summary = summarize(records, EvaluationRunner({"departure": {"type": "departure"}}))
        summary.update(
            expected=len(samples),
            case_ids=[result.case_id for result, _ in records],
            scoring_identity={"fingerprint": "one-scoring"},
        )
        write_rank_record(
            directory / "summary.json",
            RankInfo(rank, 2),
            job.config_fingerprint(config),
            input={"identity": "one-list", "size": 3},
            **summary,
        )
    report = job.merge(config)
    assert report["completed"] == 3
    assert json.loads((tmp_path / "report.json").read_text()) == report
    assert report["groups"]["all"]["departure"]["success_rate_percent"]["mean"] == pytest.approx(
        200 / 3
    )
    rows = [
        json.loads(line)
        for line in (tmp_path / "details/departure/details.jsonl").read_text().splitlines()
    ]
    assert [row["case_id"] for row in rows] == ["0", "1", "2"]


def test_failed_anchors_with_same_case_tag_keep_distinct_error_records(tmp_path, monkeypatch):
    from e2e_devkit.evaluation.open_loop import job
    from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig

    class Source:
        def __len__(self):
            return 2

        def sample_metadata(self, index):
            return SceneMetadata(
                f"anchor-{index}", "recording", tags=("open_loop_case:departure_1",)
            )

        def get_scene(self, index, *, fields):
            raise FileNotFoundError("missing recording")

        def close(self):
            pass

    monkeypatch.setattr(
        "e2e_devkit.evaluation.runtime.construction.factory",
        lambda spec, **kw: Planner() if kw else Source(),
    )
    config = SceneOpenLoopConfig(
        source={},
        driver={},
        output=str(tmp_path),
        evaluators={"departure": {"type": "departure"}},
        batch_size=1,
    )
    report = job.run(config)
    assert report["completed"] == report["expected"] == report["errors"] == 2
    records = case_records(tmp_path / "rank-0")
    assert set(records) == {"anchor-0", "anchor-1"}
    assert all("missing recording" in record["errors"]["source"] for record in records.values())
    assert job.merge(config)["errors"] == 2


@pytest.mark.parametrize("with_metadata", [True, False])
def test_caller_policy_selects_evaluators_names_and_groups(tmp_path, monkeypatch, with_metadata):
    from e2e_devkit.evaluation.open_loop import job
    from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig
    from e2e_devkit.evaluation.open_loop.policy import CaseOptions

    selected, fields_seen = [], []
    item = scene("opaque")
    item.scene_metadata = SceneMetadata("opaque", "recording", tags=("project:test",))

    class Source:
        def __len__(self):
            return 1

        def get_scene(self, index, *, fields):
            fields_seen.append(fields)
            return item

        def close(self):
            pass

    if with_metadata:
        Source.sample_metadata = lambda self, index: item.scene_metadata

    def policy(metadata):
        selected.append(metadata)
        assert metadata.tags == ("project:test",)
        return CaseOptions(evaluators=("departure",), output_name="readable_case")

    def build(spec, **kwargs):
        if spec.get("factory") == "project:policy":
            return policy
        return Planner() if kwargs else Source()

    monkeypatch.setattr("e2e_devkit.evaluation.runtime.construction.factory", build)
    config = SceneOpenLoopConfig(
        source={},
        driver={},
        case_policy={"factory": "project:policy"},
        output=str(tmp_path),
        evaluators={
            "departure": {"type": "departure"},
            "object_avoidance": {"type": "object_avoidance"},
        },
        visualize="none",
        tag_groups=("project",),
    )
    report = job.run(config)
    assert selected == [item.scene_metadata]
    assert report["completed"] == 1 and report["errors"] == 0
    assert set(report["groups"]["all"]) == {"departure"}
    assert report["group_counts"]["project:test"]["completed"] == 1
    assert list(case_records(tmp_path / "rank-0")) == ["opaque"]
    assert ("annotations" in fields_seen[0]) is (not with_metadata)
    assert job.merge(config)["groups"] == report["groups"]


def span_policy_run(
    tmp_path,
    monkeypatch,
    span_policy,
    case_policy=None,
    count=1,
    recording="none",
    with_metadata=False,
    tag_groups=(),
):
    """Run `count` copies of one Scene through the Scene job with `span_policy` (and `case_policy`)."""
    from e2e_devkit.evaluation.open_loop import job
    from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig

    items = [scene(f"sample-{i}") for i in range(count)]

    class Source:
        def __len__(self):
            return count

        def get_scene(self, index, *, fields):
            return items[index]

        def close(self):
            pass

    if with_metadata:
        Source.sample_metadata = lambda self, index: items[index].scene_metadata

    def build(spec, **kwargs):
        if spec.get("factory") == "project:span":
            return span_policy
        if spec.get("factory") == "project:case":
            return case_policy
        return Planner() if kwargs else Source()

    monkeypatch.setattr("e2e_devkit.evaluation.runtime.construction.factory", build)
    config = SceneOpenLoopConfig(
        source={},
        driver={},
        span_policy={"factory": "project:span"},
        case_policy=None if case_policy is None else {"factory": "project:case"},
        tag_groups=tag_groups,
        recording=recording,
        output=str(tmp_path),
        evaluators={"departure": {"type": "departure"}},
        visualize="none",
    )
    report = job.run(config)
    return report, case_records(tmp_path / "rank-0")


def test_a_span_policy_gives_each_sample_its_span_from_its_anchor_time(tmp_path, monkeypatch):
    """The span policy is asked once the Scene is read, with its metadata and anchor time, and the
    case is judged over the span it returns; None keeps the evaluators' horizons.
    """
    asked = []

    def span_of(metadata, frame_time_ns):
        asked.append((metadata.scene_id, frame_time_ns))
        return 2.0 if metadata.scene_id == "sample-0" else None

    report, records = span_policy_run(tmp_path, monkeypatch, span_of, count=2)
    assert report["completed"] == 2 and report["errors"] == 0
    assert asked == [("sample-0", 3_000_000_000), ("sample-1", 3_000_000_000)]
    assert records["sample-0"]["metadata"]["span_s"] == 2.0
    assert "span_s" not in records["sample-1"]["metadata"]
    details = records["sample-0"]["evaluators"]["departure"]["diagnostics"]["departure"]
    assert details["details"]["departure"]["horizon_s"] == pytest.approx(2.0)


@pytest.mark.parametrize("span", [0.0, -1.0, float("nan"), float("inf"), "2", True])
def test_a_span_policy_value_that_is_not_a_positive_number_is_that_case_s_error(
    tmp_path, monkeypatch, span
):
    """A span that is not positive finite seconds fails the sample it was given for, not the run."""
    report, _ = span_policy_run(
        tmp_path,
        monkeypatch,
        lambda metadata, t: span if metadata.scene_id == "sample-0" else 2.0,
        count=2,
    )
    assert report["errors"] == 1 and report["completed"] == 2


@pytest.mark.parametrize("with_metadata", [False, True])
def test_a_case_policy_that_raises_is_that_case_s_error(tmp_path, monkeypatch, with_metadata):
    """A sample that the case policy cannot classify fails alone and still counts in its groups."""
    from e2e_devkit.evaluation.open_loop.policy import CaseOptions

    def choose(sample):
        if sample.scene_id == "sample-0":
            raise KeyError("test_kind")
        return CaseOptions()

    report, records = span_policy_run(
        tmp_path,
        monkeypatch,
        lambda sample, stamp: None,
        case_policy=choose,
        count=2,
        with_metadata=with_metadata,
        tag_groups=("weather",),
    )
    assert report["errors"] == 1 and report["completed"] == 2
    assert "test_kind" in records["sample-0"]["errors"]["source"]
    assert "departure" in records["sample-1"]["evaluators"]
    assert report["group_counts"]["weather:none"]["errors"] == 1


def test_the_configuration_fingerprint_ignores_rank_topology_only():
    from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig
    from e2e_devkit.evaluation.open_loop.job import config_fingerprint

    config = SceneOpenLoopConfig(
        source={}, driver={}, output="out", evaluators={"departure": {"type": "departure"}}
    )
    spanned = replace(config, span_policy={"factory": "project:span"})
    assert config_fingerprint(spanned) != config_fingerprint(config)
    for topology in ({"scoring_batch_size": 1}, {"rank": 0, "output": "elsewhere"}):
        assert config_fingerprint(replace(config, **topology)) == config_fingerprint(config)


def test_default_policy_treats_project_tags_as_opaque(tmp_path, monkeypatch):
    from e2e_devkit.evaluation.open_loop import job
    from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig

    item = scene("stable-id")
    item.scene_metadata = SceneMetadata(
        "stable-id",
        "recording",
        tags=("open_loop_category:unknown", "open_loop_case:named_case"),
    )

    class Source:
        def __len__(self):
            return 1

        def sample_metadata(self, index):
            return item.scene_metadata

        def get_scene(self, index, *, fields):
            return item

        def close(self):
            pass

    monkeypatch.setattr(
        "e2e_devkit.evaluation.runtime.construction.factory",
        lambda spec, **kw: Planner() if kw else Source(),
    )
    config = SceneOpenLoopConfig(
        source={},
        driver={},
        output=str(tmp_path),
        evaluators={"departure": {"type": "departure"}, "arrival": {"type": "arrival"}},
        visualize="none",
    )
    report = job.run(config)
    assert report["errors"] == 0
    assert set(report["groups"]) == {"all"}
    assert set(report["groups"]["all"]) == {"departure", "arrival"}
    record = case_records(tmp_path / "rank-0")["stable-id"]
    assert record["metadata"]["tags"] == list(item.scene_metadata.tags)


@pytest.mark.parametrize(
    "options, message",
    [
        ({"evaluators": ()}, "nonempty"),
        ({"evaluators": "departure"}, "list of strings"),
        ({"output_name": ""}, "must not be empty"),
    ],
)
def test_invalid_case_options_rejected(options, message):
    from e2e_devkit.evaluation.open_loop.policy import CaseOptions

    with pytest.raises(ValueError, match=message):
        CaseOptions(**options)


@pytest.mark.parametrize("unknown", [False, True])
def test_policy_failure_and_source_failure_keep_case_accounting(tmp_path, monkeypatch, unknown):
    from e2e_devkit.evaluation.open_loop import job
    from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig
    from e2e_devkit.evaluation.open_loop.policy import CaseOptions

    calls = []

    class Source:
        def __len__(self):
            return 1

        def sample_metadata(self, index):
            return SceneMetadata("anchor", "recording", tags=("project:scene",))

        def get_scene(self, index, *, fields):
            calls.append(index)
            raise FileNotFoundError("missing recording")

        def close(self):
            pass

    def build(spec, **kwargs):
        if spec.get("factory") == "project:policy":
            return lambda sample: CaseOptions(evaluators=("unknown" if unknown else "departure",))
        return Planner() if kwargs else Source()

    monkeypatch.setattr("e2e_devkit.evaluation.runtime.construction.factory", build)
    config = SceneOpenLoopConfig(
        source={},
        driver={},
        case_policy={"factory": "project:policy"},
        output=str(tmp_path),
        evaluators={"departure": {"type": "departure"}, "other": {"type": "departure"}},
        recording="portable",
        tag_groups=("project",),
    )
    if unknown:
        with pytest.raises(ValueError, match="unknown evaluators"):
            job.run(config)
        assert calls == []
        assert not (tmp_path / "rank-0/summary.json").exists()
        return
    report = job.run(config)
    assert report["expected"] == report["completed"] == report["errors"] == 1
    record = case_records(tmp_path / "rank-0")["anchor"]
    from e2e_devkit.evaluation.recording import EvaluationRunReader

    (failed,) = EvaluationRunReader(tmp_path / "rank-0/recording/run.json")
    assert failed.excluded_evaluators == ("other",)
    assert failed.tags == ("project:scene",)
    assert "missing recording" in record["errors"]["source"]
    assert calls == [0]
    assert report["group_counts"]["project:scene"]["errors"] == 1
    monkeypatch.setattr(
        "e2e_devkit.evaluation.runtime.construction.factory",
        lambda *a, **kw: pytest.fail("merge must not call factories"),
    )
    assert job.merge(config)["errors"] == 1


@pytest.mark.parametrize("with_metadata", [False, True])
@pytest.mark.parametrize("invalid", ["type", "unknown"])
def test_policy_errors_propagate_and_close_source(tmp_path, monkeypatch, with_metadata, invalid):
    from e2e_devkit.evaluation.open_loop import job
    from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig
    from e2e_devkit.evaluation.open_loop.policy import CaseOptions

    item, closed = scene(), []

    class Source:
        def __len__(self):
            return 1

        def get_scene(self, index, *, fields):
            return item

        def close(self):
            closed.append(True)

    if with_metadata:
        Source.sample_metadata = lambda self, index: item.scene_metadata

    def build(spec, **kwargs):
        if spec.get("factory") == "policy":
            return lambda metadata: (
                {} if invalid == "type" else CaseOptions(evaluators=("missing",))
            )
        return Planner() if kwargs else Source()

    monkeypatch.setattr("e2e_devkit.evaluation.runtime.construction.factory", build)
    config = SceneOpenLoopConfig(
        source={},
        driver={},
        output=str(tmp_path),
        evaluators={"departure": {"type": "departure"}},
        case_policy={"factory": "policy"},
    )
    with pytest.raises((TypeError, ValueError), match="case_policy"):
        job.run(config)
    assert closed == [True]
    assert not (tmp_path / "rank-0/summary.json").exists()


def test_source_metadata_contract_violation_propagates(tmp_path, monkeypatch):
    from e2e_devkit.evaluation.open_loop import job
    from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig

    class Source:
        def __len__(self):
            return 1

        def sample_metadata(self, index):
            return scene("expected").scene_metadata

        def get_scene(self, index, *, fields):
            return scene("different")

        def close(self):
            pass

    monkeypatch.setattr(
        "e2e_devkit.evaluation.runtime.construction.factory",
        lambda spec, **kw: Planner() if kw else Source(),
    )
    config = SceneOpenLoopConfig(
        source={}, driver={}, output=str(tmp_path), evaluators={"departure": {"type": "departure"}}
    )
    with pytest.raises(ValueError, match="sample_metadata differs"):
        job.run(config)


def _two_ranks(tmp_path, inputs, cases=(["0"], ["1"])):
    """The config and two ranks that ran `cases` of the inputs `inputs` (their `input` records)."""
    from e2e_devkit.evaluation.open_loop import job
    from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig

    config = SceneOpenLoopConfig(
        source={},
        driver={},
        output=str(tmp_path),
        world_size=2,
        evaluators={"departure": {"type": "departure"}},
    )
    for rank, (ids, record) in enumerate(zip(cases, inputs, strict=True)):
        folder = tmp_path / f"rank-{rank}"
        writer = ResultWriter(folder)
        writer.reset()
        for case_id in ids:
            writer.write_result(EvaluationResult(case_id=case_id), {"source_index": int(case_id)})
        writer.flush()
        write_rank_record(
            folder / "summary.json",
            RankInfo(rank, 2),
            job.config_fingerprint(config),
            input=record,
            case_ids=ids,
            expected=len(ids),
            scoring_identity={"fingerprint": "one-scoring"},
        )
    return config


def test_merge_refuses_ranks_that_sharded_different_inputs(tmp_path):
    """A rank rerun after its list was regenerated at the same path records another input."""
    from e2e_devkit.evaluation.open_loop import job

    config = _two_ranks(
        tmp_path, [{"identity": "old-list", "size": 2}, {"identity": "new-list", "size": 2}]
    )
    with pytest.raises(ValueError, match="different inputs"):
        job.merge(config)
    assert not (tmp_path / "report.json").exists()


def test_merge_refuses_ranks_that_leave_a_case_uncovered(tmp_path):
    from e2e_devkit.evaluation.open_loop import job

    one_list = {"identity": "one-list", "size": 3}
    config = _two_ranks(tmp_path, [one_list, one_list])
    with pytest.raises(ValueError, match="exactly once"):
        job.merge(config)
    assert not (tmp_path / "report.json").exists()


@pytest.mark.parametrize("saved", [[], ["case", "other"]])
def test_merge_requires_the_rank_case_records_to_match_its_summary(tmp_path, saved):
    """Merge refuses a rank whose case records miss or add cases against its summary."""
    from e2e_devkit.evaluation.open_loop import job
    from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig

    config = SceneOpenLoopConfig(
        source={}, driver={}, output=str(tmp_path), evaluators={"departure": {"type": "departure"}}
    )
    folder = tmp_path / "rank-0"
    writer = ResultWriter(folder)
    writer.reset()
    for case_id in saved:
        writer.write_result(EvaluationResult(case_id=case_id), {})
    writer.flush()
    write_rank_record(
        folder / "summary.json", RankInfo(), job.config_fingerprint(config), case_ids=["case"]
    )
    with pytest.raises(ValueError, match="case records differ"):
        job.merge(config)
    assert not (tmp_path / "report.json").exists()


class _PoisonedPlanner(StatelessDriver):
    """Fails any batch holding the Scene `poison`, in `drive_batch` or, with `prepares`, in
    `prepare_batch`.
    """

    def __init__(self, poison, prepares):
        self.poison, self.prepares = poison, prepares
        if prepares:
            self.prepare_batch = self._prepare

    def _prepare(self, scenes):
        if self.poison in scenes:
            raise RuntimeError("bad input")
        return {"count": len(scenes)}

    def drive_batch(self, scenes, **kwargs):
        if self.poison in scenes and not self.prepares:
            raise RuntimeError("bad input")
        assert not self.prepares or kwargs["model_batch"]["count"] == len(scenes)
        return [prediction(scene=item) for item in scenes]


@pytest.mark.parametrize("prepares", [False, True])
def test_one_failing_scene_fails_only_its_case_not_the_inference_batch(tmp_path, prepares):
    scenes = [scene(identity=f"case-{i}") for i in range(4)]
    cases = [
        OpenLoopCase(case_id=f"c{i}", scene=s, evaluators=("error",)) for i, s in enumerate(scenes)
    ]
    runner = SceneBatchOpenLoopRunner(
        driver=_PoisonedPlanner(scenes[2], prepares),
        evaluation=EvaluationRunner({"error": {"type": "prediction_error"}}),
    )
    results = runner.run_batch(cases)
    assert [bool(r.errors) for r in results] == [False, False, True, False]
    assert results[2].errors["runtime.prediction"] == "inference.batch: RuntimeError: bad input"
    assert results[0].evaluators["error"].metrics["ade_m"] == pytest.approx(0)
