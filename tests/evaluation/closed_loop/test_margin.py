"""Recorded preparation drives actual margin checks with one shared ID map."""

from dataclasses import replace

import numpy as np
import pytest
from t4scene.data.ego import EgoSequence
from t4scene.taxonomy import PerceptionLabelV1

from e2e_devkit.evaluation.base.episode_evaluator import EpisodeEvaluatorInput
from e2e_devkit.evaluation.base.evaluator import EvaluatorResult
from e2e_devkit.evaluation.closed_loop import margin as preparation
from e2e_devkit.evaluation.closed_loop.margin import RecordedMarginEpisode, scene_verdict
from e2e_devkit.evaluation.evaluators.lane_goal.evaluator import (
    LaneGoalEvaluator,
)
from e2e_devkit.evaluation.evaluators.margin.evaluator import MarginEvaluator, MarginReference
from e2e_devkit.geometry.arrays import float64
from e2e_devkit.geometry.transforms import planar_matrix
from tests.fixtures.margin import (
    RIGHT,
    ROUTE_ROAD,
    TICKS,
    ego_poses,
    recording,
    road_user,
    route,
    scene,
)


def evaluate(episode, runs, config=None):
    """Each named run joined to the episode and scored by one MarginEvaluator."""
    evaluator = MarginEvaluator(config)
    return {
        name: evaluator.evaluate_episode(episode.join(run).inputs) for name, run in runs.items()
    }


@pytest.mark.parametrize("kind", ["lane_change", "avoidance", "pull_out"])
def test_fragments_become_one_eligible_collision_history(kind):
    raw = recording()
    before_ids = raw.annotations.values.boxes.track_ids
    before_positions = raw.annotations.values.boxes.positions.copy()
    raw_result = MarginEvaluator().evaluate_episode(
        EpisodeEvaluatorInput(
            executed_scene=raw,
            references={"margin": MarginReference(kind=kind, recorded_poses=raw.ego.poses)},
        )
    )
    assert raw_result.passed is True
    prepared = RecordedMarginEpisode(raw, kind=kind)
    assert prepared.aliases == {"last": "first"}
    result = evaluate(prepared, {"model": raw})["model"]
    assert result.diagnostics["margin"]["kind"] == kind  # the scenario's kind labels the result
    assert result.passed is False
    assert result.metrics["at_fault_collision_count"] == 1
    assert result.metrics["margin_failure_count"] == 0
    assert result.diagnostics["margin"]["contacts"][0]["track_id"] == "first"
    assert all(line == 0.0 for line in result.diagnostics["margin"]["config"]["line_m"].values())
    joined = prepared.join(raw).inputs.executed_scene
    np.testing.assert_array_equal(joined.annotations.values.boxes.positions, before_positions)
    assert raw.annotations.values.boxes.track_ids == before_ids


def test_aliases_are_found_only_once_and_reused_for_different_model_egos(monkeypatch):
    raw = recording()
    original = preparation.find_track_aliases
    calls = []

    def counted(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(preparation, "find_track_aliases", counted)
    prepared = RecordedMarginEpisode(raw, kind="lane_change")
    other_poses = raw.ego.poses.copy()
    other_poses[:, 1] = 10.0
    other = replace(raw, ego=EgoSequence.from_planar(poses=other_poses, shape=raw.ego.shape))
    results = evaluate(prepared, {"contact": raw, "clear": other})
    assert len(calls) == 1 and calls[0] is raw
    assert results["contact"].passed is False and results["clear"].passed is True
    assert set(prepared.join(other).inputs.executed_scene.annotations.values.boxes.track_ids) == {
        "first"
    }
    aliases = prepared.aliases
    aliases.clear()
    assert prepared.aliases == {"last": "first"}


def test_ignored_fragments_never_join_or_cause_contacts():
    raw = recording()
    prepared = RecordedMarginEpisode(raw, kind="avoidance", ignored_track_ids=("last",))
    assert prepared.aliases == {}
    assert evaluate(prepared, {"model": raw})["model"].passed is True


def test_reference_comes_from_recording_and_keeps_other_references():
    raw = recording()
    prepared = RecordedMarginEpisode(raw, kind="avoidance", window_rows=50, trailing_vehicle=True)
    poses = raw.ego.poses.copy()
    poses[:, 1] += 0.2
    executed = replace(raw, ego=EgoSequence.from_planar(poses=poses, shape=raw.ego.shape))
    short = executed.slice_time(0, 20)
    others = {"other": "kept"}
    inputs = prepared.join(short, references=others).inputs
    reference = inputs.references["margin"]
    # The whole recorded reference: the evaluator says the run is shorter than its window.
    np.testing.assert_allclose(reference.recorded_poses, raw.ego.poses)
    assert reference.window_rows == 50 and reference.trailing_vehicle is True
    rows = MarginEvaluator().evaluate_episode(inputs).diagnostics["margin"]
    assert rows["trailing_vehicle"] is True  # the scenario's flag reaches the result
    assert [rows[key] for key in ("window_rows", "executed_rows", "recorded_rows")] == [
        50,
        20,
        len(raw.timestamps_ns),
    ]
    assert inputs.references["other"] == "kept"
    assert others == {"other": "kept"}
    with pytest.raises(ValueError, match="already contain"):
        prepared.join(short, references=inputs.references)


@pytest.mark.parametrize("invalid", ["scene", "recording", "clock", "frame", "shape", "no ego"])
def test_reject_unrelated_or_misaligned_execution(invalid):
    raw = recording()
    prepared = RecordedMarginEpisode(raw, kind="lane_change")
    if invalid in {"scene", "recording"}:
        field = "scene_id" if invalid == "scene" else "recording_id"
        other = replace(raw, scene_metadata=replace(raw.scene_metadata, **{field: "different"}))
    elif invalid == "clock":
        other = replace(raw, timestamps_ns=raw.timestamps_ns + 100_000_000)
    elif invalid == "frame":
        other = replace(raw, global_origin_3d=planar_matrix(float64([10.0, 0.0, 1.0, 0.0])).numpy())
    elif invalid == "shape":
        other = replace(raw, ego=replace(raw.ego, shape=replace(raw.ego.shape, width=2.1)))
    else:
        other = replace(raw, ego=None)  # a valid Scene, but nothing to compare with the recording
    with pytest.raises(ValueError):
        prepared.join(other)


def test_recorded_poses_must_be_known_and_window_in_bounds():
    raw = recording()
    unavailable = np.ones(TICKS, bool)
    unavailable[3] = False
    with pytest.raises(ValueError, match="recorded ego"):
        RecordedMarginEpisode(
            replace(raw, ego=replace(raw.ego, available=unavailable)), kind="pull_out"
        )
    with pytest.raises(ValueError, match="window_rows exceeds"):
        RecordedMarginEpisode(raw, kind="pull_out", window_rows=TICKS + 1)
    with pytest.raises(ValueError, match="recorded NumPy ego"):
        RecordedMarginEpisode(replace(raw, ego=None), kind="pull_out")
    # MarginReference's plain array would drop a row's mask and read the data under it as a
    # known pose, so preparation refuses a masked row; the Scene's own validation refuses a
    # non-finite pose.
    hidden, broken = raw.ego.poses_3d.copy(), raw.ego.poses_3d.copy()
    hidden[3] = np.ma.masked
    broken[3, 0, 3] = np.nan
    for poses, message in ((hidden, "known recorded poses"), (broken, "finite")):
        with pytest.raises(ValueError, match=message):
            RecordedMarginEpisode(
                replace(raw, ego=replace(raw.ego, poses_3d=poses)), kind="pull_out"
            )


def test_distances_use_joined_history_too():
    poses = ego_poses()
    objects = [
        road_user(
            name, PerceptionLabelV1.CAR, poses[start:stop, 0] + 12, 1.75, ticks=range(start, stop)
        )
        for name, start, stop in (("first", 30, 35), ("last", 35, 40))
    ]
    raw = scene(poses, objects)
    episode = RecordedMarginEpisode(raw, kind="lane_change")
    result = evaluate(episode, {"model": raw})["model"]
    assert result.passed is True
    records = result.diagnostics["margin"]["road_users"]
    assert len(records) == 1 and records[0]["track_id"] == "first"
    assert records[0]["distance_m"] > 0 and records[0]["line_m"] == 0


def test_yield_consumes_the_same_prepared_scene():
    from e2e_devkit.evaluation.evaluators.yield_crossing.evaluator import (
        YieldCrossingEvaluator,
        YieldCrossingReference,
    )

    raw = recording()
    episode = RecordedMarginEpisode(raw, kind="lane_change")
    references = {
        "yield_crossing": YieldCrossingReference(
            target_track_ids=(),
            recorded_path_xy=raw.ego.poses[:, :2],
        )
    }
    inputs = episode.join(raw, references=references).inputs
    yielding = YieldCrossingEvaluator().evaluate_episode(inputs)
    margin = MarginEvaluator().evaluate_episode(inputs)
    assert (
        yielding.metrics["at_fault_collision_count"]
        == margin.metrics["at_fault_collision_count"]
        == 1
    )
    assert yielding.diagnostics["yield_crossing"]["contacts"][0]["track_id"] == "first"


@pytest.mark.parametrize("field", ["annotations", "ego"])
def test_execution_measurements_must_align_with_the_shared_grid(field):
    raw = recording()
    episode = RecordedMarginEpisode(raw, kind="lane_change")
    if field == "annotations":
        changed = replace(
            raw,
            annotations=replace(raw.annotations, timestamps_ns=raw.timestamps_ns + 1),
        )
    else:
        changed = replace(raw, ego=replace(raw.ego, odometry_timestamps_ns=raw.timestamps_ns + 1))
    with pytest.raises(ValueError, match="aligned to Scene rows"):
        episode.join(changed)


def test_a_lane_goal_scenario_is_judged_on_its_margin_and_its_goal():
    # A lane change with nobody around, on a route whose preferred lane shifts left.
    raw = scene(ego_poses(), map_data=ROUTE_ROAD, routes=route(11, 22))
    episode = RecordedMarginEpisode(raw, kind="lane_change", lane_goal=True, every_road_user=True)
    stays = replace(
        raw,
        ego=EgoSequence.from_planar(
            poses=ego_poses(lateral=lambda t: np.full_like(t, RIGHT)), shape=raw.ego.shape
        ),
    )
    runs = {"model": raw, "stays": stays}
    # The command's path: each run joined once, both evaluators on the same inputs.
    inputs = {name: episode.join(run).inputs for name, run in runs.items()}
    margins = {name: MarginEvaluator().evaluate_episode(i) for name, i in inputs.items()}
    goal = LaneGoalEvaluator()
    goals = {name: goal.evaluate_episode(i) for name, i in inputs.items()}
    assert episode.lane_goal is True and margins["model"].passed and margins["stays"].passed
    assert scene_verdict(margins["model"], goals["model"], easy=True) is True
    assert (
        goals["stays"].passed is False
        and scene_verdict(margins["stays"], goals["stays"], easy=True) is False
    )
    # An easy scene's margin counts every road user, instead of the manoeuvre's roles.
    assert episode.reference.every_road_user is True
    assert margins["model"].diagnostics["margin"]["every_road_user"] is True
    # A normal scene judges its lane goal too, with margin in the manoeuvre's roles.
    normal = RecordedMarginEpisode(raw, kind="lane_change", lane_goal=True)
    assert normal.lane_goal is True and normal.reference.every_road_user is False
    plain = RecordedMarginEpisode(raw, kind="lane_change")
    assert plain.lane_goal is False and plain.reference.every_road_user is False


def test_lane_goal_needs_a_boolean_and_the_route():
    with pytest.raises(ValueError, match="lane_goal must be a boolean"):
        RecordedMarginEpisode(recording(), kind="lane_change", lane_goal="yes")
    # The lane goal reads the route on the first row: a case without one is refused here.
    with pytest.raises(ValueError, match="lane_goal needs the recording's route on its first row"):
        RecordedMarginEpisode(recording(), kind="lane_change", lane_goal=True)


@pytest.mark.parametrize(
    ("margin", "goal", "verdict"),
    [
        (True, "none", True),
        (False, "none", False),
        (None, "none", None),
        (True, True, True),
        (True, False, False),
        (True, None, None),
        (False, None, False),
        (None, True, None),
        (None, False, False),
        (False, True, False),
    ],
)
def test_an_easy_scene_passes_only_when_both_pass(margin, goal, verdict):
    second = None if goal == "none" else EvaluatorResult(passed=goal)
    assert scene_verdict(EvaluatorResult(passed=margin), second, easy=True) is verdict


@pytest.mark.parametrize(
    ("margin", "goal", "undecided", "verdict"),
    [
        (True, True, None, True),
        (True, False, None, False),
        (True, None, "no_blocking_vehicle", True),
        (False, None, "no_blocking_vehicle", False),
        (None, None, "no_blocking_vehicle", None),
        (None, False, None, False),
        # A run that ended before its window has no verdict, whatever the scene's level.
        (True, None, "run_ended", None),
        (False, None, "run_ended", False),
    ],
)
def test_a_normal_scenes_lane_goal_adds_failures_only(margin, goal, undecided, verdict):
    # Without a verdict the scene gives it (no blocking vehicle, say), the lane goal leaves margin's.
    second = EvaluatorResult(passed=goal, diagnostics={"lane_goal": {"undecided": undecided}})
    assert scene_verdict(EvaluatorResult(passed=margin), second, easy=False) is verdict
