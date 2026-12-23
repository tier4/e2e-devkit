"""A yielding scene prepared once on its recording: picked targets, one alias map, stored runs scored."""

from dataclasses import replace

import numpy as np
import pytest
from t4scene import SceneMetadata
from t4scene.taxonomy import PerceptionLabelV1

from e2e_devkit.evaluation.closed_loop.yielding import RecordedYieldEpisode
from e2e_devkit.evaluation.contacts.track_pieces import StitchRules
from e2e_devkit.evaluation.evaluators.yield_crossing.evaluator import YieldCrossingEvaluator
from e2e_devkit.evaluation.evaluators.yield_crossing.targets import TargetRules
from tests.evaluation.evaluators.yield_crossing.scenes import (
    DT,
    TICKS,
    crossing,
    driving,
    scene,
    waiting,
)

CAR, PED = PerceptionLabelV1.CAR, PerceptionLabelV1.PEDESTRIAN


def evaluate(episode, runs, config=None):
    """Each named run joined to the episode and scored by one YieldCrossingEvaluator."""
    evaluator = YieldCrossingEvaluator(config)
    return {
        name: evaluator.evaluate_episode(episode.join(run).inputs) for name, run in runs.items()
    }


def car_across(track_id, x, at_s, speed=8.0):
    """A car crossing y = 0 at x upwards at at_s seconds, seen within 30 m of there."""
    rows = np.arange(TICKS)
    ticks = rows[np.abs(rows * DT - at_s) * speed <= 30.0]
    return crossing(track_id, CAR, ticks, x, -speed * at_s, speed, 4.5, 1.8)


def recording():
    """The human waits for a car that crosses at 7 s, then drives on."""
    return scene(waiting(), [car_across("car", 10.0, 7.0)])


def eager_run():
    """A model's run of the recording that drives on without waiting: the same car, another ego."""
    return scene(driving(), [car_across("car", 10.0, 7.0)])


def test_targets_are_picked_on_the_recording_and_shared_by_executions():
    recorded = recording()
    episode = RecordedYieldEpisode(recorded, kind="vehicle_yield", crosswalks=[])
    assert episode.pick.target_track_ids == ("car",) and episode.pick.final_track_id == "car"
    assert episode.reference.target_track_ids == ("car",)
    np.testing.assert_array_equal(episode.reference.recorded_path_xy, recorded.ego.poses[:, :2])
    # The human's own drive waits for the car; a model that drives on without waiting
    # enters the shared spot just before the car: the same targets judge both.
    results = evaluate(episode, {"human": recorded, "eager": eager_run()})
    assert results["human"].passed is True
    assert results["eager"].passed is False
    for result in results.values():
        targets = result.diagnostics["yield_crossing"]["targets"]
        assert [target["track_id"] for target in targets] == ["car"]


def test_short_gaps_and_target_joins_share_one_alias_map():
    # A pedestrian crosses in front of the driving human: seen 0.8 s, lost 1.5 s, then
    # seen again as two pieces 0.2 s apart. The data layer stitches q into p; the
    # picker joins p (and with it q) into its target t.
    pieces = [
        crossing("t", PED, range(30, 38), 10.0, -3.5, 1.0, 0.45, 0.45),
        crossing("p", PED, range(53, 71), 10.0, -3.5, 1.0, 0.45, 0.45),
        crossing("q", PED, range(73, 91), 10.0, -3.5, 1.0, 0.45, 0.45),
    ]
    recorded = scene(driving(), pieces)
    episode = RecordedYieldEpisode(recorded, kind="pedestrian_yield", crosswalks=[])
    assert episode.pick.target_track_ids == ("t",)
    assert dict(episode.pick.track_aliases) == {"p": "t"}
    assert episode.aliases == {"q": "t", "p": "t"}
    joined = episode.join(recorded).inputs.executed_scene
    assert set(joined.annotations.values.boxes.track_ids) == {"t"}
    assert set(recorded.annotations.values.boxes.track_ids) == {"t", "p", "q"}  # not mutated


def test_a_join_says_which_switch_row_observations_it_dropped():
    # The run kept the tracker's switch frame between p and q (row 72 has both): the join
    # drops p's observation there and says so; the recording's own join dropped nothing.
    pieces = [
        crossing("t", PED, range(30, 38), 10.0, -3.5, 1.0, 0.45, 0.45),
        crossing("p", PED, range(53, 71), 10.0, -3.5, 1.0, 0.45, 0.45),
        crossing("q", PED, range(73, 91), 10.0, -3.5, 1.0, 0.45, 0.45),
    ]
    episode = RecordedYieldEpisode(scene(driving(), pieces), kind="pedestrian_yield", crosswalks=[])
    run = scene(
        driving(),
        [
            crossing("t", PED, range(30, 38), 10.0, -3.5, 1.0, 0.45, 0.45),
            crossing("p", PED, range(53, 73), 10.0, -3.5, 1.0, 0.45, 0.45),
            crossing("q", PED, range(72, 91), 10.0, -3.5, 1.0, 0.45, 0.45),
        ],
    )
    assert episode.join(run).dropped_switch_rows == (("p", 72),)
    assert episode.join(episode.recorded_scene).dropped_switch_rows == ()


def test_one_set_of_stitch_rules_tests_the_short_gaps_and_the_target_joins():
    # The later pieces p and q are wider than the first piece t: the default
    # same-road-user tests take all three for one pedestrian, stricter widths take p
    # and q for another one. Given rules decide the short gap (q -> p) and the
    # target join (p -> t) alike.
    pieces = [
        crossing("t", PED, range(30, 38), 10.0, -3.5, 1.0, 0.45, 0.45),
        crossing("p", PED, range(53, 71), 10.0, -3.5, 1.0, 0.45, 0.8),
        crossing("q", PED, range(73, 91), 10.0, -3.5, 1.0, 0.45, 0.8),
    ]
    recorded = scene(driving(), pieces)
    default = RecordedYieldEpisode(recorded, kind="pedestrian_yield", crosswalks=[])
    assert default.aliases == {"q": "t", "p": "t"}
    strict = StitchRules(width_m=0.1)
    given = RecordedYieldEpisode(
        recorded, kind="pedestrian_yield", crosswalks=[], stitch_rules=strict
    )
    assert given.aliases == {"q": "p"}
    # The same rules given inside the picker's thresholds decide both the same way.
    inside = RecordedYieldEpisode(
        recorded, kind="pedestrian_yield", crosswalks=[], target_rules=TargetRules(stitch=strict)
    )
    assert inside.aliases == given.aliases
    with pytest.raises(ValueError, match="stitch_rules and target_rules.stitch"):
        RecordedYieldEpisode(
            recorded,
            kind="pedestrian_yield",
            crosswalks=[],
            stitch_rules=strict,
            target_rules=TargetRules(),
        )
    with pytest.raises(ValueError, match="stitch_rules must be StitchRules"):
        RecordedYieldEpisode(
            recorded, kind="pedestrian_yield", crosswalks=[], stitch_rules=TargetRules()
        )


def test_the_window_bounds_the_reference_path():
    recorded = recording()
    episode = RecordedYieldEpisode(recorded, kind="vehicle_yield", window_rows=90, crosswalks=[])
    assert episode.reference.recorded_path_xy.shape == (90, 2)
    for rows in (1, TICKS + 1, 2.5):
        with pytest.raises(ValueError, match="window_rows"):
            RecordedYieldEpisode(recorded, kind="vehicle_yield", window_rows=rows, crosswalks=[])
    with pytest.raises(ValueError, match="kind"):
        RecordedYieldEpisode(recorded, kind="lane_change", crosswalks=[])


def test_ignored_road_users_are_neither_picked_nor_judged():
    recorded = scene(waiting(), [car_across("car", 10.0, 7.0), car_across("ghost", 10.0, 7.5)])
    picked = RecordedYieldEpisode(recorded, kind="vehicle_yield", crosswalks=[])
    assert picked.pick.final_track_id == "ghost"
    ignored = RecordedYieldEpisode(
        recorded, kind="vehicle_yield", crosswalks=[], ignored_track_ids=["ghost"]
    )
    assert ignored.pick.final_track_id == "car" and "ghost" not in ignored.pick.reasons
    assert ignored.reference.ignored_track_ids == ("ghost",)


def test_executions_are_checked_against_the_recording():
    recorded = recording()
    episode = RecordedYieldEpisode(recorded, kind="vehicle_yield", crosswalks=[])
    other = replace(recorded, scene_metadata=SceneMetadata("another"))
    with pytest.raises(ValueError, match="same recorded Scene"):
        episode.join(other)
    shifted = replace(recorded, timestamps_ns=recorded.timestamps_ns + 1)
    with pytest.raises(ValueError, match="prefix"):
        episode.join(shifted)
    references = {"yield_crossing": episode.reference}
    with pytest.raises(ValueError, match="already contain a yield reference"):
        episode.join(recorded, references=references)
    kept = episode.join(recorded, references={"other": 1}).inputs
    assert set(kept.references) == {"other", "yield_crossing"}
