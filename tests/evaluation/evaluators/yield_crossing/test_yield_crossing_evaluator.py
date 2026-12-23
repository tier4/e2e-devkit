"""YieldCrossingEvaluator on synthetic executed Scenes: PET, entry gap, at-fault contacts and route."""

import copy
import math
import pickle

import numpy as np
import pytest
import torch
from t4scene.taxonomy import PerceptionLabelV1

from e2e_devkit.evaluation.base.episode_evaluator import EpisodeEvaluatorInput
from e2e_devkit.evaluation.contacts.track_pieces import merge_scene_tracks
from e2e_devkit.evaluation.evaluators.yield_crossing import evaluator as evaluator_module
from e2e_devkit.evaluation.evaluators.yield_crossing.evaluator import (
    YieldCrossingConfig,
    YieldCrossingEvaluator,
    YieldCrossingReference,
)
from tests.fixtures.executed_scenes import DT, LANE_Y, TICKS, executed, road_user


def crossing_pedestrian(track_id="ped", y0=-4.05):
    """A pedestrian crossing the ego's lane along +y at x = 10 m, 1 m/s."""
    t = np.arange(TICKS)
    return road_user(
        track_id, PerceptionLabelV1.PEDESTRIAN, 10.0, LANE_Y + y0 + t * DT, math.pi / 2, 0.45, 0.45
    )


def evaluate(scene, targets=(), path=None, ignored=(), **config):
    path = np.array([[-40.0, LANE_Y], [60.0, LANE_Y]]) if path is None else path
    reference = YieldCrossingReference(
        target_track_ids=targets,
        recorded_path_xy=path,
        ignored_track_ids=ignored,
    )
    return YieldCrossingEvaluator(**config).evaluate_episode(
        EpisodeEvaluatorInput(
            executed_scene=scene,
            references={"yield_crossing": reference},
        )
    )


def target(result, track_id):
    return next(
        t for t in result.diagnostics["yield_crossing"]["targets"] if t["track_id"] == track_id
    )


def test_pedestrian_first_with_a_short_pet_fails():
    result = evaluate(executed(objects=[crossing_pedestrian()]), targets=["ped"])
    assert result.passed is False
    assert result.metrics["success_rate_percent"] == 0.0
    assert result.metrics["pet_failure_count"] == 1
    assert result.metrics["min_pet_s"] == pytest.approx(1.0)
    record = target(result, "ped")
    assert (record["type"], record["order"], record["measure"]) == (
        "pedestrian",
        "road_user_first",
        "pet",
    )
    assert (record["exit_tick"], record["entry_tick"]) == (52, 62)
    assert record["line_s"] == 1.3 and record["passed"] is False
    assert result.diagnostics["yield_crossing"]["fail_reasons"] == [
        "PET 1.0 s < 1.3 s: ped (pedestrian) went first"
    ]
    assert result.events == {"at_fault_collision": False, "left_route": False}


def test_pedestrian_crossing_a_second_earlier_passes_and_lines_are_configurable():
    early = executed(objects=[crossing_pedestrian(y0=-3.05)])
    result = evaluate(early, targets=["ped"])
    assert result.passed is True
    assert result.metrics["min_pet_s"] == pytest.approx(2.0)
    lenient = evaluate(
        executed(objects=[crossing_pedestrian()]),
        targets=["ped"],
        pet_line_s={"pedestrian": 1.0, "bicycle": 1.2, "vehicle": 1.0},
    )
    assert lenient.passed is True


def test_only_targets_are_judged_on_pet():
    result = evaluate(executed(objects=[crossing_pedestrian()]), targets=[])
    assert result.passed is True and result.metrics["judged_target_count"] == 0


def test_ego_first_is_judged_on_the_entry_gap():
    t = np.arange(TICKS)
    bicycle = road_user(
        "bike",
        PerceptionLabelV1.BICYCLE,
        10.0,
        LANE_Y - 20.0 + 4.0 * t * DT,
        math.pi / 2,
        1.8,
        0.45,
    )
    result = evaluate(executed(front0=0.45, objects=[bicycle]), targets=["bike"])
    record = target(result, "bike")
    assert (record["order"], record["measure"]) == ("ego_first", "entry_gap")
    assert record["value_s"] == pytest.approx(2.7) and record["passed"] is True
    assert result.passed is True and result.metrics["min_entry_gap_s"] == pytest.approx(2.7)
    strict = evaluate(
        executed(front0=0.45, objects=[bicycle]), targets=["bike"], entry_gap_line_s=3.0
    )
    assert strict.passed is False and strict.metrics["entry_gap_failure_count"] == 1


def test_hitting_a_stopped_car_fails_even_when_it_is_not_a_target():
    parked = road_user("parked", PerceptionLabelV1.CAR, 30.0, LANE_Y, 0.0, 4.5, 1.8)
    result = evaluate(executed(front0=0.0, objects=[parked]))
    assert result.passed is False
    assert result.events["at_fault_collision"] is True
    assert result.metrics["at_fault_collision_count"] == 1
    (contact,) = result.diagnostics["yield_crossing"]["contacts"]
    assert contact["kind"] == "road user stopped" and contact["target"] is False
    ignored = evaluate(executed(front0=0.0, objects=[parked]), ignored=["parked"])
    assert ignored.passed is True and ignored.diagnostics["yield_crossing"]["contacts"] == []


def test_a_car_driving_into_the_rear_does_not_fail():
    t = np.arange(TICKS)
    follower = road_user(
        "follower", PerceptionLabelV1.CAR, -25.0 + 8.0 * t * DT, LANE_Y, 0.0, 4.5, 1.8
    )
    result = evaluate(executed(front0=0.0, objects=[follower]))
    (contact,) = result.diagnostics["yield_crossing"]["contacts"]
    assert (contact["kind"], contact["at_fault"]) == ("from behind", False)
    assert result.passed is True


def test_short_tracks_never_count():
    parked = road_user(
        "blip", PerceptionLabelV1.CAR, 30.0, LANE_Y, 0.0, 4.5, 1.8, ticks=range(50, 59)
    )
    pedestrian = crossing_pedestrian()
    seen_briefly = (
        *pedestrian[:2],
        pedestrian[2][:5],
        *(v[:5] for v in pedestrian[3:6]),
        *pedestrian[6:],
    )
    result = evaluate(executed(front0=0.0, objects=[parked, seen_briefly]), targets=["ped", "gone"])
    assert result.passed is True
    assert result.diagnostics["yield_crossing"]["contacts"] == []
    assert target(result, "ped")["unjudged"] == "observed for less than 1.0 s"
    assert target(result, "gone")["unjudged"] == "not observed in the episode"


def test_yield_evaluator_sees_tracks_joined_in_the_data_layer():
    # A stopped car seen as two 0.8 s pieces, each alone too short to count. The
    # ego's front reaches its rear (27.75 m) at tick 56, while the first is seen.
    pieces = [
        road_user(name, PerceptionLabelV1.CAR, 30.0, LANE_Y, 0.0, 4.5, 1.8, ticks=ticks)
        for name, ticks in (("a", range(50, 58)), ("b", range(58, 66)))
    ]
    scene = executed(front0=0.0, objects=pieces)
    assert evaluate(scene).passed is True
    processed = merge_scene_tracks(scene, {"b": "a"})
    merged = evaluate(processed)
    assert merged.passed is False
    (contact,) = merged.diagnostics["yield_crossing"]["contacts"]
    assert (contact["track_id"], contact["tick"]) == ("a", 56)
    # A target is named after the renaming.
    named = evaluate(merge_scene_tracks(scene, {"a": "car", "b": "car"}), targets=["car"])
    assert target(named, "car")["unjudged"] != "not observed in the episode"


def test_the_reference_remains_picklable_without_private_track_aliases():
    path = np.array([[-40.0, LANE_Y], [60.0, LANE_Y]])
    reference = YieldCrossingReference(target_track_ids=("a",), recorded_path_xy=path)
    for clone in (pickle.loads(pickle.dumps(reference)), copy.deepcopy(reference)):
        assert clone.target_track_ids == ("a",)
        np.testing.assert_array_equal(clone.recorded_path_xy, path)
    with pytest.raises(TypeError, match="track_aliases"):
        YieldCrossingReference(target_track_ids=(), recorded_path_xy=path, track_aliases={"b": "a"})


def test_leaving_the_recorded_route_fails_but_only_alongside_it():
    elsewhere = np.array([[-40.0, LANE_Y + 6.0], [60.0, LANE_Y + 6.0]])
    result = evaluate(executed(front0=0.0), path=elsewhere)
    assert result.passed is False and result.events["left_route"] is True
    assert result.diagnostics["yield_crossing"]["route"]["left_tick"] == 0
    assert result.metrics["max_route_deviation_m"] == pytest.approx(6.0)
    # Going straight where the human turned leaves the route ...
    turned = np.array([[-40.0, LANE_Y], [10.0, LANE_Y], [10.0, LANE_Y + 30.0]])
    assert evaluate(executed(front0=0.0), path=turned).events["left_route"] is True
    # ... but past the end of the recorded drive the ego is no longer checked.
    short = np.array([[-40.0, LANE_Y], [0.0, LANE_Y]])
    assert evaluate(executed(front0=0.0), path=short).passed is True


def test_aggregate_counts_episodes_and_failure_reasons():
    evaluator = YieldCrossingEvaluator()
    failed = evaluate(executed(objects=[crossing_pedestrian()]), targets=["ped"])
    passed = evaluate(executed(objects=[crossing_pedestrian(y0=-3.05)]), targets=["ped"])
    assert evaluator.aggregate([failed, passed]) == {
        "num_episodes": 2,
        "num_passed": 1,
        "success_rate_percent": 50.0,
        "failures": {"pet": 1, "entry_gap": 0, "collision": 0, "route": 0},
    }
    assert evaluator.aggregate([])["success_rate_percent"] is None


def test_requirements_and_invalid_inputs():
    evaluator = YieldCrossingEvaluator()
    required = evaluator.episode_requirements
    assert required.executed_scene.fields == {"ego", "annotations", "map"}
    assert required.reference_keys == {"yield_crossing"}
    scene = executed()
    with pytest.raises(ValueError, match="YieldCrossingReference"):
        evaluator.evaluate_episode(EpisodeEvaluatorInput(executed_scene=scene))
    with pytest.raises(ValueError, match="executed Scene"):
        evaluator.evaluate_episode(EpisodeEvaluatorInput())
    scene.timestamps_ns[5:] += 50_000_000
    with pytest.raises(ValueError, match="equally spaced"):
        evaluate(scene)
    with pytest.raises(ValueError, match="recorded_path_xy"):
        YieldCrossingReference(target_track_ids=(), recorded_path_xy=np.zeros((1, 2)))
    with pytest.raises(ValueError, match="device"):
        YieldCrossingConfig(device="tpu")
    assert YieldCrossingConfig().device == "cpu"
    with pytest.raises(ValueError):
        YieldCrossingEvaluator(YieldCrossingConfig(), min_track_s=2.0)


def test_config_hashes_and_refuses_lines_that_are_not_a_mapping():
    reordered = YieldCrossingConfig(pet_line_s={"vehicle": 1.0, "bicycle": 1.2, "pedestrian": 1.3})
    assert reordered == YieldCrossingConfig() and hash(reordered) == hash(YieldCrossingConfig())
    others = {
        YieldCrossingConfig(entry_gap_line_s=3.0),
        YieldCrossingConfig(pet_line_s={"vehicle": 2.0}),
    }
    assert len({YieldCrossingConfig(), *others}) == 3
    for lines in (None, [1.0], "vehicle"):
        with pytest.raises(ValueError, match="pet_line_s must map"):
            YieldCrossingConfig(pet_line_s=lines)


def test_builds_by_name_and_open_loop_tools_refuse_it():
    from e2e_devkit.evaluation.evaluators.builders import build_evaluators
    from e2e_devkit.evaluation.runtime.construction import planning_requirements

    built = build_evaluators({"yield": {"type": "yield_crossing", "entry_gap_line_s": 3.0}})[
        "yield"
    ]
    assert isinstance(built, YieldCrossingEvaluator) and built.config.entry_gap_line_s == 3.0
    with pytest.raises(ValueError, match="open loop"):
        planning_requirements(built)


def test_a_car_drifting_into_the_ego_side_is_its_fault_only_when_the_ego_straddles():
    # A car alongside in the left lane at the ego's speed drifts right at 0.3 m/s,
    # its front short of the ego's front bumper: a side contact, never "stopped".
    def drifting(lateral):
        t = np.arange(TICKS) * DT
        x = -21.05 - 2.5 + 5.0 * t  # 0.5 m behind the ego's box centre
        y = 1.75 - 0.3 * t
        car = road_user("car", PerceptionLabelV1.CAR, x, y, 0.0, 4.5, 1.8)
        return evaluate(executed(objects=[car], lateral=lateral))

    in_lane = drifting(0.0)
    contact = in_lane.diagnostics["yield_crossing"]["contacts"][0]
    assert in_lane.passed is True
    assert (contact["kind"], contact["at_fault"]) == ("side, in its lane", False)
    straddling = drifting(1.0)
    assert straddling.passed is False and straddling.events["at_fault_collision"] is True
    assert "side, straddling lanes" in straddling.diagnostics["yield_crossing"]["fail_reasons"][0]


def test_a_car_from_behind_that_cuts_into_the_straddling_ego_is_not_its_fault():
    # The ego straddles the lanes. A car closes in from behind-left heading 34 deg
    # off the ego's heading; its front-right corner touches the ego's left side at
    # 4 s, its centre 2 m behind the pose (1 m behind the rear bumper) and 124 deg
    # off the ego's heading: NAVSIM calls it a side contact, the rear exception
    # (``contacts.contact.from_behind``) excuses it.
    t = np.arange(TICKS) * DT
    pose_x = -21.05 - 3.0 + 5.0 * t
    heading = -0.6
    back = (4.0 - t) * 2.0
    x = pose_x - 2.0 - back * math.cos(heading)
    y = LANE_Y + 1.0 + 2.988 - back * math.sin(heading)
    car = road_user("car", PerceptionLabelV1.CAR, x, y, heading, 4.5, 1.8)
    result = evaluate(executed(objects=[car], lateral=1.0))
    contact = result.diagnostics["yield_crossing"]["contacts"][0]
    assert abs(contact["tick"] - 40) <= 1
    assert (contact["kind"], contact["at_fault"]) == ("from behind", False)
    assert result.passed is True
    strict = evaluate(executed(objects=[car], lateral=1.0), rear_heading_deg=20.0)
    assert strict.passed is False
    assert "side, straddling lanes" in strict.diagnostics["yield_crossing"]["fail_reasons"][0]


def close(got, want):
    """Equal, with floats compared to 1e-5 (the two devices round the last bits apart)."""
    if isinstance(want, dict):
        return got.keys() == want.keys() and all(close(got[key], want[key]) for key in want)
    if isinstance(want, (list, tuple)):
        return len(got) == len(want) and all(close(a, b) for a, b in zip(got, want, strict=True))
    if isinstance(want, float) and isinstance(got, float):
        return got == pytest.approx(want, abs=1e-5)
    return got == want


@pytest.mark.gpu
def test_cuda_gives_the_cpu_results(monkeypatch):
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    devices, route_check = [], evaluator_module.route_check

    def watched(ego_xy, *args, **kwargs):
        devices.append(ego_xy.device.type)
        return route_check(ego_xy, *args, **kwargs)

    monkeypatch.setattr(evaluator_module, "route_check", watched)
    t = np.arange(TICKS) * DT
    bicycle = road_user(
        "bike", PerceptionLabelV1.BICYCLE, 10.0, LANE_Y - 20.0 + 4.0 * t, math.pi / 2, 1.8, 0.45
    )
    parked = road_user("parked", PerceptionLabelV1.CAR, 30.0, LANE_Y, 0.0, 4.5, 1.8)
    drifting = road_user(
        "car", PerceptionLabelV1.CAR, -21.05 - 2.5 + 5.0 * t, 1.75 - 0.3 * t, 0.0, 4.5, 1.8
    )
    elsewhere = np.array([[-40.0, LANE_Y + 6.0], [60.0, LANE_Y + 6.0]])
    cases = [
        ({"objects": [crossing_pedestrian()]}, {"targets": ["ped"]}),  # road user first, PET
        ({"front0": 0.45, "objects": [bicycle]}, {"targets": ["bike"]}),  # ego first, entry gap
        ({"front0": 0.0, "objects": [parked]}, {}),  # a contact with a stopped car
        ({"objects": [drifting], "lateral": 1.0}, {}),  # a side contact, judged with the map
        ({"front0": 0.0}, {"path": elsewhere}),  # off the route
    ]
    for scene, options in cases:
        cpu = evaluate(executed(**scene), device="cpu", **options)
        gpu = evaluate(executed(**scene), device="cuda", **options)
        assert (gpu.passed, gpu.events) == (cpu.passed, cpu.events)
        # The diagnostics repeat the config, whose device differs by design.
        got, want = (dict(r.diagnostics["yield_crossing"], config=None) for r in (gpu, cpu))
        assert close(gpu.metrics, cpu.metrics) and close(got, want)
    assert devices == ["cpu", "cuda"] * len(cases)  # The cuda device really ran on CUDA.
    assert [evaluate(executed(**scene), **options).passed for scene, options in cases] == [
        False,
        True,
        False,
        False,
        False,
    ]
