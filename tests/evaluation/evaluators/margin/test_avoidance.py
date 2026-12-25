"""MarginEvaluator on a synthetic avoidance: roles read on the recorded drive, and when they count."""

import dataclasses
import math

import numpy as np
import pytest
import torch
from t4scene.taxonomy import PerceptionLabelV1

from e2e_devkit.evaluation.evaluators.margin import evaluator as evaluator_module
from e2e_devkit.evaluation.evaluators.margin.avoidance import avoidance
from e2e_devkit.evaluation.evaluators.margin.evaluator import MarginEvaluator, MarginReference
from e2e_devkit.evaluation.evaluators.margin.lanes import MarginLaneLayout
from tests.fixtures.margin import (
    DT,
    RIGHT,
    SHAPE,
    TICKS,
    TWO_WAY,
    counted,
    diag,
    ego_poses,
    evaluate,
    road_user,
    roles,
    scene,
    swerve,
    three_lane_road,
)

CAR, PEDESTRIAN = PerceptionLabelV1.CAR, PerceptionLabelV1.PEDESTRIAN
T = np.arange(TICKS) * DT


def into_the_middle_lane(right_side):
    """Ego poses on ``three_lane_road()``: leaving the right lane at 2-4 s for the middle one.

    Settled, the ego's right side is right_side m left of the middle lane's right line
    (y = 0; below 0, over it).
    """
    u = np.clip((T - 2.0) / 2.0, 0.0, 1.0)
    lateral = RIGHT + (right_side + SHAPE.width / 2 - RIGHT) * (3 * u**2 - 2 * u**3)
    return ego_poses(lateral=lambda t: lateral)


def objects(stops_s=None):
    parked = road_user("parked", CAR, 30.0, -2.6, yaw=math.pi)  # by the kerb, facing back
    # An oncoming car in the left lane, passing the ego around 4.4 s; it stops at stops_s.
    moving = T if stops_s is None else np.minimum(T, stops_s)
    oncoming = road_user("oncoming", CAR, 45.0 - 5.0 * moving, 2.6, yaw=math.pi)
    walker = road_user(
        "walker", PEDESTRIAN, 40.0 - 1.5 * T, 3.0, yaw=math.pi, length=0.5, width=0.5
    )
    follower = road_user("follower", CAR, 5.0 * T - 9.0, RIGHT)  # behind, the same way
    return [parked, oncoming, walker, follower]


def run(trailing_vehicle=False, **kwargs):
    executed = scene(ego_poses(lateral=swerve), objects(**kwargs), map_data=TWO_WAY)
    return evaluate(executed, kind="avoidance", trailing_vehicle=trailing_vehicle)


def test_roles_are_read_on_the_recorded_drive():
    result = run()
    assert result.passed is True
    assert roles(result) == {
        "parked": {"avoided_object"},
        "oncoming": {"oncoming"},
        "walker": {"oncoming_vru"},
    }
    # In a trailing-vehicle scene every other road user counts as in a lane change.
    trailing = run(trailing_vehicle=True)
    assert roles(trailing)["follower"] == {"road_user"}
    assert diag(trailing)["trailing_vehicle"] is True and diag(result)["trailing_vehicle"] is False


def test_an_oncoming_car_counts_only_while_the_ego_is_out_of_a_lane_its_way():
    records = counted(run())
    poses = ego_poses(lateral=swerve)
    tick = records["oncoming"]["tick"]
    assert 3.0 <= tick * DT <= 7.0
    assert poses[tick, 1] > -1.0  # the ego is across the lane line or in the oncoming lane


def test_an_oncoming_car_that_stands_is_held_to_the_avoided_objects_line():
    # Moving for 6 s, it is oncoming (median speed); standing after that, the avoided object's line.
    assert roles(run(stops_s=6.0))["oncoming"] == {"oncoming", "avoided_object"}


@pytest.mark.gpu
def test_cuda_gives_the_cpu_roles():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    poses = ego_poses(lateral=swerve)
    # The swerve's road users, and a car seen alone on row 35 (no fitted speed) in a 50-row window.
    rows = np.r_[0:29, 35, 41:TICKS]
    lone = road_user("car", CAR, 45.0 - 5.0 * T[rows], 5.25, yaw=math.pi, ticks=rows)
    lone_row = scene(into_the_middle_lane(0.1), [lone], map_data=three_lane_road())
    for executed, window in ((scene(poses, objects(), map_data=TWO_WAY), None), (lone_row, 50)):
        cpu, gpu = (
            evaluate(executed, kind="avoidance", window_rows=window, device=device)
            for device in ("cpu", "cuda")
        )
        assert diag(cpu)["road_users"] == diag(gpu)["road_users"] and cpu.passed == gpu.passed


def test_no_eligible_road_users_pass_without_empty_speed_quantile():
    result = evaluate(scene(ego_poses()), kind="avoidance")
    assert result.passed is True
    assert result.metrics["counted_road_user_count"] == 0
    assert result.metrics["at_fault_collision_count"] == 0


@pytest.mark.parametrize("right_side", [0.025, -0.025])
def test_an_oncoming_vehicle_does_not_count_while_the_ego_is_in_another_lane_its_way(right_side):
    # Three lanes: right and middle run +x, the left one -x. The ego leaves the right lane at
    # 2-4 s to pass a car parked in it, and settles in the middle lane while an oncoming car
    # passes in the left lane (about 5.5 s, 2.4 m off). Settled 2.5 cm inside the middle lane or
    # 2.5 cm over its line (within lane_tolerance_m), the ego is in a lane running its way.
    poses = into_the_middle_lane(right_side)
    parked = road_user("parked", CAR, 35.0, RIGHT)
    oncoming = road_user("oncoming", CAR, 60.0 - 5.0 * T, 5.25, yaw=math.pi)
    executed = scene(poses, [parked, oncoming], map_data=three_lane_road())
    result = evaluate(executed, kind="avoidance", line_m={"oncoming": 2.5})
    records = counted(result)
    assert result.passed is True
    # The oncoming car counts only while the ego crosses the line (before 4 s), far away
    # then; settled, the ego is in a lane running its way when the car passes 2.4 m off.
    assert records["oncoming"]["tick"] < 40 and records["oncoming"]["distance_m"] > 10.0
    # The parked car still counts there, as an avoided object, closest while it is passed.
    assert records["parked"]["role"] == "avoided_object"
    assert records["parked"]["tick"] >= 40 and records["parked"]["distance_m"] < 1.0


def test_a_trailing_vehicle_is_for_avoidance_only():
    with pytest.raises(ValueError, match="trailing_vehicle"):
        MarginReference(kind="lane_change", recorded_poses=ego_poses(), trailing_vehicle=True)


def test_a_stopped_oncoming_vehicle_keeps_the_oncoming_rows():
    # The ego leaves the right lane at 2-4 s and settles in the middle lane (0.1 m inside it).
    # In the left (-x) lane, a car stands at x = 30 m while the ego passes it (about 5 s).
    poses = into_the_middle_lane(0.1)

    def judged(x):
        car = road_user("car", CAR, x, 5.25, yaw=math.pi)
        return evaluate(scene(poses, [car], map_data=three_lane_road()), kind="avoidance")

    # Oncoming at 5 m/s, then standing from 6 s: held to the avoided object's line on its
    # standing rows, but only on the oncoming rows, so it counts while the ego crosses.
    stopped = judged(60.0 - 5.0 * np.minimum(T, 6.0))
    assert roles(stopped) == {"car": {"oncoming"}} and counted(stopped)["car"]["tick"] < 40
    # Standing all along: an avoided object, which counts while the ego passes it.
    parked = judged(30.0)
    assert roles(parked) == {"car": {"avoided_object"}}
    assert counted(parked)["car"]["tick"] >= 40 and counted(parked)["car"]["distance_m"] < 3.0


def test_a_road_user_that_counts_in_two_roles_has_a_record_for_each():
    # While the ego moves into the middle lane, an oncoming car in the left lane at 5 m/s stands
    # from 3 s to 4 s. Its rows with a fitted speed below standing_mps (3.3-3.7 s: the fit spans
    # 0.5 s each way) are held to the avoided object's line, the others to the oncoming line, so
    # it has two records and is one counted road user.
    driven = np.minimum(T, 3.0) + np.maximum(T - 4.0, 0.0)
    car = road_user("car", CAR, 45.0 - 5.0 * driven, 5.25, yaw=math.pi)
    executed = scene(into_the_middle_lane(0.1), [car], map_data=three_lane_road())
    records = diag(evaluate(executed, kind="avoidance"))["road_users"]
    assert [(r["track_id"], r["role"], r["tick"]) for r in records] == [
        ("car", "avoided_object", 37),
        ("car", "oncoming", 38),
    ]
    assert [r["distance_m"] for r in records] == pytest.approx([6.78, 6.24], abs=0.01)
    # Each record is judged against its own role's line, and each one below it is a failure.
    for lines, failures in (
        ({"avoided_object": 7.0}, 1),
        ({"avoided_object": 7.0, "oncoming": 7.0}, 2),
    ):
        result = evaluate(executed, kind="avoidance", line_m=lines)
        assert result.metrics["margin_failure_count"] == failures
        assert len(diag(result)["fail_reasons"]) == failures
        assert result.metrics["counted_road_user_count"] == 1
        assert result.metrics["min_distance_m"] == pytest.approx(6.24, abs=0.01)
        assert MarginEvaluator().aggregate([result])["failures"] == {"collision": 0, "margin": 1}


def test_a_row_without_a_fitted_speed_does_not_stand():
    # While the ego moves into the middle lane, an oncoming car drives at 5 m/s in the left lane
    # all along. Seen on rows 0-28, 35 and 41-90 only, it has no fitted speed on row 35 (no other
    # row within 0.5 s): an unknown speed there, not a standstill, so row 35 stays an oncoming
    # row and is not held to the avoided object's line (30 m here, so that the role shows).
    rows = np.r_[0:29, 35, 41:TICKS]
    car = road_user("car", CAR, 45.0 - 5.0 * T[rows], 5.25, yaw=math.pi, ticks=rows)
    executed = scene(into_the_middle_lane(0.1), [car], map_data=three_lane_road())
    result = evaluate(executed, kind="avoidance", line_m={"avoided_object": 30.0})
    records = diag(result)["road_users"]
    assert [(r["role"], r["tick"]) for r in records] == [("oncoming", 35)]
    assert records[0]["distance_m"] == pytest.approx(5.51, abs=0.01) and result.passed is True


def test_a_vehicle_without_any_fitted_speed_neither_stands_nor_moves():
    # A car parked in the right lane, facing back, is seen only every 0.6 s while the ego moves
    # into the middle lane: no row has a fitted speed, so it is neither an avoided object nor
    # oncoming, and counts as the other road users do (as a road user with a trailing vehicle).
    rows = np.arange(0, TICKS, 6)
    car = road_user("car", CAR, 35.0, RIGHT, yaw=math.pi, ticks=rows)
    executed = scene(into_the_middle_lane(0.1), [car], map_data=three_lane_road())
    assert diag(evaluate(executed, kind="avoidance"))["road_users"] == []
    trailed = evaluate(executed, kind="avoidance", trailing_vehicle=True)
    assert [r["role"] for r in diag(trailed)["road_users"]] == ["road_user"]


def test_the_roles_are_read_on_the_window_rows():
    # The window is the first 5 s of a 9 s recorded drive. While the ego moves into the middle
    # lane, an oncoming car in the left lane drives at 5 m/s and stands from 4 s on. Over the
    # window's rows it is oncoming: standing for the 4.1 s after the window does not make it an
    # avoided object, so the complete run judges the same distance as a run that ended at 6 s.
    poses, x = into_the_middle_lane(0.1), 45.0 - 5.0 * np.minimum(T, 4.0)
    judged = {}
    for rows in (TICKS, 60):
        car = road_user("car", CAR, x[:rows], 5.25, yaw=math.pi, ticks=np.arange(rows))
        executed = scene(poses[:rows], [car], map_data=three_lane_road())
        result = evaluate(executed, recorded=poses, kind="avoidance", window_rows=50)
        assert (diag(result)["executed_rows"], diag(result)["recorded_rows"]) == (rows, TICKS)
        judged[rows] = [(r["role"], r["tick"], r["distance_m"]) for r in diag(result)["road_users"]]
    assert judged[TICKS] == judged[60] == [("oncoming", 38, pytest.approx(2.74, abs=0.01))]


def test_same_way_is_measured_only_for_a_rule_that_reads_it(monkeypatch):
    calls, measure = [], MarginLaneLayout.same_way

    def watched(self, *args, **kwargs):
        calls.append(1)
        return measure(self, *args, **kwargs)

    monkeypatch.setattr(MarginLaneLayout, "same_way", watched)
    evaluate(scene(ego_poses()))  # a lane change does not read it
    assert calls == []
    episodes = []

    def kept(episode):
        episodes.append(episode)
        return avoidance(episode)

    monkeypatch.setitem(evaluator_module.MANOEUVRES, "avoidance", kept)
    run()
    evaluate(scene(ego_poses()), kind="avoidance")  # no road users
    assert calls == [1, 1] and all(episode.same_way is not None for episode in episodes)
    for episode in episodes:  # with road users and without
        with pytest.raises(ValueError, match="same_way"):
            avoidance(dataclasses.replace(episode, same_way=None))


def test_the_median_speed_of_an_even_number_of_rows_is_between_the_middle_two():
    # 40 rows at 0.2 m/s and 40 at 2.0 m/s, with a gap between them so that no speed is fitted
    # across it: the median is 1.1 m/s, not under standing_mps (1 m/s), so the car is moving.
    rows = np.r_[0:40, 50:90]
    x = np.where(rows < 45, 30.0 + 0.2 * T[rows], 30.0 + 2.0 * (T[rows] - 4.5))
    car = road_user("car", CAR, x, RIGHT, ticks=rows)
    executed = scene(ego_poses(lateral=swerve), [car], map_data=TWO_WAY)
    result = evaluate(executed, kind="avoidance", trailing_vehicle=True)
    assert roles(result) == {"car": {"road_user"}}
