"""MarginEvaluator on easy scenes: every road user counts, instead of the manoeuvre's roles; and what holds whatever the manoeuvre's rule."""

import math

import numpy as np
import pytest
from t4scene.taxonomy import PerceptionLabelV1

from e2e_devkit.evaluation.evaluators.margin.evaluator import MarginReference
from tests.fixtures.margin import (
    DT,
    RIGHT,
    TICKS,
    TWO_WAY,
    diag,
    ego_poses,
    evaluate,
    road_user,
    roles,
    scene,
    swerve,
)

CAR = PerceptionLabelV1.CAR


T = np.arange(TICKS) * DT


def avoidance(every_road_user, follower_gap_m=3.0, **config):
    """The swerve around a parked car, with a car following follower_gap_m behind the ego's rear bumper.

    Moving the ego's way, the follower neither stands nor comes the other way: an
    avoidance without a trailing vehicle never counts it.
    """
    parked = road_user("parked", CAR, 30.0, -2.6, yaw=math.pi)
    # The ego's rear bumper is 1 m behind its pose; the follower's box is 4.5 m long.
    follower = road_user("follower", CAR, 5.0 * T - 1.0 - follower_gap_m - 2.25, RIGHT)
    executed = scene(ego_poses(lateral=swerve), [parked, follower], map_data=TWO_WAY)
    return evaluate(executed, kind="avoidance", every_road_user=every_road_user, **config)


def test_an_easy_scene_counts_every_road_user_as_a_road_user():
    normal, easy = avoidance(False), avoidance(True)
    assert roles(normal) == {"parked": {"avoided_object"}}
    assert roles(easy) == {"parked": {"road_user"}, "follower": {"road_user"}}
    # Every line is 0 m: only a collision fails, in either mode.
    assert normal.passed is True and easy.passed is True
    assert easy.metrics["counted_road_user_count"] == 2
    # Schema 2: every result says which mode judged it.
    assert diag(easy)["every_road_user"] is True and diag(normal)["every_road_user"] is False
    assert diag(easy)["schema_version"] == diag(normal)["schema_version"] == 2


def test_passing_too_close_to_a_road_user_the_avoidance_leaves_out_fails_an_easy_scene():
    # A 0.4 m road-user line: the follower comes within it (its closest, 0.11 m, as the
    # swinging rear of the returning ego passes it), the parked car stays outside (0.475 m).
    lines = {"line_m": {"road_user": 0.4}}
    normal = avoidance(False, follower_gap_m=0.3, **lines)
    easy = avoidance(True, follower_gap_m=0.3, **lines)
    assert normal.passed is True and "follower" not in roles(normal)
    assert easy.passed is False
    (reason,) = diag(easy)["fail_reasons"]
    assert reason.startswith("distance 0.11 m < 0.40 m to follower (vehicle, road_user)")


def test_an_easy_scene_counts_the_rows_in_the_start_lane_too():
    # A lane change behind a car that pulls away: 0.5 m ahead of the front bumper for 1 s,
    # then faster. A lane change counts distances only once the ego leaves its lane, when
    # the car is far ahead; an easy scene counts every row on which margin counts.
    ahead = road_user(
        "ahead", CAR, 3.0 + 0.5 + 2.25 + 5.0 * T + 5.0 * np.maximum(T - 1.0, 0.0), RIGHT
    )
    executed = scene(ego_poses(), [ahead])
    lines = {"line_m": {"road_user": 1.0}}
    normal = evaluate(executed, **lines)
    easy = evaluate(executed, every_road_user=True, **lines)
    assert normal.passed is True and diag(normal)["road_users"][0]["distance_m"] > 1.0
    assert easy.passed is False and diag(easy)["road_users"][0]["tick"] == 0
    assert diag(easy)["road_users"][0]["distance_m"] == pytest.approx(0.5)


def test_a_collision_fails_in_either_mode():
    # Contacts are judged for every road user kept, counted or not: an easy scene changes
    # which distances count, not which collisions do.
    slow = road_user("slow", CAR, 12.0 + 2.0 * T, RIGHT)  # ahead in the ego's lane, its way
    executed = scene(ego_poses(lateral=swerve), [slow], map_data=TWO_WAY)
    for every_road_user, counted in ((False, False), (True, True)):
        result = evaluate(executed, kind="avoidance", every_road_user=every_road_user)
        assert result.passed is False and result.metrics["at_fault_collision_count"] == 1
        assert diag(result)["contacts"][0]["counted"] is counted


def test_the_switch_is_a_boolean():
    with pytest.raises(ValueError, match="every_road_user must be a boolean"):
        MarginReference(kind="avoidance", recorded_poses=ego_poses(), every_road_user="yes")


def test_an_easy_scene_refuses_a_trailing_vehicle():
    # A scene that a trailing vehicle defines has a road user that interacts with the ego.
    with pytest.raises(ValueError, match="every_road_user and trailing_vehicle exclude each other"):
        MarginReference(
            kind="avoidance",
            recorded_poses=ego_poses(),
            trailing_vehicle=True,
            every_road_user=True,
        )


def test_no_rule_counts_a_road_user_off_the_map():
    # The evaluator counts a distance only on rows on which the road user's box touches a
    # road lanelet, whatever the rule: a car parked beside the road, near the ego but never
    # on a road lanelet, counts in none; the car parked in the ego's lane counts in each.
    beside = road_user("beside", CAR, 30.0, -5.5)  # its box spans y in [-6.4, -4.6]
    parked = road_user("parked", CAR, 30.0, -2.6, yaw=math.pi)
    executed = scene(ego_poses(lateral=swerve), [beside, parked], map_data=TWO_WAY)
    for kind, every_road_user in (
        ("lane_change", False),
        ("pull_out", False),
        ("avoidance", False),
        ("avoidance", True),
    ):
        result = evaluate(executed, kind=kind, every_road_user=every_road_user)
        assert set(roles(result)) == {"parked"}, (kind, every_road_user)
