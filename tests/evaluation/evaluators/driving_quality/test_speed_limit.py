"""Speeding over a drive, scored as nuPlan's speed-limit compliance."""

import numpy as np
import pytest
from lanelet2.core import Lanelet, LaneletMap, LineString3d, Point3d
from t4scene.data.map import MapData

from e2e_devkit.evaluation.base.episode_evaluator import EpisodeEvaluatorInput
from e2e_devkit.evaluation.evaluators.driving_quality.speed_limit import (
    SpeedLimitEvaluator,
)
from tests.fixtures.margin import DT, LEFT, RIGHT, TICKS, ego_poses, scene

KMH = 1 / 3.6


def posted_road(junction=False, untagged=False):
    """The fixture's two +x lanes, the right one (y in [-3.5, 0]) posted 40 km/h, the left one 60.

    junction: a 60 km/h lanelet over the right lane for x in [40, 60], as overlapping junction
    lanelets do. untagged: the right lane without a ``speed_limit``.
    """
    ids = iter(range(1, 1000))
    native = LaneletMap()

    def lane(start, end, left_y, right_y, limit):
        bounds = [
            LineString3d(
                next(ids), [Point3d(next(ids), start, y, 0), Point3d(next(ids), end, y, 0)]
            )
            for y in (left_y, right_y)
        ]
        lanelet = Lanelet(next(ids), *bounds)
        lanelet.attributes["subtype"] = "road"
        if limit is not None:
            lanelet.attributes["speed_limit"] = limit
        native.add(lanelet)
        return lanelet.id

    right = lane(-100.0, 300.0, 0.0, -3.5, None if untagged else "40")
    left = lane(-100.0, 300.0, 3.5, 0.0, "60")
    if junction:
        lane(40.0, 60.0, 0.0, -3.5, "60")
    data = MapData(
        lanelet_map=native, global_origin_3d=np.eye(4), scope="full", has_elevation=False
    )
    return data, right, left


def evaluate(executed, **config):
    return SpeedLimitEvaluator(**config).evaluate_episode(
        EpisodeEvaluatorInput(executed_scene=executed)
    )


def driving(speed, y, map_data):
    return scene(ego_poses(speed, lateral=lambda t: np.full_like(t, y)), map_data=map_data)


def test_under_the_limit_scores_one():
    result = evaluate(driving(10.0, RIGHT, posted_road()[0]))
    assert result.metrics == {"max_overspeed_mps": 0.0, "overspeed_s": 0.0, "score": 1.0}
    diagnostics = result.diagnostics["speed_limit"]
    assert (diagnostics["tick"], diagnostics["limit_mps"]) == (None, None)
    assert diagnostics["score_so_far"] == [1.0] * TICKS


def test_speeding_all_drive_loses_its_overspeed_over_the_threshold_times_the_duration():
    result = evaluate(driving(12.5, RIGHT, posted_road()[0]))
    over = 12.5 - 40 * KMH
    loss = over * TICKS * DT / (2.23 * (TICKS - 1) * DT)
    assert result.metrics == pytest.approx(
        {"max_overspeed_mps": over, "overspeed_s": TICKS * DT, "score": 1.0 - loss}
    )
    assert result.diagnostics["speed_limit"]["limit_mps"] == pytest.approx(40 * KMH)


def test_each_lane_has_its_own_limit():
    result = evaluate(driving(12.5, LEFT, posted_road()[0]))
    assert result.metrics["score"] == 1.0


def test_overlapping_lanes_give_the_most_lenient_limit():
    # The box centre, 1 m ahead of the pose, is inside the junction lanelet on rows 32 to 47.
    result = evaluate(driving(12.5, RIGHT, posted_road(junction=True)[0]))
    assert result.metrics["overspeed_s"] == pytest.approx((TICKS - 16) * DT)


def test_off_every_lane_there_is_no_limit():
    result = evaluate(driving(30.0, 50.0, posted_road()[0]))
    assert result.metrics == {"max_overspeed_mps": 0.0, "overspeed_s": 0.0, "score": 1.0}


def test_a_lane_without_a_posted_limit_is_refused():
    with pytest.raises(ValueError, match="no speed_limit"):
        evaluate(driving(10.0, RIGHT, posted_road(untagged=True)[0]))


def test_the_series_give_the_drive_row_by_row():
    result = evaluate(driving(12.5, RIGHT, posted_road()[0]))
    series = result.diagnostics["speed_limit"]
    assert series["time_s"] == pytest.approx((np.arange(TICKS) * DT).tolist())
    assert series["overspeed_mps"] == pytest.approx([12.5 - 40 * KMH] * TICKS)
    assert series["score_so_far"][-1] == pytest.approx(result.metrics["score"])


def test_off_every_lane_a_row_has_no_limit():
    result = evaluate(driving(30.0, 50.0, posted_road()[0]))
    assert result.diagnostics["speed_limit"]["lane_limit_mps"] == [None] * TICKS
