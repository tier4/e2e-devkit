"""Standing still over a drive: which rows have a reason, and the score of those without."""

import numpy as np
import pytest
from lanelet2.core import Lanelet, LaneletMap, LineString3d, Point3d
from t4scene.data.map import MapData
from t4scene.taxonomy import PerceptionLabelV1

from e2e_devkit.evaluation.base.episode_evaluator import EpisodeEvaluatorInput
from e2e_devkit.evaluation.evaluators.driving_quality.unnecessary_stop import (
    UnnecessaryStopEvaluator,
)
from tests.fixtures.margin import DT, RIGHT, ROAD, road_user, scene

ROWS = 60
# The ego drives to x = 10 at 10 m/s, then stands.
STANDING = 49  # rows 11 to 59


def stopping_poses():
    x = np.minimum(np.arange(ROWS) * 1.0, 10.0)
    return np.column_stack([x, np.full(ROWS, RIGHT), np.zeros(ROWS)])


def evaluate(users, map_data=ROAD, **config):
    evaluator = UnnecessaryStopEvaluator(device="cpu", **config)
    return evaluator.evaluate_episode(
        EpisodeEvaluatorInput(executed_scene=scene(stopping_poses(), users, map_data=map_data))
    )


def marked_road(kind, x):
    """``ROAD``'s right lane with a stop line without a light, or a crosswalk, at `x`."""
    ids = iter(range(1, 1000))

    def line(points, **tags):
        string = LineString3d(next(ids), [Point3d(next(ids), px, py, 0) for px, py in points])
        for key, value in tags.items():
            string.attributes[key] = value
        return string

    def lanelet(left, right, subtype):
        lane = Lanelet(next(ids), line(left), line(right))
        lane.attributes["subtype"] = subtype
        return lane

    native = LaneletMap()
    native.add(lanelet([(-100, 0.0), (300, 0.0)], [(-100, -3.5), (300, -3.5)], "road"))
    if kind == "stop_line":
        native.add(line([(x, 0.0), (x, -3.5)], type="stop_line"))
    else:
        native.add(lanelet([(x, -5.0), (x, 1.5)], [(x + 3, -5.0), (x + 3, 1.5)], "crosswalk"))
    return MapData(
        lanelet_map=native, global_origin_3d=np.eye(4), scope="full", has_elevation=False
    )


def test_standing_on_an_empty_road_has_no_reason():
    result = evaluate([])

    trace = result.diagnostics["unnecessary_stop"]
    assert result.metrics["unnecessary_stops"] == 1.0
    assert result.metrics["unnecessary_stop_s"] == pytest.approx(STANDING * DT)
    assert result.metrics["score"] == pytest.approx(1.0 - STANDING / ROWS)
    assert trace["reason"][0] is None
    assert trace["reason"][-1] == "none"
    assert trace["score_so_far"][-1] == result.metrics["score"]
    assert trace["score_so_far"][10] == 1.0


def test_a_drive_that_never_stops_scores_one():
    poses = np.column_stack([np.arange(22.0), np.full(22, RIGHT), np.zeros(22)])
    evaluator = UnnecessaryStopEvaluator(device="cpu")

    result = evaluator.evaluate_episode(
        EpisodeEvaluatorInput(executed_scene=scene(poses, [], map_data=ROAD))
    )

    assert result.metrics["score"] == 1.0
    assert result.metrics["stopped_s"] == 0.0


def test_a_road_user_crossing_ahead_is_a_reason_and_a_parked_one_is_not():
    ticks = np.arange(ROWS)
    crossing = road_user(
        "walker", PerceptionLabelV1.PEDESTRIAN, 16.0, RIGHT - 4.0 + ticks * 0.12, ticks=ticks
    )
    parked = road_user("parked", PerceptionLabelV1.CAR, 18.0, RIGHT, ticks=ticks)

    waited = evaluate([crossing])
    stood = evaluate([parked])

    assert "road_user" in waited.diagnostics["unnecessary_stop"]["reason"]
    assert "walker" in waited.diagnostics["unnecessary_stop"]["track_ids"]
    assert waited.metrics["score"] > stood.metrics["score"]
    assert stood.metrics["unnecessary_stop_s"] == pytest.approx(STANDING * DT)


def test_a_stop_line_without_a_light_is_a_reason_for_a_while():
    result = evaluate([], map_data=marked_road("stop_line", 18.0), stop_line_s=1.0)

    stop = result.diagnostics["unnecessary_stop"]["stops"][0]
    assert stop["stop_line_s"] == pytest.approx(1.0)
    assert stop["unexcused_s"] == pytest.approx(STANDING * DT - 1.0)


def test_a_person_by_a_crosswalk_ahead_is_a_reason():
    ticks = np.arange(ROWS)
    # Standing beside the lane at the crosswalk, never moving.
    waiting = road_user("walker", PerceptionLabelV1.PEDESTRIAN, 19.5, 1.0, ticks=ticks)
    crossed = marked_road("crosswalk", 18.0)

    with_person = evaluate([waiting], map_data=crossed)
    without = evaluate([], map_data=crossed)

    assert with_person.diagnostics["unnecessary_stop"]["reason"][-1] == "crosswalk"
    assert with_person.metrics["score"] == 1.0
    assert without.metrics["unnecessary_stops"] == 1.0
