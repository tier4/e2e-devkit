"""Weaving across the lanes over a drive: reversals of the drift and its wobble about its course."""

import numpy as np
import pytest
from lanelet2.core import Lanelet, LaneletMap, LineString3d, Point3d
from t4scene.data.map import MapData

from e2e_devkit.evaluation.base.episode_evaluator import EpisodeEvaluatorInput
from e2e_devkit.evaluation.evaluators.driving_quality.weaving import WeavingEvaluator
from tests.fixtures.margin import DT, RIGHT, ROAD, TICKS, TWO_WAY, ego_poses, lane_change, scene

SPEED = 5.0
# The box centre is 1 m ahead of the rear-axle pose.
CENTRE_M = 1.0
WINDOW = 41  # the rows of the last 4 s at 0.1 s


def evaluate(lateral, map_data=ROAD, **config):
    poses = ego_poses(SPEED, lateral=lateral)
    result = WeavingEvaluator(**config).evaluate_episode(
        EpisodeEvaluatorInput(executed_scene=scene(poses, map_data=map_data))
    )
    return result, poses


def weave(amplitude, hz, centre=RIGHT):
    return lambda t: centre + amplitude * np.sin(2 * np.pi * hz * t)


def centre_drift(poses):
    """The box centre's lateral motion since the first row: the drift on lanes running +x."""
    y = poses[:, 1] + CENTRE_M * np.sin(poses[:, 2])
    return y - y[0]


def fitted_wobble(drift):
    """The RMS about a least-squares line over the last WINDOW rows, from the third row on."""
    worst = 0.0
    for tick in range(2, len(drift)):
        rows = np.arange(max(0, tick - WINDOW + 1), tick + 1)
        line = np.polyval(np.polyfit(rows, drift[rows], 1), rows)
        worst = max(worst, float(np.sqrt(np.mean((drift[rows] - line) ** 2))))
    return worst


def junction_road(start_x):
    """``ROAD``'s right lane, the lanelet from x = `start_x` on tagged as a junction lane."""
    ids = iter(range(1, 1000))
    native = LaneletMap()
    for start, end, tags in (
        (-100.0, start_x, {}),
        (start_x, 300.0, {"turn_direction": "straight"}),
    ):
        bounds = [
            LineString3d(
                next(ids), [Point3d(next(ids), start, y, 0), Point3d(next(ids), end, y, 0)]
            )
            for y in (0.0, -3.5)
        ]
        lanelet = Lanelet(next(ids), *bounds)
        lanelet.attributes["subtype"] = "road"
        for key, value in tags.items():
            lanelet.attributes[key] = value
        native.add(lanelet)
    return MapData(
        lanelet_map=native, global_origin_3d=np.eye(4), scope="full", has_elevation=False
    )


def ring_road(radius=30.0, step_deg=15.0):
    """One 3.5 m wide lane turning left on a circle of `radius` m about the origin, its bounds and centreline drawn as chords every `step_deg` degrees, as map polylines draw a bend."""
    ids = iter(range(1, 1000))
    angles = np.radians(np.arange(-10.0, 170.0 + step_deg / 2, step_deg))

    def line(r):
        return LineString3d(
            next(ids), [Point3d(next(ids), r * np.cos(a), r * np.sin(a), 0) for a in angles]
        )

    native = LaneletMap()
    lanelet = Lanelet(next(ids), line(radius + 1.75), line(radius - 1.75))
    lanelet.attributes["subtype"] = "road"
    lanelet.centerline = line(radius)
    native.add(lanelet)
    return MapData(
        lanelet_map=native, global_origin_3d=np.eye(4), scope="full", has_elevation=False
    )


def test_holding_the_lane_has_no_reversal_and_no_wobble():
    result, _ = evaluate(lambda t: np.full_like(t, RIGHT))
    assert result.metrics == {
        "lateral_reversals": 0.0,
        "reversals_per_min": 0.0,
        "max_lateral_wobble_m": 0.0,
        "score": 1.0,
    }
    assert result.passed is True
    assert result.diagnostics["weaving"]["reversal_ticks"] == []


def test_a_lane_change_is_one_drift_without_a_reversal():
    result, poses = evaluate(lambda t: lane_change(t, start_s=1.0, end_s=5.0))
    assert result.metrics["lateral_reversals"] == 0.0
    # Over 4 s about a tenth of the 3.5 m lane width, under the 0.5 m fail limit.
    assert result.metrics["max_lateral_wobble_m"] == pytest.approx(
        fitted_wobble(centre_drift(poses)), abs=1e-12
    )
    assert result.metrics["max_lateral_wobble_m"] == pytest.approx(0.35, abs=0.01)
    assert result.passed is True


def test_a_lane_change_within_2_s_reads_as_a_wobble():
    result, poses = evaluate(lane_change)
    assert result.metrics["lateral_reversals"] == 0.0
    assert result.metrics["max_lateral_wobble_m"] == pytest.approx(
        fitted_wobble(centre_drift(poses)), abs=1e-12
    )
    assert result.metrics["max_lateral_wobble_m"] > 0.5
    assert result.passed is False


def test_following_a_bend_drawn_as_chords_is_no_drift():
    # The rear axle on a 30 m circle at 8 m/s: the box centre keeps one distance from the lane.
    angle = np.radians(5.0) + 8.0 * np.arange(TICKS) * DT / 30.0
    poses = np.column_stack((30.0 * np.cos(angle), 30.0 * np.sin(angle), angle + np.pi / 2))
    result = WeavingEvaluator().evaluate_episode(
        EpisodeEvaluatorInput(executed_scene=scene(poses, map_data=ring_road()))
    )
    assert result.metrics["lateral_reversals"] == 0.0
    assert result.metrics["max_lateral_wobble_m"] < 0.001


def test_a_weave_turns_back_at_each_of_its_peaks():
    # 0.5 Hz over 9 s: nine peaks, each followed by a turn back of 0.1 m before the drive ends.
    result, poses = evaluate(weave(0.3, 0.5))
    ticks = result.diagnostics["weaving"]["reversal_ticks"]
    assert len(ticks) == 9
    drift = centre_drift(poses)
    peaks = np.flatnonzero(np.diff(np.sign(np.diff(drift))) != 0) + 1
    assert all(peak < tick for peak, tick in zip(peaks, ticks, strict=True))
    assert result.metrics["reversals_per_min"] == pytest.approx(9 / ((TICKS - 1) * DT / 60))
    assert result.metrics["max_lateral_wobble_m"] == pytest.approx(fitted_wobble(drift), abs=1e-12)
    # Small enough to pass the wobble limit: it fails on its count.
    assert result.metrics["max_lateral_wobble_m"] < 0.5
    assert result.passed is False
    assert result.metrics["score"] == 0.0


def test_a_slow_wide_weave_fails_on_its_wobble():
    result, poses = evaluate(weave(1.0, 0.25))
    assert result.metrics["lateral_reversals"] <= 6
    assert result.metrics["max_lateral_wobble_m"] == pytest.approx(
        fitted_wobble(centre_drift(poses)), abs=1e-12
    )
    assert result.metrics["max_lateral_wobble_m"] > 0.5
    assert result.passed is False


def test_a_lane_change_into_a_lane_the_other_way_is_still_one_drift():
    # The left lane runs -x: its heading is turned to the ego's way, so the drift keeps its sign.
    result, poses = evaluate(lane_change, map_data=TWO_WAY)
    same_way, _ = evaluate(lane_change)
    assert result.metrics == same_way.metrics


def test_off_every_lane_the_drift_holds():
    result, _ = evaluate(weave(0.3, 0.5, centre=50.0))
    assert result.metrics["lateral_reversals"] == 0.0
    assert result.metrics["max_lateral_wobble_m"] == 0.0


def test_on_a_junction_lane_the_drift_holds():
    # The centre enters the junction lanelet (x >= 20 m) on tick 38.
    result, _ = evaluate(weave(0.3, 0.5), map_data=junction_road(20.0))
    everywhere, _ = evaluate(weave(0.3, 0.5))
    ticks = result.diagnostics["weaving"]["reversal_ticks"]
    assert ticks == [
        tick for tick in everywhere.diagnostics["weaving"]["reversal_ticks"] if tick < 38
    ]
    assert len(ticks) == 4


@pytest.mark.parametrize(
    "config",
    [
        {"reversal_gap_m": 0.0},
        {"window_s": 0.0},
        {"max_reversals": -1},
        {"max_reversals": 6.5},
        {"max_wobble_m": -0.1},
    ],
)
def test_invalid_options_are_refused(config):
    with pytest.raises(ValueError):
        WeavingEvaluator(**config)
