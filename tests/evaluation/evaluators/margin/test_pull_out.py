"""MarginEvaluator on synthetic pull-outs: the cases a lane change does not have.

A pull-out takes the lane change's rule (``evaluator.MANOEUVRES``), tested in
``test_lane_change``. Here: the ego starts at the kerb (no lane holds it) and stands
before or during the run.
"""

import numpy as np
import pytest
from t4scene.taxonomy import PerceptionLabelV1

from tests.fixtures.margin import (
    DT,
    RIGHT,
    TICKS,
    counted,
    diag,
    evaluate,
    road_user,
    scene,
)

CAR = PerceptionLabelV1.CAR
T = np.arange(TICKS) * DT


def from_the_kerb(speeds, leave_s=0.0):
    """Drives at speeds[k] on row k, leaving the kerb for the right lane over 3 s from leave_s.

    At the kerb its box is partly off the road, so no lane holds it: there is no start lane.
    """
    x = np.concatenate([[0.0], np.cumsum(speeds[1:] * DT)])
    u = np.clip((T - leave_s) / 3.0, 0.0, 1.0)
    y = -4.0 + (RIGHT + 4.0) * (3 * u**2 - 2 * u**3)
    yaw = np.arctan2(np.gradient(y), np.maximum(np.gradient(x), 1e-6))
    return np.column_stack([x, y, yaw])


@pytest.mark.parametrize("stops", [range(40, 46), range(45, 46)], ids=["in traffic", "one row"])
def test_a_stop_after_the_pull_out_keeps_the_pull_out(stops):
    # The ego leaves the kerb at once (4 m/s) and later stands in traffic, or drops below
    # standstill_mps for one row. A car overtaking in the next lane passes closest during the
    # pull-out, so it keeps the record it has in the same run without the stop.
    overtaking = road_user("overtaking", CAR, 9.0 * T - 6.0, RIGHT + 3.5)
    speeds = np.full(TICKS, 4.0)
    judged = {}
    for name, rows in (("stops", stops), ("no stop", ())):
        stopped = speeds.copy()
        stopped[list(rows)] = 0.0
        result = evaluate(scene(from_the_kerb(stopped), [overtaking]), kind="pull_out")
        assert diag(result)["start_lane"] is False  # from the kerb
        judged[name] = counted(result)["overtaking"]
    assert judged["stops"] == judged["no stop"] and judged["stops"]["tick"] < 30


def test_from_the_kerb_an_approach_to_the_stop_counts():
    # The ego drives along the kerb for 2 s, stands at its stop for 2 s, then pulls out. From
    # the kerb every row the ego moves counts, so a car beside it on the approach only counts.
    speeds = np.where((T >= 2.0) & (T < 4.0), 0.0, 4.0)
    poses = from_the_kerb(speeds, leave_s=4.0)
    beside = road_user("beside", CAR, poses[:20, 0], RIGHT, ticks=range(20))
    result = evaluate(scene(poses, [beside]), kind="pull_out")
    assert diag(result)["start_lane"] is False  # from the kerb
    assert counted(result)["beside"]["tick"] < 20


def test_a_car_that_passed_while_the_ego_waited_does_not_count():
    # Waits at the kerb for 3 s, then speeds up at 2 m/s² to 4 m/s and pulls out.
    poses = from_the_kerb(np.clip(2.0 * (T - 3.0), 0.0, 4.0), leave_s=3.0)
    passing = road_user(
        "passing", CAR, -20.0 + 10.0 * T[:25], RIGHT, ticks=range(25)
    )  # gone by 2.5 s
    following = road_user("following", CAR, -30.0 + 5.0 * T, RIGHT)  # comes up behind later
    result = evaluate(scene(poses, [passing, following]), kind="pull_out")
    assert result.passed is True and diag(result)["start_lane"] is False  # from the kerb
    assert diag(result)["contacts"] == []
    records = counted(result)
    assert set(records) == {"following"}
    assert records["following"]["tick"] >= 30
