"""The pooled closed-loop summaries of segment rows with known values."""

from __future__ import annotations

import numpy as np
import pytest

from e2e_devkit.evaluation.closed_loop.summary import (
    GT_SPEED_SERIES,
    digest,
    groups_manifest,
    summarize,
)
from e2e_devkit.evaluation.contacts.collisions import ContactKind


def _row(route: str, steps: int = 10, **changes) -> dict:
    """A passed segment row of `steps` ticks with no event, `changes` replacing values or, for a
    block, some of its values.
    """
    clearance = {
        "clearance_min_m": 4.0,
        "clearance_mean_m": 5.0,
        "clearance_p5_m": 4.0,
        "clearance_finite_steps": steps,
    }
    events = {"steps": 0, "count": 0}
    row = {
        "route": route,
        "frames": steps,
        "n_steps_run": steps,
        "terminated": "goal",
        "route_completion": 1.0,
        "mean_gt_deviation_m": 0.0,
        "gt_deviation_unmeasured_rate": 0.0,
        "object": {"miss_steps": 0, "miss_count": 0, **clearance},
        "contact": {
            "count": 0,
            "at_fault_count": 0,
            "ttc_violation": 0,
            **{f"{kind.name.lower()}_count": 0 for kind in ContactKind if kind != ContactKind.NONE},
        },
        "road_border": {
            "collision_steps": 0,
            "collision_count": 0,
            "miss_steps": 0,
            "miss_count": 0,
            **clearance,
        },
        "red_light_violation": events,
        "strong_brake": {**events, "strongest_mps2": -3.0},
        "turn_indicator": {
            "transition_correct": 0,
            "transition_total": 0,
            "fp_count": 0,
            "fp_total": 0,
            "intervals": [],
        },
        "reproducer": {
            "expand_count": 0,
            "snap_count": 0,
            "normal_steps": steps,
            "repeat_steps": 0,
        },
        "gt_speed": {
            "n": 0,
            **{f"{name}_{key}": 0.0 for name in GT_SPEED_SERIES for key in ("sum", "max")},
            **{f"{name}_hist": {} for name in GT_SPEED_SERIES},
        },
        "passed": True,
    }
    for name, value in changes.items():
        row[name] = row[name] | value if isinstance(value, dict) else value
    return row


def test_events_pool_into_counts_and_rates_per_step_and_per_segment() -> None:
    eventful = _row(
        "a",
        steps=10,
        object={"miss_steps": 2, "miss_count": 1},
        road_border={"collision_steps": 3, "collision_count": 2},
        red_light_violation={"steps": 1, "count": 1},
        turn_indicator={"transition_correct": 1, "transition_total": 4, "fp_total": 6},
        reproducer={"snap_count": 2, "normal_steps": 8, "repeat_steps": 2},
    )
    other = _row(
        "b",
        steps=30,
        terminated="max_steps",
        route_completion=0.5,
        strong_brake={"steps": 4, "count": 1, "strongest_mps2": -4.5},
        turn_indicator={"fp_count": 2, "fp_total": 14},
        passed=False,
    )

    summary = summarize([eventful, other], [])

    assert (summary["n_segments"], summary["total_steps"]) == (2, 40)
    assert summary["terminated_counts"] == {"goal": 1, "max_steps": 1}
    assert summary["mean_route_completion"] == 0.75
    assert (summary["pass_count"], summary["fail_count"], summary["pass_rate"]) == (1, 1, 0.5)
    near = summary["object"]
    assert (near["miss_steps"], near["miss_count"], near["miss_segments"]) == (2, 1, 1)
    assert (near["miss_step_rate"], near["miss_segment_rate"]) == (2 / 40, 0.5)
    border = summary["road_border"]
    assert (border["collision_steps"], border["collision_count"]) == (3, 2)
    assert (border["collision_step_rate"], border["collision_segment_rate"]) == (3 / 40, 0.5)
    brake = summary["strong_brake"]
    assert (brake["steps"], brake["count"], brake["strongest_mps2"]) == (4, 1, -4.5)
    assert summary["red_light_violation"]["segments"] == 1
    turn = summary["turn_indicator"]
    assert (turn["transition_accuracy"], turn["false_positive_rate"]) == (0.25, 0.1)
    assert summary["reproducer"]["repeat_step_rate"] == 2 / 40


def test_clearances_pool_over_their_samples_not_over_the_rows() -> None:
    """The mean weighs each row by its steps with a clearance, and the percentile is that of all
    the digested samples, not one of the rows' percentiles.
    """
    rows = [
        _row(
            "a",
            steps=40,
            object={
                "clearance_min_m": 1.0,
                "clearance_mean_m": 2.0,
                "clearance_finite_steps": 10,
            },
        ),
        _row(
            "b",
            steps=30,
            object={"clearance_min_m": 0.5, "clearance_mean_m": 6.0},
        ),
    ]
    sidecars = [
        {"route": "a", "object": digest(np.full(10, 2.0))},
        {"route": "b", "object": digest(np.full(30, 6.0))},
    ]

    pooled = summarize(rows, sidecars)["object"]

    assert (pooled["clearance_min_m"], pooled["clearance_mean_m"]) == (0.5, 5.0)
    assert pooled["clearance_p5_m"] == 2.0


def test_the_speed_difference_percentile_counts_the_ticks_without_a_difference() -> None:
    """The histograms hold the positive differences only: of 200 ticks, 99% are at most the bin
    that the 198th value falls in, or zero when that value is one of the zeros.
    """
    rows = [
        _row(
            "a",
            gt_speed={"n": 100, "slow_sum": 0.12, "slow_max": 0.12, "slow_hist": {"2": 1}},
        ),
        _row(
            "b",
            gt_speed={
                "n": 100,
                "slow_sum": 4.12,
                "slow_max": 2.01,
                "slow_hist": {"2": 1, "40": 2},
                "fast_sum": 1.0,
                "fast_max": 1.0,
                "fast_hist": {"19": 2},
            },
        ),
    ]

    pooled = summarize(rows, [])["gt_speed"]

    assert pooled["n_steps"] == 200
    assert pooled["slow"] == pytest.approx({"mean": 4.24 / 200, "p99": 0.15, "max": 2.01})
    assert pooled["fast"]["p99"] == 0.0


def test_group_summaries_pool_into_the_totals_by_their_weights() -> None:
    """Completion and the pass rate weigh each group by its segments, the deviation by its measured
    steps and its unmeasured rate by its steps.
    """
    one = summarize([_row("a", route_completion=0.2, mean_gt_deviation_m=4.0, passed=False)], [])
    half_unmeasured = {"mean_gt_deviation_m": 1.0, "gt_deviation_unmeasured_rate": 0.5}
    three = summarize(
        [
            _row(route, steps=30, road_border={"collision_count": 1}, **half_unmeasured)
            for route in ("b", "c", "d")
        ],
        [],
    )

    total = groups_manifest([one, three])

    assert (total["n_groups"], total["n_segments"], total["total_steps"]) == (2, 4, 100)
    assert total["mean_route_completion"] == pytest.approx(0.8)
    assert (total["n_pass_segments"], total["n_fail_segments"], total["pass_rate"]) == (3, 1, 0.75)
    assert total["mean_gt_deviation_m"] == pytest.approx((4.0 * 10 + 1.0 * 45) / 55)
    assert total["gt_deviation_unmeasured_rate"] == pytest.approx(0.45)
    assert total["total_curb_hits"] == 3
