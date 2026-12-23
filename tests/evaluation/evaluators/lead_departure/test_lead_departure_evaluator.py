"""The lead-departure evaluator: when the ego sets off against the lead vehicle's recorded set-off."""

from dataclasses import replace

import numpy as np
import pytest

from e2e_devkit.common.timestamps import s_to_ns
from e2e_devkit.evaluation.base.episode_evaluator import EpisodeEvaluatorInput
from e2e_devkit.evaluation.evaluators.lead_departure.evaluator import (
    LEAD_DEPARTURE_REFERENCE_KEY,
    LeadDepartureConfig,
    LeadDepartureEvaluator,
    LeadDepartureReference,
    set_off_ns,
    set_off_speeds,
)
from tests.fixtures.lead_departure import LEAD_NS, LEAD_S, ROWS, setting_off
from tests.fixtures.margin import DT, scene


def judge(poses, lead_ns=LEAD_NS, window_rows=None, **config):
    rows = len(poses) if window_rows is None else window_rows
    reference = LeadDepartureReference(lead_departure_ns=lead_ns, window_rows=rows)
    inputs = EpisodeEvaluatorInput(
        executed_scene=scene(poses),
        references={LEAD_DEPARTURE_REFERENCE_KEY: reference},
    )
    return LeadDepartureEvaluator(**config).evaluate_episode(inputs)


def diag(result):
    return result.diagnostics[LEAD_DEPARTURE_REFERENCE_KEY]


@pytest.mark.parametrize(
    ("go_s", "delay_s", "outcome", "passed"),
    [
        (1.0, -1.5, "early", False),
        (1.9, -0.6, "early", False),
        (2.1, -0.4, "in_time", True),
        (4.0, 1.5, "in_time", True),
        (5.6, 3.1, "in_time", True),
        (5.8, 3.3, "late", False),
    ],
    ids=[
        "well before",
        "just before the early line",
        "just after the early line",
        "after",
        "just before the late line",
        "just after the late line",
    ],
)
def test_the_set_off_is_judged_against_the_leads(go_s, delay_s, outcome, passed):
    result = judge(setting_off(go_s))
    assert result.metrics["delay_s"] == pytest.approx(delay_s, abs=0.01)
    assert (diag(result)["outcome"], result.passed) == (outcome, passed)
    assert result.events == {
        "early_departure": outcome == "early",
        "late_departure": outcome == "late",
    }
    assert result.metrics["success_rate_percent"] == (100.0 if passed else 0.0)
    assert bool(diag(result)["fail_reasons"]) is not passed


def test_an_ego_that_never_sets_off_is_late_once_the_run_could_have_seen_it():
    # The run reaches 3.4 s after the lead (the late line plus the speed fit's half window).
    rows = round((LEAD_S + 3.4) / DT) + 1
    result = judge(setting_off(100.0, rows=rows))
    assert (result.passed, diag(result)["outcome"], result.metrics["delay_s"]) == (
        False,
        "late",
        None,
    )
    assert diag(result)["fail_reasons"] == ["did not set off up to 3.4 s after the lead"]


def test_a_run_that_ends_before_it_could_be_late_has_no_verdict():
    result = judge(setting_off(100.0, rows=round((LEAD_S + 3.4) / DT)))
    assert (result.passed, diag(result)["outcome"], result.events) == (None, "run_ended", {})
    assert result.metrics == {"success_rate_percent": None, "delay_s": None}


def test_a_run_that_set_off_before_it_ended_is_judged():
    result = judge(setting_off(3.0, rows=round((LEAD_S + 1.0) / DT)))
    assert (result.passed, diag(result)["outcome"]) == (True, "in_time")


def test_reversing_is_not_setting_off():
    backwards = setting_off(1.0)
    backwards[:, :2] *= -1.0  # it reverses at once, facing +x
    result = judge(backwards)
    assert (result.passed, diag(result)["outcome"]) == (False, "late")


@pytest.mark.parametrize("heading", [np.pi / 2, -2.0])
def test_the_speed_is_along_the_egos_heading_whichever_way_it_faces(heading):
    result = judge(setting_off(4.0, heading=heading))
    assert result.metrics["delay_s"] == pytest.approx(1.5, abs=0.01)


def test_the_speed_is_read_off_the_positions_not_the_scenes_velocities():
    # The Scene's velocities say the ego moves from the start; its positions say it stands
    # until 4 s: the positions decide, as they did for the lead's time and the lines.
    poses = setting_off(4.0)
    executed = scene(poses)
    moving = type(executed.ego).from_planar(
        poses=poses, velocities=np.ones((ROWS, 2)), shape=executed.ego.shape
    )
    inputs = EpisodeEvaluatorInput(
        executed_scene=replace(executed, ego=moving),
        references={
            LEAD_DEPARTURE_REFERENCE_KEY: LeadDepartureReference(
                lead_departure_ns=LEAD_NS, window_rows=ROWS
            )
        },
    )
    result = LeadDepartureEvaluator().evaluate_episode(inputs)
    assert result.metrics["delay_s"] == pytest.approx(1.5, abs=0.01)


def test_standstill_mps_sets_the_speed_the_ego_sets_off_at():
    # At 1 m/s^2 the ego reaches 1 m/s 0.5 s after it reaches 0.5 m/s.
    default, faster = judge(setting_off(4.0)), judge(setting_off(4.0), standstill_mps=1.0)
    assert faster.metrics["delay_s"] - default.metrics["delay_s"] == pytest.approx(0.5, abs=0.01)
    assert diag(faster)["config"] == {"standstill_mps": 1.0}


def test_the_set_off_is_interpolated_between_rows_and_the_first_row_counts_when_moving():
    times = np.array([0, 100, 200, 300], dtype=np.int64)
    assert set_off_ns(np.array([0.0, 0.2, 0.8, 1.0]), times, 0.5) == 150
    assert set_off_ns(np.array([0.6, 0.2, 0.8, 1.0]), times, 0.5) == 0
    assert set_off_ns(np.array([0.0, 0.2, 0.4, -1.0]), times, 0.5) is None


def test_the_speed_fit_reads_a_steady_speed_and_refuses_rows_too_far_apart():
    poses = np.column_stack([2.0 * np.arange(40) * DT, np.zeros(40), np.zeros(40)])
    assert set_off_speeds(poses, DT) == pytest.approx(np.full(40, 2.0))
    with pytest.raises(ValueError, match="too far apart"):
        set_off_speeds(poses, 0.5)


def test_the_diagnostics_hold_both_set_offs():
    found = diag(judge(setting_off(4.0)))
    assert (found["schema_version"], found["executed_rows"]) == (1, ROWS)
    assert found["lead_departure_ns"] == LEAD_NS
    assert found["ego_departure_ns"] == pytest.approx(s_to_ns(4.5), abs=s_to_ns(0.01))


def test_aggregate_counts_episodes_with_a_verdict_and_failures_by_outcome():
    evaluator = LeadDepartureEvaluator()
    results = [
        judge(setting_off(1.0)),
        judge(setting_off(4.0)),
        judge(setting_off(7.0)),
        judge(setting_off(100.0, rows=40)),
    ]
    assert evaluator.aggregate(results) == {
        "num_episodes": 3,
        "num_passed": 1,
        "success_rate_percent": pytest.approx(100.0 / 3),
        "failures": {"early": 1, "late": 1},
    }
    assert evaluator.aggregate([])["success_rate_percent"] is None


def test_missing_evidence_and_bad_settings_are_refused():
    evaluator = LeadDepartureEvaluator()
    with pytest.raises(ValueError, match="needs a LeadDepartureReference"):
        evaluator.evaluate_episode(EpisodeEvaluatorInput(executed_scene=scene(setting_off(4.0))))
    with pytest.raises(ValueError, match="lead_departure_ns must be an integer"):
        LeadDepartureReference(lead_departure_ns=3.0, window_rows=ROWS)
    with pytest.raises(ValueError, match="standstill_mps"):
        LeadDepartureConfig(standstill_mps=0.0)
    with pytest.raises(ValueError, match="not both"):
        LeadDepartureEvaluator(LeadDepartureConfig(), standstill_mps=0.5)


@pytest.mark.parametrize("line_s", [-0.5, 3.2])
def test_a_set_off_exactly_on_a_line_passes(line_s):
    ego_ns = diag(judge(setting_off(4.0)))["ego_departure_ns"]
    result = judge(setting_off(4.0), lead_ns=ego_ns - s_to_ns(line_s))
    assert result.metrics["delay_s"] == line_s
    assert (result.passed, diag(result)["outcome"]) == (True, "in_time")


def test_only_the_episodes_rows_are_judged():
    # The run sets off 5.5 s after the lead, after its 75-row episode (it ends 4.4 s after the
    # lead): no set-off within it, late without a delay.
    result = judge(setting_off(8.0), window_rows=75)
    assert (result.passed, diag(result)["outcome"], result.metrics["delay_s"]) == (
        False,
        "late",
        None,
    )
    assert (diag(result)["window_rows"], diag(result)["executed_rows"]) == (75, ROWS)
    assert judge(setting_off(8.0)).metrics["delay_s"] == pytest.approx(5.5, abs=0.01)


def test_the_reference_holds_python_integers():
    reference = LeadDepartureReference(lead_departure_ns=np.int64(LEAD_NS), window_rows=np.int64(9))
    assert type(reference.lead_departure_ns) is int and type(reference.window_rows) is int
    with pytest.raises(ValueError, match="window_rows"):
        LeadDepartureReference(lead_departure_ns=LEAD_NS, window_rows=1)
