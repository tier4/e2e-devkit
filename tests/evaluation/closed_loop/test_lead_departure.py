"""Preparing a recorded set-off behind a lead vehicle once, and joining each execution to it."""

from dataclasses import replace

import numpy as np
import pytest
from t4scene import SceneMetadata

from e2e_devkit.common.timestamps import s_to_ns
from e2e_devkit.data.standstill import STANDSTILL_MPS
from e2e_devkit.evaluation.closed_loop.lead_departure import RecordedLeadDepartureEpisode
from e2e_devkit.evaluation.evaluators.lead_departure.evaluator import (
    LEAD_DEPARTURE_REFERENCE_KEY,
    LeadDepartureEvaluator,
)
from tests.fixtures.lead_departure import LEAD_NS, setting_off
from tests.fixtures.margin import scene

WINDOW = 100  # rows 0..99: the lead sets off on row 30, 6.9 s before the window's last row
RECORDED = scene(setting_off(3.5))


def episode(recorded=RECORDED, window_rows=WINDOW, lead_ns=LEAD_NS):
    return RecordedLeadDepartureEpisode(
        recorded,
        window_rows=window_rows,
        lead_departure_ns=lead_ns,
        standstill_mps=STANDSTILL_MPS,
    )


def test_each_execution_is_joined_with_the_leads_set_off_and_nothing_dropped():
    prepared = episode()
    run = prepared.join(scene(setting_off(1.0)))
    assert run.dropped_switch_rows == () and prepared.aliases == {}
    reference = run.inputs.references[LEAD_DEPARTURE_REFERENCE_KEY]
    assert reference.lead_departure_ns == LEAD_NS
    result = LeadDepartureEvaluator().evaluate_episode(run.inputs)
    assert result.passed is False and result.metrics["delay_s"] == pytest.approx(-1.5, abs=0.01)


def test_an_execution_without_annotations_is_joined():
    # The judge reads only the ego, so a run needs no road users.
    run = episode().join(replace(scene(setting_off(3.5)), annotations=None))
    assert run.inputs.executed_scene.annotations is None


@pytest.mark.parametrize(
    ("lead_ns", "window_rows", "refused"),
    [
        (s_to_ns(0.7), WINDOW, False),
        (s_to_ns(0.6), WINDOW, True),
        (s_to_ns(9.9 - 3.4), WINDOW, False),
        (s_to_ns(9.9 - 3.3), WINDOW, True),
        (LEAD_NS, 64, True),
        (LEAD_NS, 65, False),
    ],
    ids=[
        "0.7 s before",
        "0.6 s before",
        "3.4 s after",
        "3.3 s after",
        "a window 3.3 s after",
        "a window 3.4 s after",
    ],
)
def test_the_episode_needs_room_around_the_leads_set_off(lead_ns, window_rows, refused):
    # The early line's speed is fitted from 0.7 s before the lead's set-off, the late line's up to
    # 3.4 s after it; both inside the window (its last row is row window_rows - 1).
    if refused:
        with pytest.raises(ValueError, match="judging needs 0.7 s before and 3.4 s after"):
            episode(scene(setting_off(50.0)), window_rows=window_rows, lead_ns=lead_ns)
    else:
        episode(scene(setting_off(50.0)), window_rows=window_rows, lead_ns=lead_ns)


@pytest.mark.parametrize("forwards", [True, False])
def test_a_recording_whose_ego_moves_at_the_episode_start_is_refused(forwards):
    poses = setting_off(-1.0)
    if not forwards:
        poses[:, :2] *= -1.0  # reversing, facing +x
    with pytest.raises(ValueError, match="the recorded ego moves at the episode start"):
        episode(scene(poses))


def test_the_window_reaches_the_evaluator():
    assert (
        episode().join(RECORDED).inputs.references[LEAD_DEPARTURE_REFERENCE_KEY].window_rows
        == WINDOW
    )


@pytest.mark.parametrize("window_rows", [1, 121])
def test_a_window_outside_the_recording_is_refused(window_rows):
    with pytest.raises(ValueError, match="window_rows"):
        episode(window_rows=window_rows)


def test_an_execution_of_another_recording_or_clock_is_refused():
    prepared = episode()
    other = replace(RECORDED, scene_metadata=SceneMetadata("another"))
    with pytest.raises(ValueError, match="same recorded Scene"):
        prepared.join(other)
    late = replace(RECORDED, timestamps_ns=RECORDED.timestamps_ns + 1)
    with pytest.raises(ValueError, match="prefix of the recorded Scene"):
        prepared.join(late)


def test_an_existing_reference_is_refused():
    references = {LEAD_DEPARTURE_REFERENCE_KEY: object()}
    with pytest.raises(ValueError, match="already contain a lead_departure reference"):
        episode().join(RECORDED, references=references)


def test_a_shortened_run_is_joined_and_judged_on_its_rows():
    run = episode().join(RECORDED.slice_time(0, 50))  # it sets off at 4.0 s, on row 40
    result = LeadDepartureEvaluator().evaluate_episode(run.inputs)
    assert result.passed is True and np.isclose(result.metrics["delay_s"], 1.0, atol=0.01)
