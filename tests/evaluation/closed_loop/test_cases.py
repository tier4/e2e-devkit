"""The closed-loop case policy: which judge scores a recorded Scene, with what scenario."""

import numpy as np
import pytest

from e2e_devkit.evaluation.closed_loop.cases import tagged_cases, validate_tagged_judges

START = 1_700_000_000_000_000_000
ROW = 100_000_000
JUDGES = {"margin", "lane_goal", "yield_crossing", "lead_departure"}


def grid(first_ns=START, rows=200):
    """A Scene's row times: one every ROW from first_ns."""
    return first_ns + ROW * np.arange(rows, dtype=np.int64)


def cases(*tags, rows_ns=None, end_ns=START + 120 * ROW):
    """Materialize each selected scenario on the recording grid."""
    episode = (f"episode_start_ns:{START}", f"episode_end_ns:{end_ns}")
    rows_ns = grid() if rows_ns is None else rows_ns
    selected, unjudged = tagged_cases((*episode, *tags), JUDGES)
    return [case.scenario("s", rows_ns=rows_ns, interval_ns=ROW) for case in selected], unjudged


@pytest.mark.parametrize(
    ("label", "judge", "judges"),
    [
        ("lane_change", "margin", ("margin", "lane_goal")),
        ("object_avoidance", "margin", ("margin", "lane_goal")),
        ("pull_out", "margin", ("margin", "lane_goal")),
        ("pedestrian_yield", "yield_crossing", ("yield_crossing",)),
        ("vehicle_yield", "yield_crossing", ("yield_crossing",)),
        ("departure_with_lead_vehicle", "lead_departure", ("lead_departure",)),
    ],
)
def test_easy_labels_select_their_primary_and_additional_judges(label, judge, judges):
    """Route each eligible label before validating its scenario evidence."""
    [case], _ = tagged_cases([f"label:{label}", f"difficulty:{label}=easy"], JUDGES)
    assert (case.label, case.judge, case.judges) == (label, judge, judges)


def test_an_easy_lane_change_is_judged_on_margin_and_its_lane_goal():
    [case], unjudged = cases("label:lane_change", "difficulty:lane_change=easy")
    assert unjudged == []
    assert case == {
        "kind": "lane_change",
        "start_row": 0,
        "window_rows": 120,
        "ignored_track_ids": [],
        "lane_goal": True,
        "every_road_user": True,
    }


def test_normal_lane_changes_avoidances_and_pull_outs_are_judged_on_their_lane_goal_too():
    for label, kind in (
        ("lane_change", "lane_change"),
        ("object_avoidance", "avoidance"),
        ("pull_out", "pull_out"),
    ):
        [case], _ = cases(f"label:{label}", f"difficulty:{label}=normal")
        assert case["lane_goal"] is True and "every_road_user" not in case
        assert case["kind"] == kind


def test_an_easy_pull_out_has_a_lane_goal_and_margin_in_its_roles():
    [case], _ = cases("label:pull_out", "difficulty:pull_out=easy")
    assert case == {
        "kind": "pull_out",
        "start_row": 0,
        "window_rows": 120,
        "ignored_track_ids": [],
        "lane_goal": True,
    }


def test_review_tags_reach_a_normal_avoidance():
    [case], _ = cases(
        "label:object_avoidance",
        "difficulty:object_avoidance=normal",
        "ignored_track_id:b",
        "ignored_track_id:a",
        "ignored_track_id:b",
        "trailing_vehicle:true",
    )
    assert case == {
        "kind": "avoidance",
        "start_row": 0,
        "window_rows": 120,
        "ignored_track_ids": ["a", "b"],
        "lane_goal": True,
        "trailing_vehicle": True,
    }


def test_a_trailing_vehicle_goes_to_an_avoidance_only():
    # One span with a lane change and an avoidance: the margin judge takes the lane change,
    # which does not take the avoidance's trailing vehicle.
    [case], unjudged = cases(
        "label:object_avoidance",
        "label:lane_change",
        "difficulty:object_avoidance=normal",
        "difficulty:lane_change=normal",
        "trailing_vehicle:true",
    )
    assert case == {
        "kind": "lane_change",
        "start_row": 0,
        "window_rows": 120,
        "ignored_track_ids": [],
        "lane_goal": True,
    }
    assert unjudged == ["object_avoidance"]


def test_each_judge_takes_one_label_and_labels_without_a_level_are_not_judged():
    judged, unjudged = cases(
        "label:departure",
        "label:pull_out",
        "label:vehicle_yield",
        "label:lane_change",
        "difficulty:lane_change=normal",
        "difficulty:vehicle_yield=normal",
    )
    assert [case["kind"] for case in judged] == ["lane_change", "vehicle_yield"]
    assert unjudged == ["pull_out (no difficulty level)", "departure"]
    assert judged[1] == {
        "kind": "vehicle_yield",
        "start_row": 0,
        "window_rows": 120,
        "ignored_track_ids": [],
    }


def test_a_hard_label_is_not_judged_and_leaves_its_judge_to_the_next_label():
    [case], unjudged = cases(
        "label:lane_change",
        "label:pull_out",
        "difficulty:lane_change=hard",
        "difficulty:pull_out=normal",
    )
    assert case["kind"] == "pull_out"
    assert unjudged == ["lane_change (level 'hard' is not judged)"]


@pytest.mark.parametrize(
    ("first_ns", "start_row"),
    [(START, 0), (START + ROW - 1, 0), (START - 36 * ROW, 36), (START - 1, 1)],
    ids=["at the start", "within a row after it", "history context", "a row 1 ns before it"],
)
def test_the_window_starts_at_the_row_of_the_episode_start(first_ns, start_row):
    # A Scene may hold the model's history context before its episode; the judges skip it.
    [case], _ = cases("label:pull_out", "difficulty:pull_out=normal", rows_ns=grid(first_ns, 300))
    assert (case["start_row"], case["window_rows"]) == (start_row, 120)


@pytest.mark.parametrize(
    ("end_ns", "window_rows"),
    [
        (START + 1, 1),
        (START + 120 * ROW, 120),
        (START + 120 * ROW + 2_915, 121),
        (START + 120 * ROW - 1, 120),
        (START + 120 * ROW + ROW // 2, 121),
    ],
    ids=["one row", "on a row", "just after a row", "just before a row", "between two rows"],
)
def test_the_window_ends_before_the_first_row_at_or_after_the_episode_end(end_ns, window_rows):
    # The rows from the episode start up to its end, the end left out: every row before the end
    # is in the window, also one a few microseconds before it.
    [case], _ = cases("label:pull_out", "difficulty:pull_out=normal", end_ns=end_ns)
    assert case["window_rows"] == window_rows


@pytest.mark.parametrize(
    ("first_ns", "start_row", "window_rows"),
    [(START - 36 * ROW, 36, 121), (START - ROW // 2, 1, 120), (START + ROW // 2, 0, 120)],
    ids=["history context", "half a row before it", "half a row after it"],
)
def test_the_window_ends_at_the_episode_end_wherever_the_rows_start(
    first_ns, start_row, window_rows
):
    # The window's last row is the last one before the episode end, also when the Scene's rows
    # are not on the episode start's grid.
    end_ns = START + 120 * ROW + 2_915
    rows = grid(first_ns, 300)
    [case], _ = cases("label:pull_out", "difficulty:pull_out=normal", rows_ns=rows, end_ns=end_ns)
    last = rows[case["start_row"] + case["window_rows"] - 1]
    assert (case["start_row"], case["window_rows"]) == (start_row, window_rows)
    assert last < end_ns <= last + ROW


@pytest.mark.parametrize(
    ("first_ns", "end_ns"),
    [(START - ROW, START - ROW), (START, START), (START + 1, START + 1)],
    ids=["reversed", "equal", "first sample at exclusive end"],
)
def test_an_episode_must_contain_a_recorded_row(first_ns, end_ns):
    """Reject empty half-open windows even when the end follows the start."""
    with pytest.raises(ValueError, match="no recorded row"):
        cases("label:pull_out", "difficulty:pull_out=normal", rows_ns=grid(first_ns), end_ns=end_ns)


@pytest.mark.parametrize(
    ("rows", "end_ns"),
    [(120, START + 120 * ROW), (121, START + 120 * ROW + 2_915)],
    ids=["its last row a row before the end", "the end just after its last row"],
)
def test_a_scene_that_holds_every_row_of_its_episode_is_judged_to_its_end(rows, end_ns):
    [case], _ = cases(
        "label:pull_out", "difficulty:pull_out=normal", rows_ns=grid(rows=rows), end_ns=end_ns
    )
    assert case["window_rows"] == rows


@pytest.mark.parametrize(
    ("tags", "rows_ns", "refusal"),
    [
        (("difficulty:pull_out=normal",), grid(START + ROW), "has no row at its episode start"),
        (
            ("difficulty:pull_out=normal",),
            np.delete(grid(START - 5 * ROW), 5),
            "has no row at its episode start",
        ),
        (
            ("difficulty:pull_out=normal",),
            grid(START - 300 * ROW),
            "has no row at its episode start",
        ),
    ],
    ids=[
        "starts a row late",
        "its start row is missing",
        "ends before it",
    ],
)
def test_a_case_the_judges_would_misread_is_refused(tags, rows_ns, refusal):
    with pytest.raises(ValueError, match=refusal):
        cases("label:pull_out", *tags, rows_ns=rows_ns)


@pytest.mark.parametrize(
    ("rows", "end_ns"),
    [(119, START + 120 * ROW), (120, START + 120 * ROW + 2_915)],
    ids=["its last episode row is missing", "the row just before its episode end is missing"],
)
def test_a_scene_without_the_last_rows_of_its_episode_is_refused(rows, end_ns):
    with pytest.raises(ValueError, match="ends before its episode end"):
        cases(
            "label:pull_out", "difficulty:pull_out=normal", rows_ns=grid(rows=rows), end_ns=end_ns
        )


def test_only_margin_refuses_an_invalid_trailing_vehicle_tag():
    """Invalid margin evidence must leave the sibling yield case usable."""
    tags = [
        "label:pull_out",
        "difficulty:pull_out=normal",
        "label:vehicle_yield",
        "difficulty:vehicle_yield=normal",
        "trailing_vehicle:false",
        f"episode_start_ns:{START}",
        f"episode_end_ns:{START + ROW}",
    ]
    [margin, yielding], _ = tagged_cases(tags, JUDGES)
    with pytest.raises(ValueError, match="trailing_vehicle tag must be true"):
        margin.scenario("s", rows_ns=grid(), interval_ns=ROW)
    assert yielding.scenario("s", rows_ns=grid(), interval_ns=ROW)["kind"] == "vehicle_yield"


@pytest.mark.parametrize("key", ["episode_start_ns", "episode_end_ns"])
def test_conflicting_episode_bounds_are_refused(key):
    """A second distinct value for either bound makes the episode ambiguous."""
    with pytest.raises(ValueError, match=f"conflicting {key} tags"):
        cases("label:pull_out", "difficulty:pull_out=normal", f"{key}:{START + ROW}")


def test_an_easy_avoidance_with_a_trailing_vehicle_is_refused():
    with pytest.raises(ValueError, match="an easy avoidance has no trailing vehicle"):
        cases("label:object_avoidance", "difficulty:object_avoidance=easy", "trailing_vehicle:true")


def test_a_scene_without_judged_labels_needs_no_episode_tags():
    assert tagged_cases(["label:departure"], JUDGES) == (
        [],
        ["departure"],
    )


def test_a_departure_behind_a_lead_vehicle_takes_the_leads_set_off_and_no_track_ids():
    lead = START + 50 * ROW
    judged, unjudged = cases(
        "label:departure_with_lead_vehicle",
        "label:lane_change",
        "difficulty:departure_with_lead_vehicle=normal",
        "difficulty:lane_change=normal",
        f"lead_departure_ns:{lead}",
        "ignored_track_id:a",
    )
    assert unjudged == []
    lane_change, departure = judged
    assert departure == {
        "kind": "departure_with_lead_vehicle",
        "start_row": 0,
        "window_rows": 120,
        "lead_departure_ns": lead,
    }
    # The other judge keeps its own scenario: the lead's set-off is not part of it.
    assert lane_change == {
        "kind": "lane_change",
        "start_row": 0,
        "window_rows": 120,
        "ignored_track_ids": ["a"],
        "lane_goal": True,
    }


@pytest.mark.parametrize("other", [(), ("label:lane_change", "difficulty:lane_change=hard")])
def test_a_departure_behind_a_lead_vehicle_with_an_ignored_track_no_judge_reads_is_refused(other):
    # Its judge reads no track ID; with another judged case the ID is that case's (above).
    with pytest.raises(ValueError, match="no judged case reads its ignored_track_id tags"):
        cases(
            "label:departure_with_lead_vehicle",
            "difficulty:departure_with_lead_vehicle=normal",
            f"lead_departure_ns:{START + 50 * ROW}",
            "ignored_track_id:a",
            *other,
        )


def test_a_departure_behind_a_lead_vehicle_without_the_leads_set_off_is_refused():
    with pytest.raises(ValueError, match="has no lead_departure_ns tag"):
        cases("label:departure_with_lead_vehicle", "difficulty:departure_with_lead_vehicle=normal")


@pytest.mark.parametrize(
    ("key", "value", "reason"),
    [
        ("episode_start_ns", "1.5e9", "episode_start_ns tag must be an integer"),
        ("lead_departure_ns", "1.5e9", "lead_departure_ns tag must be an integer"),
        ("episode_end_ns", 2**63, "int64"),
        ("episode_start_ns", -(2**63), "no row at its episode start"),
    ],
)
def test_invalid_episode_times_are_refused(key, value, reason):
    """A malformed time must not wrap around or abort the comparison job."""
    times = {
        "episode_start_ns": START,
        "episode_end_ns": START + 120 * ROW,
        "lead_departure_ns": START,
    }
    times[key] = value
    tags = ["label:departure_with_lead_vehicle", "difficulty:departure_with_lead_vehicle=normal"]
    tags.extend(f"{field}:{stamp}" for field, stamp in times.items())
    [case], _ = tagged_cases(tags, JUDGES)
    with pytest.raises(ValueError, match=reason):
        case.scenario("s", rows_ns=grid(), interval_ns=ROW)


@pytest.mark.parametrize(
    ("label", "maneuver", "side"),
    [
        ("lane_change", "lane_change_left", "left"),
        ("lane_change", "lane_change_right", "right"),
        ("object_avoidance", "out_of_lane_avoidance", None),
        ("pull_out", "pull_out_dedicated_stop", None),
    ],
)
def test_a_move_that_signals_is_scored_on_its_turn_indicator_beside_its_judges(
    label, maneuver, side
):
    tags = (f"label:{label}", f"difficulty:{label}=normal", f"ego_maneuver:{maneuver}")
    [case], _ = tagged_cases(tags, JUDGES)
    assert case.scored_by == (*case.judges, "turn_indicator_on") and case.side == side
    assert "turn_indicator_on" not in case.judges  # a score, never one of the verdicts


def test_a_yield_is_scored_by_its_judge_alone():
    tags = ("label:vehicle_yield", "difficulty:vehicle_yield=normal", "ego_maneuver:turn_right")
    [case], _ = tagged_cases(tags, JUDGES)
    assert case.scored_by == case.judges and case.side is None


@pytest.mark.parametrize("maneuvers", [("lane_follow",), ("lane_change_left", "lane_change_right")])
def test_a_lane_change_without_exactly_one_side_has_none(maneuvers):
    tags = ["label:lane_change", "difficulty:lane_change=normal"]
    [case], _ = tagged_cases([*tags, *(f"ego_maneuver:{m}" for m in maneuvers)], JUDGES)
    assert case.side is None


def test_the_turn_indicator_is_scored_beside_margin_only():
    validate_tagged_judges(["margin", "lane_goal", "turn_indicator_on"])
    with pytest.raises(ValueError, match="Pair turn_indicator_on with margin"):
        validate_tagged_judges(["yield_crossing", "turn_indicator_on"])
