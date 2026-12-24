"""Closed-loop cases from a recorded Scene's case tags: which judge scores it, and its scenario.

The tags are the closed-loop case tags: ``label:<label>``,
``difficulty:<label>=<level>``, ``episode_start_ns:<ns>``, ``episode_end_ns:<ns>``,
``ignored_track_id:<id>``, ``trailing_vehicle:true``, ``lead_departure_ns:<ns>`` and
``ego_maneuver:<maneuver>``.

| label | judge | kind | also |
|---|---|---|---|
| lane_change | margin | lane_change | ``lane_goal``; ``every_road_user`` when easy |
| object_avoidance | margin | avoidance | ``lane_goal``; ``every_road_user`` when easy, else ``trailing_vehicle`` |
| pull_out | margin | pull_out | ``lane_goal`` |
| pedestrian_yield | yield_crossing | pedestrian_yield | |
| vehicle_yield | yield_crossing | vehicle_yield | |
| departure_with_lead_vehicle | lead_departure | departure_with_lead_vehicle | ``lead_departure_ns`` |

A lane change, an avoidance and a pull-out are also scored on their turn indicator
(``turn_indicator_on``) when the job has that evaluator; it never decides a verdict. A lane
change takes its side from its ``ego_maneuver`` tag, ``lane_change_left`` or
``lane_change_right``: without one, or with both, it has no side and so no score.

A label is judged only with its difficulty level, easy or normal; one without a
level or with another (hard: no rule for it yet) is left unjudged. A Scene may
start before its episode (the model's history context): ``start_row`` is its
first row at or after the episode start (within one row interval of it), where
the judges start the window, and ``window_rows`` counts the rows from there to
the first row at or after the episode end (the end is left out). The window
must contain at least one recorded row. A Scene without
a row at its episode start, or whose last row is more than one row interval
before its episode end (a row of the episode missing), is refused. A Scene with
two labels for one judge keeps the first in the table's order.
``trailing_vehicle`` belongs to an avoidance (the margin judge takes it for no
other kind), and an easy avoidance has none (``every_road_user``: no road user
interacts with the ego): one tagged with it is refused.
A departure behind a lead vehicle requires ``lead_departure_ns``, the time the lead
vehicle set off on the Scene's clock. Its judge reads no track IDs. If the Scene
has an ``ignored_track_id``, another eligible label must use track IDs, even if
the current job omits that label's judge.
"""

from __future__ import annotations

from collections.abc import Collection, Iterable, Mapping
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any

import numpy as np
from t4scene import T4Scene
from t4scene.data.array_ops import to_numpy

from e2e_devkit.data.scene_times import scene_step_ns

if TYPE_CHECKING:
    from e2e_devkit.evaluation.evaluators.turn_indicator_on.evaluator import (
        TurnIndicatorOnReference,
    )

    from .recorded import JoinedRun

#: The judge and its scenario kind for each label a judge scores, in the table's order.
JUDGED = {
    "lane_change": ("margin", "lane_change"),
    "object_avoidance": ("margin", "avoidance"),
    "pull_out": ("margin", "pull_out"),
    "pedestrian_yield": ("yield_crossing", "pedestrian_yield"),
    "vehicle_yield": ("yield_crossing", "vehicle_yield"),
    "departure_with_lead_vehicle": ("lead_departure", "departure_with_lead_vehicle"),
}
#: The difficulty levels the judges have rules for.
JUDGED_LEVELS = ("easy", "normal")
#: Labels also judged on their lane goal, at every judged level.
LANE_GOAL_LABELS = frozenset({"lane_change", "object_avoidance", "pull_out"})
#: Labels whose easy level counts every road user in margin (no road user interacts with the ego).
EVERY_ROAD_USER_LABELS = frozenset({"lane_change", "object_avoidance"})
#: Labels also scored on their turn indicator.
TURN_INDICATOR_LABELS = frozenset({"lane_change", "object_avoidance", "pull_out"})
#: The ``ego_maneuver`` tags that give a lane change its side.
LANE_CHANGE_SIDES = {"lane_change_left": "left", "lane_change_right": "right"}


@dataclass(frozen=True)
class Case:
    """One eligible label. Only the selected judge needs its scenario parameters."""

    label: str
    difficulty: str
    judge: str
    tags: Mapping[str, set[str]]
    ignored_track_ids: tuple[str, ...]

    @property
    def judges(self) -> tuple[str, ...]:
        """The primary judge and any additional verdict required by this scenario."""
        if self.label in LANE_GOAL_LABELS:
            return self.judge, "lane_goal"
        return (self.judge,)

    @property
    def scored_by(self) -> tuple[str, ...]:
        """Every evaluator that scores this case: its judges, then those that decide no verdict."""
        if self.label in TURN_INDICATOR_LABELS:
            return *self.judges, "turn_indicator_on"
        return self.judges

    @property
    def side(self) -> str | None:
        """A lane change's side, "left" or "right" (None: another move, or not exactly one side tag)."""
        if self.label != "lane_change":
            return None
        tags = self.tags.get("ego_maneuver", set())
        sides = [side for tag, side in LANE_CHANGE_SIDES.items() if tag in tags]
        return sides[0] if len(sides) == 1 else None

    def scenario(self, scene_id: str, *, rows_ns: np.ndarray, interval_ns: int) -> dict:
        """Validate the episode and the fields read by this judge only."""

        def time_ns(key: str) -> int:
            """Read one timestamp on the recording clock."""
            if len(self.tags[key]) != 1:
                raise ValueError(f"Scene {scene_id!r} has conflicting {key} tags")
            (value,) = self.tags[key]
            try:
                timestamp = int(value)
            except ValueError:
                raise ValueError(f"{key} tag must be an integer, not {value!r}") from None
            if not -(2**63) <= timestamp < 2**63:
                raise ValueError(f"{key} tag exceeds int64 nanoseconds")
            return timestamp

        if "episode_start_ns" not in self.tags or "episode_end_ns" not in self.tags:
            raise ValueError(f"Scene {scene_id!r} has no episode_start_ns/episode_end_ns tags")
        start = time_ns("episode_start_ns")
        end = time_ns("episode_end_ns")
        start_row = int(np.searchsorted(rows_ns, start))
        if start_row == len(rows_ns) or int(rows_ns[start_row]) - start >= interval_ns:
            raise ValueError(f"Scene {scene_id!r} has no row at its episode start")
        end_row = int(np.searchsorted(rows_ns, end))
        if end_row <= start_row:
            raise ValueError(f"Scene {scene_id!r} has no recorded row in episode [{start}, {end})")
        if end - int(rows_ns[-1]) > interval_ns:
            raise ValueError(f"Scene {scene_id!r} ends before its episode end")
        kind = JUDGED[self.label][1]
        scenario: dict = {"kind": kind, "start_row": start_row, "window_rows": end_row - start_row}
        if self.judge == "lead_departure":
            if "lead_departure_ns" not in self.tags:
                raise ValueError(f"Scene {scene_id!r} has no lead_departure_ns tag")
            scenario["lead_departure_ns"] = time_ns("lead_departure_ns")
            if self.ignored_track_ids:
                raise ValueError(
                    f"Scene {scene_id!r}: no judged case reads its ignored_track_id tags"
                    " (a departure behind a lead vehicle reads none)"
                )
        else:
            scenario["ignored_track_ids"] = list(self.ignored_track_ids)
        trailing = self.tags.get("trailing_vehicle")
        if self.judge == "margin" and trailing and trailing != {"true"}:
            raise ValueError("trailing_vehicle tag must be true")
        if "lane_goal" in self.judges:
            scenario["lane_goal"] = True
        if self.difficulty == "easy" and self.label in EVERY_ROAD_USER_LABELS:
            if kind == "avoidance" and trailing:
                raise ValueError(f"Scene {scene_id!r}: an easy avoidance has no trailing vehicle")
            scenario["every_road_user"] = True
        elif kind == "avoidance":
            scenario["trailing_vehicle"] = bool(trailing)
        return scenario


def tagged_cases(tags: Iterable[str], judges: Collection[str]) -> tuple[list[Case], list[str]]:
    """Select at most one label per judge before loading or validating its evidence."""
    labels, difficulty, ignored = [], {}, set()
    values: dict[str, set[str]] = {}
    for tag in tags:
        key, _, value = tag.partition(":")
        if key == "label":
            labels.append(value)
        elif key == "difficulty":
            label, _, raw_level = value.partition("=")
            difficulty[label] = raw_level
        elif key == "ignored_track_id":
            ignored.add(value)
        elif key in (
            "episode_start_ns",
            "episode_end_ns",
            "lead_departure_ns",
            "trailing_vehicle",
            "ego_maneuver",
        ):
            values.setdefault(key, set()).add(value)

    order = list(JUDGED)
    selected: dict[str, str] = {}
    unjudged = []
    for label in sorted(
        labels, key=lambda name: order.index(name) if name in JUDGED else len(order)
    ):
        level = difficulty.get(label)
        if label not in JUDGED:
            unjudged.append(label)
        elif level is None:
            unjudged.append(f"{label} (no difficulty level)")
        elif level not in JUDGED_LEVELS:
            unjudged.append(f"{label} (level {level!r} is not judged)")
        elif (judge := JUDGED[label][0]) in selected:
            unjudged.append(label)
        else:
            selected[judge] = label

    # A lead departure reads no track IDs. A sibling judge can still own them.
    ids = tuple(sorted(ignored))
    cases = []
    for judge, label in selected.items():
        if judge not in judges:
            unjudged.append(f"{label} (no {judge})")
            continue
        tracks = () if judge == "lead_departure" and len(selected) > 1 else ids
        cases.append(Case(label, difficulty[label], judge, values, tracks))
    return cases, unjudged


def validate_tagged_judges(kinds: list[str]) -> None:
    """Require a unique, reachable evaluator for each configured tagged judge."""
    if len(set(kinds)) != len(kinds):
        raise ValueError("an evaluators file takes at most one evaluator of each type")
    supported = {judge for judge, _ in JUDGED.values()}
    if "margin" in kinds:
        supported |= {"lane_goal", "turn_indicator_on"}
    if unsupported := set(kinds) - supported:
        paired = sorted(unsupported & {"lane_goal", "turn_indicator_on"})
        hint = f"Pair {' and '.join(paired)} with margin. " if paired else ""
        raise ValueError(
            f"no tagged cases dispatch {sorted(unsupported)} in this configuration. "
            f"{hint}For plan or drive metrics use t4e2e evaluate"
        )


def _from_row(scene: T4Scene, start_row: int) -> T4Scene:
    """The Scene from `start_row` on, its rows shared, not copied."""
    rows = len(scene.timestamps_ns)
    if start_row >= rows:
        raise ValueError(f"start_row {start_row} is not one of the {rows} rows")
    return replace(scene, current_index=start_row).slice_time(start_row, rows)


def prepare_episode(
    case: Case,
    recording: T4Scene,
    executions: dict[str, T4Scene],
    evaluators: Mapping[str, Any],
) -> tuple[dict, Any, dict[str, tuple[T4Scene, JoinedRun]]]:
    """Prepare a tagged episode and join all supplied executions once."""
    from e2e_devkit.evaluation.closed_loop.lead_departure import RecordedLeadDepartureEpisode
    from e2e_devkit.evaluation.closed_loop.margin import RecordedMarginEpisode
    from e2e_devkit.evaluation.closed_loop.yielding import RecordedYieldEpisode

    kind = case.judge
    if "lane_goal" in case.judges and "lane_goal" not in evaluators:
        raise ValueError(
            "a case with a lane goal needs a lane_goal evaluator in the evaluators file"
        )
    scenario = case.scenario(
        recording.scene_metadata.scene_id,
        rows_ns=to_numpy(recording.timestamps_ns, copy_arrays=False),
        interval_ns=scene_step_ns(recording),
    )
    parameters = dict(scenario)
    start_row = parameters.pop("start_row")
    recording = _from_row(recording, start_row)
    episode: Any
    if kind == "lead_departure":
        episode = RecordedLeadDepartureEpisode(
            recording,
            window_rows=parameters["window_rows"],
            lead_departure_ns=parameters["lead_departure_ns"],
            standstill_mps=evaluators[kind].config.standstill_mps,
        )
    else:
        parameters["ignored_track_ids"] = tuple(parameters["ignored_track_ids"])
        if kind == "margin":
            episode = RecordedMarginEpisode(recording, **parameters)
        else:
            episode = RecordedYieldEpisode(
                recording,
                device=evaluators[kind].config.device,
                **parameters,
            )
    references = {}
    if "turn_indicator_on" in case.scored_by and "turn_indicator_on" in evaluators:
        references["turn_indicator_on"] = _turn_indicator_reference(case, recording, scenario)
    joined = {}
    for name, scene in executions.items():
        cut = _from_row(scene, start_row)
        joined[name] = (cut, episode.join(cut, references=references))
    return scenario, episode, joined


def _turn_indicator_reference(
    case: Case, recording: T4Scene, scenario: Mapping[str, Any]
) -> TurnIndicatorOnReference:
    """What ``turn_indicator_on`` needs of a case: its move and side, the recorded poses and the window."""
    from e2e_devkit.evaluation.closed_loop.recorded import recorded_ego
    from e2e_devkit.evaluation.evaluators.turn_indicator_on.evaluator import (
        TurnIndicatorOnReference,
    )

    poses, _ = recorded_ego(recording, what="turn_indicator_on")
    return TurnIndicatorOnReference(
        kind=scenario["kind"],
        side=case.side,
        recorded_poses=poses,
        window_rows=scenario["window_rows"],
    )
