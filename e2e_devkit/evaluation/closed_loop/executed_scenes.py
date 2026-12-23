"""Judge stored executed Scenes against their recordings, as the recordings' case tags say.

Each recorded Scene's case tags (:mod:`evaluation.closed_loop.cases`) choose its judges and
their scenarios: lane changes, avoidances and pull-outs go to the margin evaluator and the
lane goal, pedestrian and vehicle yields to the yield
evaluator, departures behind a lead vehicle to the lead-departure evaluator; a case whose
judge is not given is listed as unjudged. With a ``turn_indicator_on`` evaluator, lane
changes, avoidances and pull-outs are also scored on their turn indicator, which never
changes ``passed``. The recorded Scene may start
before its episode (the model's history context): the case's ``start_row`` is the row the
episode starts at, and the rows before it are cut from the recording and every run. Each
recording is prepared once (its checks, joins and reference), and every model's run of it is
joined to it and judged.
"""

from __future__ import annotations

from dataclasses import asdict
from typing import TYPE_CHECKING, Any, Mapping

from t4scene import T4Scene

from e2e_devkit.common.launch import shard
from e2e_devkit.evaluation.base.episode_evaluator import EpisodeEvaluator
from e2e_devkit.evaluation.closed_loop.cases import (
    Case,
    prepare_episode,
    tagged_cases,
    validate_tagged_judges,
)
from e2e_devkit.evaluation.evaluators.builders import evaluator_class, evaluator_settings
from e2e_devkit.evaluation.runner import EvaluationRunner

if TYPE_CHECKING:
    from e2e_devkit.evaluation.closed_loop.recorded import JoinedRun


def judge_settings(settings: Mapping[str, Any], device: str | None = None) -> dict[str, Any]:
    """Keep configured judge names and apply the requested device where supported."""
    mapping = evaluator_settings(settings.get("evaluators"))
    if not mapping:
        raise ValueError("evaluators are required")
    kinds = [spec["type"] for spec in mapping.values()]
    validate_tagged_judges(kinds)
    if device is not None:
        for name, spec in mapping.items():
            judge = evaluator_class(spec["type"])
            if not issubclass(judge, EpisodeEvaluator):
                raise TypeError(f"{name}: {spec['type']} is not an episode judge")
            if judge.takes_device:
                mapping[name] = {**spec, "device": device}
    return mapping


def judge_executed_scenes(
    recorded: Any,
    executions: Mapping[str, Any],
    evaluation: EvaluationRunner,
    *,
    rank: int = 0,
    world_size: int = 1,
) -> dict[str, Any]:
    """Judge this rank's share of the recorded Scenes' cases against every execution's run.

    :param recorded: the Source of the recorded Scenes, with their case tags.
    :param executions: model name -> the Source of its executed Scenes, found by Scene ID.
    :param evaluation: the shared runner configured by :func:`judge_settings`.
    :return: ``judged`` (every judged case with its label, level, judge, scenario, the
        recording's track aliases, the runs' observations the join dropped on tracker switch
        rows and, per model, ``passed`` with the evaluator's ``result``), ``unjudged_labels``
        and ``refused`` (Scene ID -> every reason).
    """
    by_id = {
        name: (source, {source.sample_metadata(i).scene_id: i for i in range(len(source))})
        for name, source in executions.items()
    }
    judged: list[dict[str, Any]] = []
    unjudged: dict[str, list[str]] = {}
    refused: dict[str, list[str]] = {}
    for index in shard(range(len(recorded)), rank, world_size):
        metadata = recorded.sample_metadata(index)
        scene_id = metadata.scene_id
        cases, labels = tagged_cases(metadata.tags, evaluation.judges)
        if labels:
            unjudged[scene_id] = labels
        if not cases:
            continue
        # All joins compare ego shape and any route supplied by the execution.
        fields = {"ego", "route"}
        for case in cases:
            fields.update(
                evaluation.judges[case.judge].episode_requirements.executed_scene.fields  # type: ignore[union-attr]
            )
        recording = recorded.get_scene(index, fields=fields)
        runs = {
            name: source.get_scene(ids[scene_id], fields=fields)
            for name, (source, ids) in by_id.items()
            if scene_id in ids
        }
        for case in cases:
            try:
                scenario, episode, joined = prepare_episode(
                    case, recording, runs, evaluation.judges
                )
            except ValueError as reason:
                refused.setdefault(scene_id, []).append(f"{case.judge}: {reason}")
                continue
            judged.append(
                {
                    "scene_id": scene_id,
                    "label": case.label,
                    "difficulty": case.difficulty,
                    "judge": case.judge,
                    "scenario": scenario,
                    **_judge(case, episode, joined, evaluation),
                }
            )
    return {"judged": judged, "unjudged_labels": unjudged, "refused": refused}


def _judge(
    case: Case,
    episode: Any,
    joined: dict[str, tuple[T4Scene, JoinedRun]],
    evaluation: EvaluationRunner,
) -> dict[str, Any]:
    """Judge each joined run of one case with its evaluator, its lane goal when it has one, and its turn indicator when that is scored."""
    from e2e_devkit.evaluation.closed_loop.margin import scene_verdict

    kind = case.judge
    names = [evaluation.judge_names[judge] for judge in case.judges]
    signal = None
    if "turn_indicator_on" in case.scored_by and "turn_indicator_on" in evaluation.judge_names:
        signal = evaluation.judge_names["turn_indicator_on"]
        names.append(signal)
    scores = evaluation.score_batch(
        ((name, names, run.inputs) for name, (_, run) in joined.items()), fail_fast=True
    )
    aliases = episode.aliases
    models: dict[str, Any] = {}
    dropped: dict[str, Any] = {}
    for score in scores:
        name = score.case_id
        cut, run = joined[name]
        result = score.evaluators[evaluation.judge_names[kind]]
        goal_result = (
            score.evaluators[evaluation.judge_names["lane_goal"]]
            if "lane_goal" in case.judges
            else None
        )
        models[name] = {
            "passed": (
                scene_verdict(result, goal_result, easy=case.difficulty == "easy")
                if kind == "margin"
                else result.passed
            ),
            "result": asdict(result),
            **({} if goal_result is None else {"lane_goal": asdict(goal_result)}),
            **({} if signal is None else {"turn_indicator_on": asdict(score.evaluators[signal])}),
        }
        dropped[name] = [
            {
                "track_id": track_id,
                "owner": aliases.get(track_id, track_id),
                "tick": tick,
                "timestamp_ns": int(cut.timestamps_ns[tick]),
            }
            for track_id, tick in run.dropped_switch_rows
        ]
    described: dict[str, Any] = {}
    if kind == "yield_crossing":
        pick = episode.pick
        described["pick"] = {
            "target_track_ids": list(pick.target_track_ids),
            "final_track_id": pick.final_track_id,
            "reasons": {track_id: list(rules) for track_id, rules in pick.reasons.items()},
            "track_aliases": dict(pick.track_aliases),
        }
    return {**described, "aliases": aliases, "dropped_switch_rows": dropped, "models": models}
