"""Evaluate cases in memory or from an indexed recording without constructing a Driver."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Iterator, Sequence
from copy import deepcopy
from dataclasses import replace
from itertools import chain, islice
from typing import Any

from t4scene import PlanningOutput, T4Scene

from e2e_devkit.common.timestamps import FRAME_MATCH_TOLERANCE_NS
from e2e_devkit.common.validation import require_int

from .base.episode_evaluator import (
    EpisodeEvaluator,
    EpisodeEvaluatorInput,
    EpisodeEvaluatorRequirements,
    PlanningRecord,
    PlanningRecordRequirements,
)
from .base.evaluator import (
    EvaluatorInput,
    EvaluatorRequirements,
    EvaluatorResult,
    validated_span_s,
)
from .base.result import EvaluationResult
from .closed_loop.cases import prepare_episode, tagged_cases, validate_tagged_judges
from .evaluators.aggregation import reduction_input
from .evaluators.builders import build_evaluators
from .recording import EvaluationCase
from .reporting import EvaluationReport, evaluation_report
from .runtime.bisect import split_on_failure
from .runtime.construction import planning_requirements, scene_error_message
from .runtime.scoring_identity import scoring_identity

#: One scored row: its result, the evaluators selected for it and the evidence (None: coverage only).
_Decided = tuple[EvaluationResult, Sequence[str], EvaluatorInput | EpisodeEvaluatorInput]
_Row = tuple[EvaluationResult, Sequence[str], EvaluatorInput | EpisodeEvaluatorInput | None]
#: A result with the evidence one evaluator scores for it.
_Scored = tuple[EvaluationResult, EvaluatorInput | EpisodeEvaluatorInput]


def _error(error: Exception) -> str:
    """Describe a failed input or evaluator in a portable report."""
    return f"{type(error).__name__}: {scene_error_message(error)}"


class _PlanningHistory:
    """Bounded decision context for a single stream, independent of evaluator lifetime."""

    def __init__(self) -> None:
        """History is kept per evaluator name, as each can require a different interval."""
        self._recording_id: str | None = None
        self._records: dict[str, deque[PlanningRecord]] = defaultdict(deque)

    def observe(self, scene: T4Scene | None) -> None:
        """Even a rejected input can mark a recording boundary."""
        recording = scene.scene_metadata.recording_id if scene is not None else None
        if recording is None or recording != self._recording_id:
            self._records.clear()
        self._recording_id = recording

    def pair(
        self,
        name: str,
        interval: int | None,
        inputs: EvaluatorInput,
        result: EvaluationResult | None,
    ) -> EpisodeEvaluatorInput:
        """The input for ``name``: this decision and the kept one nearest ``interval`` earlier.

        The decision is kept as history even when no earlier one matched, if the stream has a
        recording id. ``interval`` None means the evaluator needs no predecessor; nothing is kept.
        """
        scene = inputs.planning_scene
        timestamp = int(scene.timestamps_ns[scene.current_index])  # type: ignore[union-attr]
        current = PlanningRecord(
            timestamp_ns=timestamp,
            planning_scene=scene,
            planner_output=inputs.planner_output,
        )
        if interval is None:
            return EpisodeEvaluatorInput(planning_records=(current,))
        records = self._records[name]
        if records and timestamp <= records[-1].timestamp_ns:
            raise ValueError("sequence scoring needs chronological anchors within each recording")
        target = timestamp - interval
        while records and records[0].timestamp_ns < target - FRAME_MATCH_TOLERANCE_NS:
            records.popleft()
        previous = min(
            (r for r in records if r.timestamp_ns <= target + FRAME_MATCH_TOLERANCE_NS),
            key=lambda r: (abs(r.timestamp_ns - target), -r.timestamp_ns),
            default=None,
        )
        if self._recording_id is not None:
            records.append(current)
        if result is not None:
            result.logs.setdefault("proposal_context", {})[name] = {
                "previous_timestamp_ns": None if previous is None else previous.timestamp_ns,
                "previous_token": None
                if previous is None
                else previous.planning_scene.scene_metadata.scene_id,  # type: ignore[union-attr]
            }
        return EpisodeEvaluatorInput(
            planning_records=(current,) if previous is None else (previous, current)
        )


class EvaluationRunner:
    """Score live batches or a complete recording. One instance per live inference stream."""

    def __init__(self, evaluators: dict, *, scoring_batch_size: int = 128) -> None:
        """Build the configured metrics once, including any device-specific state."""
        self.batch_size = require_int(scoring_batch_size, "scoring_batch_size", minimum=1)
        self._config = deepcopy(evaluators)
        self.evaluators = build_evaluators(self._config)
        self.requirements: dict[str, EvaluatorRequirements | PlanningRecordRequirements] = {}
        self._by_span: dict[str, Callable[[float | None], EvaluatorRequirements]] = {}
        self._intervals: dict[str, int | None] = {}
        self.episodes: dict[str, EpisodeEvaluatorRequirements] = {}
        tagged: dict[str, str] = {}
        for name, evaluator in self.evaluators.items():
            if not isinstance(evaluator, EpisodeEvaluator):
                self.requirements[name] = planning_requirements(evaluator)
                if evaluator.case_requirements is not None:
                    self._by_span[name] = evaluator.case_requirements
                continue
            required = evaluator.episode_requirements
            if required.planning_records is not None:
                self.requirements[name] = planning_requirements(evaluator)
                self._intervals[name] = required.planning_records.previous_interval_ns
            elif required.reference_keys:
                tagged[name] = self._config[name]["type"]
            else:
                self.episodes[name] = required
        validate_tagged_judges(list(tagged.values()))
        self.judge_names = {kind: name for name, kind in tagged.items()}
        self.judges: dict[str, EpisodeEvaluator] = {
            kind: self.evaluators[name]  # type: ignore[misc]
            for kind, name in self.judge_names.items()
        }
        self.metadata_only = len(self.episodes) == len(self.evaluators) and all(
            req.executed_scene is None
            and req.simulation_context is not None
            and not req.simulation_context.required_facts
            for req in self.episodes.values()
        )
        self._live_history = _PlanningHistory()

    def scoring_identity(self) -> dict[str, Any]:
        """Identify the exact settings used to construct this runner."""
        return scoring_identity(self._config)

    def _decision(
        self,
        name: str,
        inputs: EvaluatorInput,
        history: _PlanningHistory,
        result: EvaluationResult | None,
    ) -> EvaluatorInput | EpisodeEvaluatorInput:
        """Validate a decision before it can supply context for a later score."""
        required = self.requirements[name]
        if inputs.span_s is not None and name in self._by_span:
            required = self._by_span[name](validated_span_s(inputs.span_s))
        if required.planning_scene is not None:
            required.planning_scene.validate(inputs.planning_scene)  # type: ignore[arg-type]
        if required.planner_output is not None:
            required.planner_output.validate(inputs.planner_output)
        if name in self._intervals:
            return history.pair(name, self._intervals[name], inputs, result)
        return inputs

    def score_batch(
        self,
        items: Iterable[tuple[str, Sequence[str], EvaluatorInput | EpisodeEvaluatorInput]],
        *,
        fail_fast: bool = False,
    ) -> list[EvaluationResult]:
        """Score prepared decisions or episodes in order, returning one result per input.

        Use a separate runner per live planning stream. A comparison job can require
        every model's score and propagate evaluator exceptions with fail_fast.
        """

        def validate(part: Sequence[_Decided]) -> None:
            """Check the batch without repeating model inference on a bad prediction."""
            plans = []
            for _, _, inputs in part:
                if isinstance(inputs, EpisodeEvaluatorInput):
                    continue
                scene, plan = inputs.planning_scene, inputs.planner_output
                if plan is not None:
                    if scene is not None and plan.timestamp_ns != int(
                        scene.timestamps_ns[scene.current_index]
                    ):
                        raise ValueError("plan timestamp does not match the Scene anchor")
                    plans.append(plan)
            if plans:
                PlanningOutput.validate_batch(plans)

        def invalid(row: _Decided, error: Exception) -> None:
            """Reject this prediction for every metric and for recording."""
            result, names, _ = row
            reason = _error(error)
            result.errors["runtime.prediction"] = reason
            for name in names:
                result.errors[f"evaluator.{name}"] = reason

        results: list[EvaluationResult] = []
        stream = ((EvaluationResult(case_id=key), names, inputs) for key, names, inputs in items)
        while chunk := list(islice(stream, self.batch_size)):
            if any(
                isinstance(item, EvaluatorInput) and item.executed_scene is not None
                for _, _, item in chunk
            ):
                raise ValueError("submit simulation evidence through score() or evaluate()")
            if fail_fast:
                validate(chunk)
            else:
                split_on_failure(chunk, validate, invalid)
            if self.evaluators:
                self._score_batch(chunk, self._live_history, fail_fast=fail_fast)
            results.extend(result for result, _, _ in chunk)
        return results

    def _score_batch(
        self, items: Iterable[_Row], history: _PlanningHistory, *, fail_fast: bool = False
    ) -> None:
        """Group eligible inputs by evaluator, isolating failed decisions."""
        grouped: dict[str, list] = defaultdict(list)
        for result, names, inputs in items:
            if inputs is None:
                continue  # Coverage information alone has no effect on sequence history.
            episode = isinstance(inputs, EpisodeEvaluatorInput)
            if self._intervals:
                history.observe(None if episode else inputs.planning_scene)  # type: ignore[union-attr]
            if "runtime.prediction" in result.errors:
                continue
            # An unscored anchor may still supply context for a later prediction.
            candidates: Iterable[str] = names
            if self._intervals and not episode and inputs.planner_output is not None:  # type: ignore[union-attr]
                candidates = dict.fromkeys((*names, *self._intervals))
            for name in candidates:
                selected = not self._intervals or name in names
                try:
                    if episode:
                        if not isinstance(self.evaluators[name], EpisodeEvaluator):
                            raise ValueError(f"{name} needs an anchored decision")
                        evidence = inputs
                    else:
                        evidence = self._decision(
                            name,
                            inputs,  # type: ignore[arg-type]
                            history,
                            result if selected else None,
                        )
                except Exception as error:
                    if selected:
                        if fail_fast:
                            raise
                        result.errors[f"evaluator.{name}"] = _error(error)
                else:
                    if selected:
                        grouped[name].append((result, evidence))
        for name, entries in grouped.items():
            self._score_split(name, entries, fail_fast)

    def _score_split(self, name: str, entries: Sequence[_Scored], fail_fast: bool) -> None:
        """Retry smaller batches before reporting a failure for one metric on one input."""

        def score(part: Sequence[_Scored]) -> None:
            """Commit one result per input after checking the batch length."""
            values = self.evaluators[name].evaluate_batch([inputs for _, inputs in part])  # type: ignore[misc]
            if len(values) != len(part):
                raise ValueError("expected one result per evaluator input")
            for (result, _), value in zip(part, values, strict=True):
                result.evaluators[name] = value

        def fail(entry: _Scored, error: Exception) -> None:
            """Keep sibling evaluators available for a failed input."""
            result, _ = entry
            result.errors[f"evaluator.{name}"] = _error(error)

        if fail_fast:
            score(entries)
        else:
            split_on_failure(entries, score, fail)

    def aggregate(self, results: Iterable[EvaluationResult]) -> dict[str, dict]:
        """Pool scored observations by name, preserving each metric's reduction policy."""
        scores: dict[str, list[EvaluatorResult]] = defaultdict(list)
        for result in results:
            for name, value in result.evaluators.items():
                scores[name].append(reduction_input(self.evaluators[name], value))
        return {name: self.evaluators[name].aggregate(values) for name, values in scores.items()}

    def _episodes(self, case: EvaluationCase) -> Iterator[_Row]:
        """Yield a drive or simulator attempt and each independent tagged judgement."""
        scene = case.executed_scene
        if self.episodes:
            result = EvaluationResult(case_id=case.case_id)
            context = case.simulation_context
            names = []
            for name, required in self.episodes.items():
                request = required.simulation_context
                if request is not None and (exclusion := request.exclusion(context)):
                    key, reason = exclusion
                    result.logs.setdefault(key, {})[name] = reason
                    continue
                if required.executed_scene is not None and scene is None:
                    result.logs.setdefault("unavailable", {})[name] = "requires an executed Scene"
                    continue
                names.append(name)
            if self.metadata_only and context is not None and context.facts:
                context = replace(context, facts={})
            inputs = None
            if names:
                inputs = EpisodeEvaluatorInput(
                    executed_scene=None if self.metadata_only else scene,
                    simulation_context=context,
                    status=case.status,
                )
            yield result, names, inputs
        if not self.judge_names:
            return
        reference = case.reference_scene
        result = EvaluationResult(case_id=case.case_id)
        tags = reference.scene_metadata.tags if reference is not None else ()
        cases, unjudged = tagged_cases(tags, self.judges)
        if not cases and not unjudged:
            result.logs["unavailable"] = dict.fromkeys(
                self.judge_names.values(), "requires a tagged reference Scene"
            )
            yield result, (), None
            return
        applicable = {kind for item in cases for kind in item.judges}
        for kind in self.judge_names.keys() - applicable:
            result.logs.setdefault("not_applicable", {})[self.judge_names[kind]] = (
                "not selected by reference Scene tags"
            )
        if not cases:
            yield result, (), None
        for i, item in enumerate(cases):
            if i:
                result = EvaluationResult(case_id=case.case_id)
            result.logs["label"] = item.label
            names = [self.judge_names[k] for k in item.judges if k in self.judge_names]
            if scene is None:
                result.logs["unavailable"] = dict.fromkeys(names, "requires an executed Scene")
                yield result, (), None
                continue
            try:
                if scene.scene_metadata.scene_id != reference.scene_metadata.scene_id:  # type: ignore[union-attr]
                    raise ValueError("tagged reference and execution Scene IDs differ")
                _, _, joined = prepare_episode(
                    item,
                    reference,  # type: ignore[arg-type]
                    {"run": scene},
                    self.judges,
                )
            except Exception as error:
                for name in names:
                    result.errors[f"evaluator.{name}"] = str(error)
                yield result, (), None
            else:
                yield result, names, joined["run"][1].inputs

    def _decisions(self, case: EvaluationCase) -> Iterator[_Row]:
        """Expose each decision's timestamp and the reason any metric cannot run."""
        result = EvaluationResult(case_id=case.case_id)
        requirements = self.requirements
        if case.excluded_evaluators:
            requirements = requirements.copy()
            for name in case.excluded_evaluators:
                if name in requirements:
                    del requirements[name]
                    result.logs.setdefault("not_applicable", {})[name] = (
                        "excluded by the recorded case policy"
                    )
        drive = case.executed_scene
        plans = case.planning_outputs.outputs if case.planning_outputs is not None else ()
        reason = "requires an in-window planning decision"
        if "scene" in case.errors:
            plans = ()
        elif plans and drive is None:
            scene = case.reference_scene
            if case.simulation_context is not None or "simulation_context" in case.errors:
                reason = "simulation has no executed Scene"
                plans = ()
            elif (
                len(plans) != 1
                or scene is None
                or plans[0].timestamp_ns != int(scene.timestamps_ns[scene.current_index])
            ):
                result.errors["planning_outputs"] = (
                    "one plan must match the reference window anchor"
                )
                plans = ()
        elif plans:
            views = case.observations(result.errors)

        yielded = False
        for plan in plans:
            stamp = plan.timestamp_ns
            if drive is not None and stamp < drive.timestamps_ns[0]:
                continue  # Warm-up plans can still be held by the controller.
            if yielded:
                result = EvaluationResult(case_id=case.case_id)
            yielded = True
            result.logs["timestamp_ns"] = int(stamp)
            scene = case.reference_scene if drive is None else views.get(stamp)
            names = []
            for name, required in requirements.items():
                if drive is not None and stamp > drive.timestamps_ns[-1]:
                    reason = "decision beyond recorded execution coverage"
                elif drive is not None and (
                    self.evaluators[name].reference
                    or (
                        required.planning_scene is not None
                        and required.planning_scene.future_frames > 0
                    )
                ):
                    reason = "requires a recorded reference window at the prediction anchor"
                elif "span_s" in case.errors and name in self._by_span:
                    reason = case.errors["span_s"]
                elif scene is None and required.planning_scene is not None:
                    reason = "missing original planning observation"
                else:
                    names.append(name)
                    continue
                result.logs.setdefault("unavailable", {})[name] = reason
            yield (
                result,
                names,
                EvaluatorInput(planning_scene=scene, planner_output=plan, span_s=case.span_s),
            )
        if not yielded:
            if requirements:
                result.logs["unavailable"] = dict.fromkeys(requirements, reason)
            yield result, (), EvaluatorInput(planning_scene=case.reference_scene)

    def score(self, cases: Iterable[EvaluationCase]) -> Iterator[EvaluationResult]:
        """Stream raw decisions and episodes in input order, with fresh history per call.

        A case can yield multiple results, including coverage for missing evidence.
        Use reader.attempts() for index-only scoring without Scene metadata.
        """
        if not self.evaluators:
            raise ValueError("evaluators are required")
        history = _PlanningHistory()
        seen: dict[str, None] = {}
        pending: list[_Row] = []
        slots = 0

        def flush() -> Iterator[EvaluationResult]:
            """Score the bounded batch without encoding or discarding diagnostics."""
            nonlocal slots
            if pending:
                self._score_batch(pending, history)
                for result, _, _ in pending:
                    yield result
                pending.clear()
                slots = 0

        for case in cases:
            if case.case_id in seen:
                raise ValueError(f"duplicate case id {case.case_id}")
            seen[case.case_id] = None
            reset = self._intervals and (
                case.executed_scene is not None
                or case.simulation_context is not None
                or not case.errors.keys().isdisjoint(
                    {"scene", "reference", "source_index", "recording", "simulation_context"}
                )
            )
            if reset:
                yield from flush()
                history = _PlanningHistory()
            scene = (
                case.reference_scene if case.reference_scene is not None else case.executed_scene
            )
            context = (
                case.simulation_context.metadata() if case.simulation_context is not None else None
            )
            # A partial drive is diagnostic evidence, not a completed simulation.
            if case.status == "error" and case.simulation_context is not None:
                case = replace(
                    case,
                    executed_scene=None,
                    planning_outputs=None,
                    control_outputs=None,
                    planning_scenes=(),
                )
            rows = self._episodes(case)
            if self.requirements:
                rows = chain(rows, self._decisions(case))
            for result, names, inputs in rows:
                if case.errors:
                    result.errors.update(case.errors)
                if case.tags:
                    result.logs["case_tags"] = case.tags
                if scene is not None:
                    result.logs["scene_metadata"] = scene.scene_metadata
                if context is not None:
                    result.logs["simulation_context"] = context
                result.logs["status"] = case.status
                pending.append((result, names, inputs))
                # With planning enabled, every case supplies at least one decision row.
                # Missing drive or tag evidence must not shrink those batches.
                if inputs is None and self.requirements:
                    continue
                slots += 1
                if slots >= self.batch_size or (
                    not self.metadata_only and isinstance(inputs, EpisodeEvaluatorInput)
                ):
                    yield from flush()
            if reset:
                yield from flush()
                history = _PlanningHistory()
        yield from flush()

    def evaluate(
        self, cases: Iterable[EvaluationCase], *, tag_groups: Sequence[str] = ()
    ) -> EvaluationReport:
        """Build the default portable report from a single score stream."""
        return evaluation_report(self, cases, tag_groups=tag_groups)
