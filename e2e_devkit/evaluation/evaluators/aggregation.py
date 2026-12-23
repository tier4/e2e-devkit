"""Aggregate case results overall and per Scene tag group."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import TYPE_CHECKING, Any, Protocol, TypedDict

from e2e_devkit.common.validation import require_string_tuple
from e2e_devkit.evaluation.base.evaluator import EvaluatorResult
from e2e_devkit.evaluation.base.result import EvaluationResult

if TYPE_CHECKING:
    from t4scene import SceneMetadata

    from e2e_devkit.evaluation.base.episode_evaluator import EpisodeEvaluator
    from e2e_devkit.evaluation.base.evaluator import Evaluator


class _Reducer(Protocol):
    """What `aggregate_groups` reads of a runner: its evaluators and their reduction."""

    @property
    def evaluators(self) -> Mapping[str, Evaluator | EpisodeEvaluator]:
        """The evaluators by name."""
        ...

    def aggregate(self, results: Sequence[EvaluationResult]) -> dict[str, dict]:
        """Reduce results by evaluator name."""
        ...


class GroupMetrics(TypedDict, total=False):
    """Optional tag breakdown for reports with named groups."""

    groups: dict[str, dict]
    balanced: dict[str, dict]


def macro_average(results: Sequence[EvaluatorResult]) -> dict[str, Any]:
    """Per-metric sums/counts/means; missing values are excluded, empty gives {}."""
    totals: dict[str, dict[str, float | int]] = {}
    for result in results:
        for key, value in result.metrics.items():
            if value is None:
                continue
            if not math.isfinite(value):
                raise ValueError(f"nonfinite metric: {key}")
            item = totals.setdefault(key, {"sum": 0.0, "count": 0})
            item["sum"] += value
            item["count"] += 1
    for item in totals.values():
        item["mean"] = item["sum"] / item["count"]
    return totals


def reduction_input(
    evaluator: Evaluator | EpisodeEvaluator, value: EvaluatorResult
) -> EvaluatorResult:
    """Avoid retaining per-frame arrays for a reducer that reads only scalar metrics."""
    if value.diagnostics and evaluator.aggregate is macro_average:
        return replace(value, diagnostics={})
    return value


def release_diagnostics(
    evaluators: Mapping[str, Evaluator | EpisodeEvaluator], result: EvaluationResult
) -> None:
    """Drop unneeded arrays from a job-owned result once all detail consumers finish."""
    for name, value in result.evaluators.items():
        result.evaluators[name] = reduction_input(evaluators[name], value)


def aggregate_groups(
    evaluation: _Reducer,
    groups: Mapping[str, Sequence[EvaluationResult]],
    prefixes: Sequence[str],
) -> GroupMetrics:
    """Reduce caller-defined groups and optionally balance the means of each tag prefix."""
    reduced = {label: evaluation.aggregate(results) for label, results in groups.items()}
    report: GroupMetrics = {"groups": reduced}
    if prefixes:
        report["balanced"] = balanced_means(reduced, evaluation.evaluators, prefixes)
    return report


def tag_prefixes(values: object) -> tuple[str, ...]:
    """Validate the tag dimensions shared by online and replay reports."""
    prefixes = require_string_tuple(values, "tag_groups")
    if any(":" in prefix for prefix in prefixes):
        raise ValueError("tag_groups are tag prefixes without ':'")
    return prefixes


def tag_groups(
    metadata: SceneMetadata | None, prefixes: Sequence[str], *, case_tags: Sequence[str] = ()
) -> list[str]:
    """Group by distinct Scene and case labels. Only the Scene supplies vehicle_id."""
    if metadata is None and not case_tags:
        return []
    tags = metadata.tags if metadata is not None else ()
    if case_tags:
        tags = (*tags, *case_tags)
    groups = []
    for prefix in prefixes:
        if prefix == "vehicle":
            vehicle_id = metadata.vehicle_id if metadata is not None else None
            groups.append(f"vehicle:{vehicle_id or 'none'}")
            continue
        key = f"{prefix}:"
        found = [tag for tag in tags if tag.startswith(key) and tag != key]
        groups.extend(found or [f"{prefix}:none"])
    return list(dict.fromkeys(groups))


def balanced_means(
    reduced: Mapping[str, Mapping[str, Any]],
    evaluators: Mapping[str, Evaluator | EpisodeEvaluator],
    prefixes: Sequence[str],
) -> dict[str, dict]:
    """For each tag prefix, the unweighted mean over its groups of each group's mean.

    ``<prefix>:none`` (cases with no such tag) is not a class and is left out. Only
    evaluators that reduce with ``macro_average`` take part: their group values are
    per-case means. Every other evaluator owns its reduction, so none is made up here.
    """

    balanced = {}
    for prefix in prefixes:
        groups = [g for g in reduced if g.startswith(f"{prefix}:") and g != f"{prefix}:none"]
        per_evaluator = {}
        for name, evaluator in evaluators.items():
            if evaluator.aggregate is not macro_average:
                continue
            means: dict[str, list[float]] = {}
            for group in groups:
                for metric, item in reduced[group].get(name, {}).items():
                    means.setdefault(metric, []).append(item["mean"])
            if means:
                per_evaluator[name] = {
                    metric: {"mean": sum(values) / len(values), "groups": len(values)}
                    for metric, values in means.items()
                }
        if per_evaluator:
            balanced[prefix] = per_evaluator
    return balanced
