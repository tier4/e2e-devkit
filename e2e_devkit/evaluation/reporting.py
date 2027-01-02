"""Default recorded evaluation report, with optional tag breakdowns."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Callable, Iterable, Iterator, Sequence
from typing import TYPE_CHECKING, Any

from .evaluators.aggregation import (
    GroupMetrics,
    aggregate_groups,
    release_diagnostics,
    tag_prefixes,
)
from .evaluators.aggregation import tag_groups as scene_groups
from .recording import EvaluationCase, EvaluationRunReader
from .runtime.artifacts import encode

if TYPE_CHECKING:
    from .base.result import EvaluationResult


class EvaluationReport(GroupMetrics):
    """Portable case details, pooled metrics and the configuration that produced them."""

    cases: list[dict[str, Any]]
    summary: dict[str, dict[str, Any]]
    scoring_identity: dict[str, Any]


def evaluation_report(
    runner: Any,  # an EvaluationRunner, which this module's layer cannot import
    cases: Iterable[EvaluationCase] | EvaluationRunReader,
    *,
    tag_groups: Sequence[str] = (),
    on_result: Callable[[EvaluationResult], None] | None = None,
) -> EvaluationReport:
    """Build a portable report, retaining only the metric evidence required for reductions."""
    prefixes = tag_prefixes(tag_groups)
    if runner.metadata_only and not prefixes and isinstance(cases, EvaluationRunReader):
        cases = cases.attempts()
    rows: list[dict[str, Any]] = []
    groups: dict[str, list] = defaultdict(list)
    summary: dict[str, dict[str, Any]] = {
        name: {"scored": 0, "errors": 0, "unavailable": 0, "aggregate": None}
        for name in runner.evaluators
    }
    for name in runner.judge_names.values():
        summary[name]["not_applicable"] = 0

    def scores() -> Iterator[EvaluationResult]:
        """Keep case details in source order as the scorer delivers each decision or episode."""
        row: dict[str, Any] | None = None
        for result in runner.score(cases):
            logs = result.logs
            if row is None or row["id"] != result.case_id:
                row = {
                    "id": result.case_id,
                    "status": logs["status"],
                    "errors": {},
                    "evaluators": {name: [] for name in summary},
                }
                if "simulation_context" in logs:
                    row["simulation_context"] = logs["simulation_context"]
                if prefixes:
                    row["groups"] = scene_groups(
                        logs.get("scene_metadata"), prefixes, case_tags=logs.get("case_tags", ())
                    )
                rows.append(row)
            if on_result is not None:
                on_result(result)
            details = row["evaluators"]
            context = {}
            if "timestamp_ns" in logs:
                context["timestamp_ns"] = logs["timestamp_ns"]
            if "label" in logs:
                context["label"] = logs["label"]
            for name, value in result.evaluators.items():
                details[name].append(
                    {
                        **context,
                        "metrics": encode(value.metrics),
                        "passed": value.passed,
                        "events": encode(value.events) if value.events else {},
                    }
                )
                summary[name]["scored"] += 1
            for key, error in result.errors.items():
                name = key.removeprefix("evaluator.")
                if name != key and name in details:
                    details[name].append({**context, "error": error})
                    summary[name]["errors"] += 1
                else:
                    row["errors"][key] = error
            for name, reason in logs.get("unavailable", {}).items():
                details[name].append({**context, "unavailable": reason})
                summary[name]["unavailable"] += 1
            for name, reason in logs.get("not_applicable", {}).items():
                details[name].append({"not_applicable": reason})
                summary[name]["not_applicable"] = summary[name].get("not_applicable", 0) + 1
            if result.evaluators:
                if prefixes:
                    release_diagnostics(runner.evaluators, result)
                    for label in row["groups"]:
                        groups[label].append(result)
                yield result

    reduced = runner.aggregate(scores())
    breakdown: GroupMetrics = {}
    if prefixes:
        breakdown = aggregate_groups(runner, groups, prefixes)
        if reduced:
            breakdown["groups"]["all"] = reduced
    for name, values in reduced.items():
        summary[name]["aggregate"] = values
    return {
        **breakdown,
        "cases": rows,
        "summary": summary,
        "scoring_identity": runner.scoring_identity(),
    }
