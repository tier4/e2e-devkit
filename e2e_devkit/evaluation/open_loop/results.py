"""Model-independent Scene case records and evaluator reports."""

from __future__ import annotations

import json
import logging
import os
import re
from collections import defaultdict
from collections.abc import Iterable, Iterator, Mapping, Sequence
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

from e2e_devkit.common.artifact_io import atomic_file, fingerprint, stamp
from e2e_devkit.common.timestamps import ns_to_s
from e2e_devkit.evaluation.base.evaluator import EvaluatorResult
from e2e_devkit.evaluation.base.result import EvaluationResult
from e2e_devkit.evaluation.evaluators.aggregation import aggregate_groups, macro_average
from e2e_devkit.evaluation.runtime.artifacts import decode, encode

if TYPE_CHECKING:
    from e2e_devkit.evaluation.runner import EvaluationRunner

CASES = "cases.jsonl"

logger = logging.getLogger(__name__)


def _line(payload: Mapping[str, Any]) -> str:
    """`payload` as one compact JSON Lines line."""
    return json.dumps(payload, sort_keys=True, allow_nan=True) + "\n"


def _last_records(path: str | Path) -> dict[str, dict[str, Any]]:
    """The records of the JSON Lines file ``path`` by case ID, the last line of a case winning.

    A last line without its newline (cut off by an interrupted write) is left out with a warning.
    Any other malformed line is refused.
    """
    lines = Path(path).read_text(encoding="utf-8").split("\n")
    if lines[-1]:
        logger.warning("%s: left out its incomplete last line (an interrupted write)", path)
    return {record["case_id"]: record for record in map(json.loads, lines[:-1])}


def case_records(rank_directory: str | Path) -> dict[str, dict[str, Any]]:
    """The case records of one rank's `cases.jsonl`, by case ID, the last line of a case winning."""
    return _last_records(Path(rank_directory) / CASES)


class ResultWriter:
    """One rank's case records: a JSON Lines file to which ``flush`` appends the pending lines.

    The lines are appended in one durable write.
    """

    def __init__(self, directory: str | Path) -> None:
        self.directory = Path(directory)
        self.cases_path = self.directory / CASES
        self._images: set[str] = set()
        self._pending: list[str] = []
        self._details: defaultdict[str, dict[str, str]] = defaultdict(dict)

    def reset(self) -> None:
        """Empty this rank's case records."""
        self.directory.mkdir(parents=True, exist_ok=True)
        self.cases_path.write_bytes(b"")
        self._images.clear()
        self._details.clear()
        self._pending.clear()

    def flush(self) -> None:
        """Append the pending lines in one write and fsync it."""
        if not self._pending:
            return
        self.cases_path.parent.mkdir(parents=True, exist_ok=True)
        with self.cases_path.open("a", encoding="utf-8") as stream:
            stream.write("".join(self._pending))
            stream.flush()
            os.fsync(stream.fileno())
        self._pending.clear()

    def visualization_path(self, info: Mapping[str, Any]) -> Path:
        """Reserve a PNG name for one case selected for drawing."""
        label = info["output_name"] or info["case_id"]
        safe = re.sub(r"[^\w.-]+", "_", label).strip("._")[:120] or "case"
        name = f"{safe}__{info['frame_time_ns']}.png"
        if name in self._images:
            raise ValueError(f"duplicate artifact name: {name}")
        self._images.add(name)
        return self.directory / "visualization" / name

    def write_result(self, result: EvaluationResult, metadata: Mapping[str, Any]) -> None:
        """Serialize a score once for both durable cases and per-evaluator details."""
        payload = {
            **stamp("t4.open-loop.result", 1),
            "case_id": result.case_id,
            "passed": result.passed,
            "evaluators": encode({name: vars(value) for name, value in result.evaluators.items()}),
            "errors": result.errors,
            "logs": encode(result.logs),
            "metadata": encode({k: v for k, v in metadata.items() if k != "case_id"}),
        }
        self._pending.append(_line(payload))
        for name in result.evaluators:
            self._details[name][result.case_id] = _detail_line(name, payload)

    def finish(self) -> None:
        """Publish the last version of each case, including any visualization outcome."""
        self.flush()
        _write_detail_lines(self.directory, {k: v.values() for k, v in self._details.items()})
        self._details.clear()


def stored_results(
    records: Iterable[Mapping[str, Any]], evaluation: EvaluationRunner
) -> Iterator[tuple[EvaluationResult, Any]]:
    """Rehydrate only the scores required by each reducer when merging rank files."""
    for record in records:
        result = EvaluationResult(
            case_id=record["case_id"],
            errors=record["errors"],
            logs=record.get("logs", {}),
        )
        for name, value in record["evaluators"].items():
            result.evaluators[name] = EvaluatorResult(
                metrics=value["metrics"],
                events=value["events"],
                passed=value["passed"],
                diagnostics={}
                if evaluation.evaluators[name].aggregate is macro_average
                else decode(value.get("diagnostics", {})),
            )
        yield result, record["metadata"]


def summarize(
    records: Iterable[tuple[EvaluationResult, Mapping[str, Any]]],
    evaluation: EvaluationRunner,
    tag_prefixes: Sequence[str] = (),
) -> dict[str, Any]:
    """Group the cases; each evaluator owns the numerical reduction of its group.

    ``evaluator_counts`` states, for every configured evaluator, how many of its cases it
    ``scored``, failed on (``errors``) or got no Scene or valid plan for (``unavailable``).

    With ``tag_prefixes`` (a configuration's ``tag_groups``) the report also states
    ``balanced``: per prefix, the class-balanced mean of ``balanced_means``.
    """
    groups: defaultdict[str, list[EvaluationResult]] = defaultdict(list)
    context_coverage: dict[str, dict[str, Any]] = {}
    empty = dict.fromkeys(("completed", "errors", "passed", "failed", "unjudged"), 0)
    group_counts: defaultdict[str, dict[str, int]] = defaultdict(empty.copy)
    evaluator_counts = {
        name: {"scored": 0, "errors": 0, "unavailable": 0} for name in evaluation.evaluators
    }
    seen = set()
    for result, metadata in records:
        if result.case_id in seen:
            raise ValueError("duplicate case in aggregation")
        seen.add(result.case_id)
        verdict = result.passed
        evaluated = result.errors.keys().isdisjoint(("source", "runtime.prediction"))
        for name, counts in evaluator_counts.items():
            if name in result.evaluators:
                counts["scored"] += 1
            elif f"evaluator.{name}" in result.errors:
                counts["errors" if evaluated else "unavailable"] += 1
        labels = dict.fromkeys(("all", *metadata.get("groups", [])))
        for label in labels:
            totals = group_counts[label]
            totals["completed"] += 1
            totals["errors"] += bool(result.errors)
            totals[
                "passed" if verdict is True else "failed" if verdict is False else "unjudged"
            ] += 1
            for name, context in result.logs.get("proposal_context", {}).items():
                coverage = context_coverage.setdefault(label, {})
                if name not in coverage:
                    requirements = evaluation.evaluators[name].episode_requirements  # type: ignore[union-attr]
                    records_needed = requirements.planning_records
                    coverage[name] = {
                        "observation_interval_s": ns_to_s(records_needed.previous_interval_ns),  # type: ignore[union-attr,type-var]
                        "paired": 0,
                        "missing": 0,
                    }
                key = "missing" if context["previous_timestamp_ns"] is None else "paired"
                coverage[name][key] += 1
            if result.evaluators:
                groups[label].append(result)
    report = {
        **group_counts.get("all", empty),
        **aggregate_groups(evaluation, groups, tag_prefixes),
        "group_counts": dict(group_counts),
        "evaluator_counts": evaluator_counts,
    }
    if context_coverage:
        report["proposal_context"] = context_coverage
    return report


def _detail_line(name: str, record: Mapping[str, Any]) -> str:
    """Render one evaluator's complete evidence for this case."""
    head = {key: record[key] for key in ("case_id", "metadata", "logs")}
    return json.dumps({**head, **record["evaluators"][name]}, allow_nan=False) + "\n"


def write_details(directory: str | Path, records: Iterable[Mapping[str, Any]]) -> None:
    """Stream each evaluator's rows without retaining a second copy of merged rank data."""
    groups = defaultdict(list)
    for record in records:
        for name in record["evaluators"]:
            groups[name].append(record)
    _write_detail_lines(directory, {k: map(partial(_detail_line, k), v) for k, v in groups.items()})


def evaluator_directory(name: str) -> str:
    """Evaluator labels are display names, not trusted relative paths."""
    return name if name.replace("_", "").replace("-", "").isalnum() else fingerprint(name)


def _write_detail_lines(directory: str | Path, groups: Mapping[str, Iterable[str]]) -> None:
    """Replace evaluator JSONL files and remove details absent from this report."""
    root = Path(directory) / "details"
    current_paths = set()
    for name, lines in groups.items():
        path = root / evaluator_directory(name) / "details.jsonl"
        with atomic_file(path, mode="w") as stream:
            stream.writelines(lines)
        current_paths.add(path)
    for path in root.glob("*/details.jsonl"):
        if path not in current_paths:
            path.unlink()
