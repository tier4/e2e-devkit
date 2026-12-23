"""Case/episode results with tool-owned logs and file references."""

from dataclasses import dataclass, field
from typing import Any

from .evaluator import EvaluatorResult


@dataclass(frozen=True, kw_only=True)
class EvaluationResult:
    """Results and errors for one evaluated decision or episode.

    A row contains the evaluators selected for this decision or episode. An
    EvaluationRunner.score stream can contain multiple rows per case_id. Its logs
    identify the observation (timestamp_ns or label when present), case status,
    optional case_tags, scene_metadata and simulation_context, and reasons by evaluator
    under unavailable or not_applicable. A coverage-only row can have no scores.
    Use stage-qualified error keys (e.g. runtime.prediction, evaluator.<name>).
    logs maps names to tool-owned in-memory records: Scenes, arrays, native traces
    or file paths/URIs. Public physical Scene records use T4Scene, but not every log
    is a Scene. Consumers must agree on keys and value types with the producer;
    there is no automatic interpretation, copying or serialization.
    Use explicit keys such as executed_scene_path for persisted records. The tool
    owns key/value meanings and formats; publish a completed-file reference only
    after its write succeeds.
    Result construction performs no IO. Logs may be streamed during execution or
    written at case completion. Cross-case statistics belong to job orchestration.
    """

    case_id: str
    evaluators: dict[str, EvaluatorResult] = field(default_factory=dict)
    errors: dict[str, str] = field(default_factory=dict)
    logs: dict[str, Any] = field(default_factory=dict)

    @property
    def passed(self) -> bool | None:
        """An observed failure wins; errors prevent pass; all-metric cases are unjudged."""
        verdicts = [result.passed for result in self.evaluators.values()]
        if False in verdicts:
            return False
        if self.errors:
            return None
        return True if True in verdicts else None
