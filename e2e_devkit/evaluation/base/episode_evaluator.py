"""The evaluation contract for a whole episode (a rollout or a run of anchored plans)."""

from abc import ABC, abstractmethod
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

from t4scene import PlanningOutput, T4Scene
from t4scene.requirements import SceneRequirements

from e2e_devkit.common.validation import require_int, require_text
from e2e_devkit.data.scene_fields import requested_fields

from .evaluator import EvaluatorResult, PlannerOutputRequirements


def _key_set(keys: Iterable[str]) -> frozenset[str]:
    if isinstance(keys, str):
        raise TypeError("reference_keys must be a collection of strings")
    values = tuple(keys)
    if any(not isinstance(key, str) for key in values):
        raise TypeError("reference_keys must be a collection of strings")
    return frozenset(values)


@dataclass(frozen=True, kw_only=True)
class SimulationContext:
    """Read-only simulator facts for one attempt, even if it produced no Scene.

    Each simulator defines its own fact names, units and version. Array fields can
    borrow the simulator's buffers until scoring or export finishes.
    """

    simulator: str
    termination_reason: str | None = None
    error_code: str | None = None
    error_message: str | None = None
    facts: Mapping[str, Any] = field(default_factory=dict)
    facts_version: int = 1

    def __post_init__(self) -> None:
        """Validate metadata without copying or synchronizing any tensors."""
        require_text(self.simulator, "simulator")
        object.__setattr__(
            self, "facts_version", require_int(self.facts_version, "facts_version", minimum=1)
        )
        for name in ("termination_reason", "error_code", "error_message"):
            value = getattr(self, name)
            if value is not None:
                require_text(value, name, allow_empty=name == "error_message")
        if not isinstance(self.facts, Mapping):
            raise ValueError("facts must be a mapping")
        for key in self.facts:
            require_text(key, "fact name")

    def metadata(self) -> dict[str, Any]:
        """Expose the producer and outcome without retaining the simulator's arrays."""
        return {
            "simulator": self.simulator,
            "termination_reason": self.termination_reason,
            "error_code": self.error_code,
            "error_message": self.error_message,
            "facts_version": self.facts_version,
        }


@dataclass(frozen=True, kw_only=True)
class SimulationContextRequirements:
    """An empty request accepts any simulator. Specific facts belong to a versioned producer."""

    simulator: str | None = None
    required_facts: frozenset[str] = frozenset()
    facts_version: int = 1

    def __post_init__(self) -> None:
        """Prevent unrelated simulators from interpreting one another's fields."""
        object.__setattr__(self, "required_facts", _key_set(self.required_facts))
        if self.required_facts and self.simulator is None:
            raise ValueError("required_facts need a simulator")
        if self.simulator is not None:
            require_text(self.simulator, "simulator")
        object.__setattr__(
            self, "facts_version", require_int(self.facts_version, "facts_version", minimum=1)
        )

    def exclusion(self, context: SimulationContext | None) -> tuple[str, str] | None:
        """Distinguish a different simulator from missing or incompatible evidence."""
        if context is None:
            return "unavailable", "requires a simulation context"
        if self.simulator is not None and context.simulator != self.simulator:
            return "not_applicable", f"requires simulator {self.simulator}"
        if self.required_facts and context.facts_version != self.facts_version:
            return "unavailable", f"requires {self.simulator} facts version {self.facts_version}"
        missing = self.required_facts.difference(context.facts)
        if missing:
            return "unavailable", f"missing simulator facts {sorted(missing)}"
        return None


@dataclass(frozen=True, kw_only=True)
class PlanningRecord:
    """One planning decision anchored on the execution timeline, in nanoseconds.

    timestamp_ns uses the executed Scene's clock when present. planning_scene is
    the retained actual planner input, not reconstructed counterfactual input.
    Records are chronological; consumers validate clock/frame alignment and needed
    fields. Neither a final plan nor the executed trajectory replaces this history.
    """

    timestamp_ns: int
    planning_scene: T4Scene | None = None
    planner_output: PlanningOutput | None = None


@dataclass(frozen=True, kw_only=True)
class EpisodeEvaluatorInput:
    """Evidence for one sequence evaluation, borrowed read-only.

    A short open-loop sequence may supply only planning_records. Each record pairs
    an actual planning input with its prediction; recorded ego history does not
    replace earlier model predictions. The evaluator defines the required planning
    interval, predecessor coverage and which records contribute scored results.

    executed_scene contains the execution interval being evaluated, not just its
    final window. planning_records is optional: None means unavailable, () means an
    explicitly recorded empty decision history. It is not a list of step inputs.
    references holds payloads a runner and an evaluator agree on by name (such as
    the margin reference), borrowed read-only. Producers preserve snapshots and
    discontinuities; evaluators validate completeness for their task.
    """

    executed_scene: T4Scene | None = None
    planning_records: tuple[PlanningRecord, ...] | None = None
    references: Mapping[str, Any] = field(default_factory=dict)
    simulation_context: SimulationContext | None = None
    status: str | None = None


@dataclass(frozen=True, kw_only=True)
class EpisodeSceneRequirements:
    """Required fields across the full execution record, without anchor windows.

    Presence of these fields alone does not establish complete valid coverage.
    Concrete evaluators validate masks, timestamps, discontinuities and whether
    the recorded interval suffices for their metric.
    """

    fields: frozenset[str] = frozenset()

    def __post_init__(self) -> None:
        object.__setattr__(self, "fields", requested_fields(self.fields))


@dataclass(frozen=True, kw_only=True)
class PlanningRecordRequirements:
    """Fields of each decision and the optional spacing to its predecessor.

    The runner supplies the nearest match within the frame tolerance when available.
    The evaluator decides whether an absent predecessor makes a metric unavailable.
    """

    previous_interval_ns: int | None = None

    planning_scene: SceneRequirements | None = None
    planner_output: PlannerOutputRequirements | None = None


@dataclass(frozen=True, kw_only=True)
class EpisodeEvaluatorRequirements:
    """Dependencies for a related sequence, separate from anchored step requirements.

    Open-loop sequence metrics may require only planning_records, without execution
    evidence. The concrete evaluator documents and validates record
    spacing, predecessor coverage, missing evidence and the scored interval.

    executed_scene requests a complete execution record with these blocks. Its
    requirements are independent of the Scene anchor; evaluators check coverage.
    planning_records requests an explicitly available decision history, whose
    completeness and individual records must be checked by the concrete evaluator.
    reference_keys names the payloads the evaluator reads from the input's references.
    """

    executed_scene: EpisodeSceneRequirements | None = None
    planning_records: PlanningRecordRequirements | None = None
    reference_keys: frozenset[str] = frozenset()
    simulation_context: SimulationContextRequirements | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "reference_keys", _key_set(self.reference_keys))


class EpisodeEvaluator(ABC):
    """Evaluate related planning decisions or an execution sequence, one `evaluate_episode`
    call per sequence.

    A sequence can be a short open-loop planning window or a closed-loop rollout.
    Its required duration and completeness belong to the concrete metric.
    Planning records used only as predecessor context are not scored observations.
    Per-anchor diagnostics identify their timestamps/sample IDs and availability;
    unavailable values must not become zero-valued observations in aggregation.

    An implementation may compute over arrays directly or privately replay records;
    the base performs no implicit slicing, resampling or reconstruction of plans.
    Runners read `episode_requirements` before starting and never silently fall back.
    Concrete class documentation specifies inputs, output names and units, verdicts,
    diagnostic schemas and aggregation rules; constructor options decide terminal
    verdict conditions. Concrete implementations validate empty/interrupted episodes,
    discontinuities, completeness and references, and document deduplication/time
    weighting.
    """

    reference: ClassVar[bool]
    """Whether the evaluator reads the recorded (human) ego future or drive.

    Its verdict then depends on what the recorded driver did after the anchor, not only on the
    plan and the scene. Every concrete evaluator sets it; ``builders.reads_reference`` answers by
    type.
    """

    takes_device: ClassVar[bool] = True
    """Whether the evaluator's configuration takes a ``device`` setting.

    One that does not runs on the CPU and says why beside it. A tool that sets every evaluator's
    device leaves it as it is.
    """

    @property
    @abstractmethod
    def episode_requirements(self) -> EpisodeEvaluatorRequirements:
        """The evidence one sequence needs."""

    @abstractmethod
    def evaluate_episode(self, inputs: EpisodeEvaluatorInput) -> EvaluatorResult:
        """Score a supplied sequence independently of prior calls on this instance."""

    def evaluate_batch(self, inputs: Sequence[EpisodeEvaluatorInput]) -> list[EvaluatorResult]:
        """Score independent sequences in input order. Metrics may vectorize this operation."""
        return [self.evaluate_episode(item) for item in inputs]

    @abstractmethod
    def aggregate(self, results: Sequence[EvaluatorResult]) -> dict[str, Any]:
        """Summarize independent sequence results.

        Document fields, units, denominators, missing values and empty-input behavior
        alongside the concrete evaluator. Return JSON-compatible values. Callers
        supply final results of one configuration/scope, not averages of worker
        summaries. Errors and missing-case counts are tool-owned.
        """


def judged(results: Sequence[EvaluatorResult]) -> tuple[list[EvaluatorResult], dict[str, Any]]:
    """The results with a verdict, and the counts an episode verdict summary starts from.

    An episode without a verdict is not counted. The counts are ``num_episodes``, ``num_passed``
    and ``success_rate_percent`` (None without episodes).
    """
    episodes = [result for result in results if result.passed is not None]
    passed = sum(bool(result.passed) for result in episodes)
    return episodes, {
        "num_episodes": len(episodes),
        "num_passed": passed,
        "success_rate_percent": 100.0 * passed / len(episodes) if episodes else None,
    }
