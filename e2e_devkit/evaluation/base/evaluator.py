"""The evaluation contract for one anchored input: what an evaluator needs, what it is
given, and what it returns. Independent of open- or closed-loop execution."""

from abc import ABC, abstractmethod
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, ClassVar

from t4scene import PlanningOutput, T4Scene
from t4scene.requirements import SceneRequirements

from e2e_devkit.common.timestamps import ns_to_s
from e2e_devkit.common.validation import require_float


def validated_span_s(value: object) -> float | None:
    """Use the evaluator horizon by default, or a positive finite duration in seconds."""
    if value is None:
        return None
    return require_float(value, "span_s", minimum=0, inclusive=False)


@dataclass(frozen=True, kw_only=True)
class PlannerOutputRequirements:
    """A supplied ego plan always has poses; its other fields are optional.

    Evaluators declare minimum coverage before a plan can become sequence context.
    """

    turn_indicator: bool = False
    minimum_horizon_ns: int | None = None

    def validate(self, output: PlanningOutput | None) -> None:
        """Check required fields before grouping decisions for batch scoring."""
        if output is None:
            raise ValueError("missing planner output")
        if self.turn_indicator and output.turn_indicator is None:
            raise ValueError("missing predicted turn indicator")
        if self.minimum_horizon_ns is not None:
            from e2e_devkit.data.plans import plan_horizon_ns

            if plan_horizon_ns(output) < self.minimum_horizon_ns:
                raise ValueError(f"plan must cover {ns_to_s(self.minimum_horizon_ns):g}s")


@dataclass(frozen=True, kw_only=True)
class EvaluatorRequirements:
    """None means that input is not required, not that it must be absent.

    Tools use declarations to prepare evidence. No source IO, resampling or
    automatic repair is performed by the shared evaluator layer.
    """

    planning_scene: SceneRequirements | None = None
    planner_output: PlannerOutputRequirements | None = None
    executed_scene: SceneRequirements | None = None


@dataclass(frozen=True, kw_only=True)
class EvaluatorInput:
    """Borrowed read-only evidence; absent inputs are explicitly None.

    planning_scene retains the Scene at planner_output's decision anchor. In
    recorded-reference scoring it may include future evidence withheld from the
    planner: producers must cut public fields and model_data to history/current
    before inference. In simulation it is the actual planning input retained before
    advancement. executed_scene describes actual execution,
    never the predicted trajectory or a recorded counterfactual future. Its window
    and anchor may differ from planning_scene; consumers validate alignment.

    Producers must preserve retained snapshots when advancing a simulator. Offline
    replay of planning decisions needs one anchored input per decision; a single
    PlanningOutput cannot represent an entire episode's prediction sequence.
    """

    planning_scene: T4Scene | None = None
    planner_output: PlanningOutput | None = None
    executed_scene: T4Scene | None = None
    #: The time in seconds after the anchor this decision is judged over (the span its case was
    #: selected for), positive and finite; None judges it over each evaluator's own horizon.
    span_s: float | None = None


@dataclass(frozen=True)
class EvaluatorResult:
    """Result for one independent evaluation or a related sequence.

    evaluate and evaluate_episode return the same type; callers keep the scope rather
    than inferring it from metric names. Concrete evaluator documentation defines scope
    and aggregation per entry point.

    metrics includes counts; names document units and the concrete evaluator owns
    aggregation semantics. Missing values are not zero. events maps detected event
    names to booleans: False is observed absence, omission is no report. These are
    facts, not stop commands or event histories; a count-only consumer may emit no
    events at all.
    Detailed traces are tool-owned.
    diagnostics holds evaluator-owned structured calculation evidence, not IO
    or rendering commands. Its keys, versions, units, clocks and coordinates
    are documented by the evaluator. Values are borrowed read-only; consumers
    must not mutate them. Persistence and visualization remain tool-owned.
    passed is tri-state: True=pass, False=fail, None=no verdict. An empty result
    is valid for an accumulating evaluator, but cannot stand in for missing
    required evidence.
    """

    metrics: dict[str, float | int | None] = field(default_factory=dict)
    events: dict[str, bool] = field(default_factory=dict)
    passed: bool | None = None
    # Evaluator-owned evidence, borrowed read-only. Each evaluator documents its
    # keys, schema version, units and coordinate/time frames next to its class.
    # Writers encode it; evaluators never choose paths or invoke visualization.
    diagnostics: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.passed is not None and type(self.passed) is not bool:
            raise ValueError("passed must be bool or None")
        if any(type(value) is not bool for value in self.events.values()):
            raise ValueError("event values must be bool")


class Evaluator(ABC):
    """Score one anchored input, possibly including a past/future Scene window.

    Each concrete evaluator lives in its own Python module. Its module/class docs
    list required inputs (including windows and validity rules), emitted metric
    names/units/meaning, event names/meaning, pass conditions, diagnostic schemas
    and configuration-dependent outputs. Explicitly state
    when no metrics or events are emitted. Algorithms and thresholds are tool-owned.

    Missing required evidence must raise; an empty result or passed=None must not
    hide invalid input. Do not mutate borrowed inputs. Runners own error reporting
    and any reaction to events; evaluators do not command the simulator.
    """

    reference: ClassVar[bool]
    """Whether the evaluator reads the recorded (human) ego future or drive.

    Its verdict then depends on what the recorded driver did after the anchor, not only on the
    plan and the scene. Every concrete evaluator sets it; ``builders.reads_reference`` answers by
    type.
    """

    case_requirements: Callable[[float | None], EvaluatorRequirements] | None = None
    """Override for metrics whose evidence depends on the per-case judgement span."""

    @property
    @abstractmethod
    def requirements(self) -> EvaluatorRequirements:
        """Declare the evidence needed by each independent evaluation."""

    @abstractmethod
    def evaluate(self, inputs: EvaluatorInput) -> EvaluatorResult:
        """Validate evidence and return this call's metrics, events and verdict."""

    def evaluate_batch(self, inputs: Sequence[EvaluatorInput]) -> list[EvaluatorResult]:
        """Score independent inputs, preserving their count and order.

        Batch adjacency has no temporal meaning. Override for vectorized execution;
        results must match independent evaluate calls. Inputs are borrowed read-only.
        Errors propagate: a failed call returns no partial batch, and must not encode
        failure as an empty result. Callers own error isolation/retry policy.
        """
        return [self.evaluate(item) for item in inputs]

    @abstractmethod
    def aggregate(self, results: Sequence[EvaluatorResult]) -> dict[str, Any]:
        """Summarize independent results from this evaluator/configuration.

        Return an evaluator-defined JSON-compatible mapping (finite numbers, strings,
        booleans, null, lists and string-keyed mappings). Document its fields alongside
        the concrete evaluator, including units, denominators, missing values and
        empty-input behavior. No universal mean or verdict is supplied.
        Missing metrics/None are not implicitly zero or successful observations.

        Callers choose groups and pass original results of one scope, never a mix of anchors and
        episode results or averages of worker summaries. This call must not mutate results or run
        IO. Runtime errors and expected/missing case counts remain tool-owned; do not manufacture
        EvaluatorResults for failed evaluations.
        """
