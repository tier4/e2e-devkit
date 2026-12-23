"""Execution reliability across simulation attempts, independent of driving verdicts."""

from collections import Counter
from collections.abc import Sequence
from typing import Any, cast

from e2e_devkit.evaluation.base.episode_evaluator import (
    EpisodeEvaluator,
    EpisodeEvaluatorInput,
    EpisodeEvaluatorRequirements,
    SimulationContext,
    SimulationContextRequirements,
)
from e2e_devkit.evaluation.base.evaluator import EvaluatorResult


class SimulationHealthEvaluator(EpisodeEvaluator):
    """Count completed attempts including failed scenarios. Only execution errors fail health."""

    reference = False
    takes_device = False  # Only the case status and optional error code are read.

    def __init__(self, *, simulator: str | None = None) -> None:
        """Optionally restrict the denominator to one simulator in a mixed run."""
        self._simulation = SimulationContextRequirements(simulator=simulator)
        self._requirements = EpisodeEvaluatorRequirements(simulation_context=self._simulation)

    @property
    def episode_requirements(self) -> EpisodeEvaluatorRequirements:
        """Health needs only simulation metadata."""
        return self._requirements

    def evaluate_episode(self, inputs: EpisodeEvaluatorInput) -> EvaluatorResult:
        """Require an explicit terminal status even when no trajectory was recorded."""
        # A missing context is excluded by `exclusion` below.
        context = cast(SimulationContext, inputs.simulation_context)
        if exclusion := self._simulation.exclusion(context):
            raise ValueError(exclusion[1])
        if inputs.status not in ("completed", "passed", "failed", "error"):
            raise ValueError("simulation health requires a simulator and a terminal case status")
        completed = inputs.status != "error"
        if completed and (context.error_code is not None or context.error_message is not None):
            raise ValueError("simulator errors require status 'error'")
        return EvaluatorResult(
            metrics={"completed": int(completed)},
            passed=completed,
            diagnostics={"error_code": context.error_code},
        )

    def aggregate(self, results: Sequence[EvaluatorResult]) -> dict[str, Any]:
        """Pool attempts across cases and ranks. Unknown codes still count towards errors."""
        errors = Counter(
            result.diagnostics["error_code"] or "unspecified"
            for result in results
            if not result.passed
        )
        attempted = len(results)
        completed = attempted - sum(errors.values())
        return {
            "attempted": attempted,
            "completed": completed,
            "errors": attempted - completed,
            "completion_rate": completed / attempted if attempted else None,
            "error_codes": dict(errors),
        }
