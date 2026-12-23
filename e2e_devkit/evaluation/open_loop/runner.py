"""One workflow: predict a batch of Scenes, then score the same in-memory Scenes."""

from __future__ import annotations

from collections.abc import Callable, Iterable, Sequence
from copy import deepcopy
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from e2e_devkit.drivers.contract import Driver

import torch
from t4scene import PlanningOutput, T4Scene

from e2e_devkit.common.devices import resolve_device
from e2e_devkit.drivers.contract import ModelBatch, PreparesInputs
from e2e_devkit.evaluation.base.evaluator import EvaluatorInput
from e2e_devkit.evaluation.base.result import EvaluationResult
from e2e_devkit.evaluation.evaluators.proposal_score.evaluator import ProposalScoreEvaluator
from e2e_devkit.evaluation.runner import EvaluationRunner
from e2e_devkit.evaluation.runtime.bisect import split_on_failure
from e2e_devkit.evaluation.runtime.construction import (
    planning_outputs,
    scene_error_message,
)


@dataclass(frozen=True, kw_only=True)
class OpenLoopCase:
    case_id: str
    scene: T4Scene
    evaluators: tuple[str, ...]
    span_s: float | None = None  # the case policy's span, handed to every evaluator


@dataclass
class InferenceBatch:
    """The cases of one driver call, with its inputs, plans and per-case failures."""

    cases: list[OpenLoopCase | None]
    indices: list[int]
    model_batch: dict | None = None
    outputs: dict = field(default_factory=dict)
    failures: dict = field(default_factory=dict)


class SceneBatchOpenLoopRunner:
    """Predict, score and return the results for the job to render and save."""

    def __init__(self, *, driver: Driver | None, evaluation: EvaluationRunner) -> None:
        """``driver`` is None on a rank with no Scenes, which predicts nothing."""
        self.driver = driver
        self._prepare_inputs: Callable[[Sequence[T4Scene]], ModelBatch] | None = (
            driver.prepare_batch if isinstance(driver, PreparesInputs) else None
        )
        self.evaluation = evaluation
        devices = {
            torch.device(evaluator.config.device)
            for evaluator in evaluation.evaluators.values()
            if isinstance(evaluator, ProposalScoreEvaluator)
        }
        cuda = {device for device in devices if device.type == "cuda"}
        self.gpu_scoring = bool(cuda)
        # GPU scoring can capture CUDA graphs (compile_rollout), which cannot overlap another
        # thread's CUDA work, so it never runs beside a torch model; beside a model on another
        # runtime it overlaps the next batch's inference on the scorers' card, unless they name
        # different cards.
        overlap = self.gpu_scoring and driver is not None and not driver.runs_torch
        cards = {resolve_device(device) for device in cuda} if overlap else set()
        self.scoring_card = cards.pop() if len(cards) == 1 else None
        self.requires_main_thread_scoring = self.gpu_scoring and self.scoring_card is None

    def run_batch(self, cases: Iterable[OpenLoopCase | None]) -> list[EvaluationResult]:
        """Run an in-memory batch when inference and scoring share a thread."""
        batch = self.prepare_batch(cases)
        self.predict_batch(batch)
        return [result for result, _ in self.finish_batches([batch])]

    def prepare_batch(self, cases: Iterable[OpenLoopCase | None]) -> InferenceBatch:
        """Select eligible Scenes and prepare adapter inputs on the reader thread.

        A failing preparation leaves ``model_batch`` None: ``predict_batch`` prepares again,
        bisecting the batch.
        """
        cases = list(cases)
        batch = InferenceBatch(cases, [i for i, case in enumerate(cases) if case is not None])
        if batch.indices and self._prepare_inputs:
            try:
                batch.model_batch = self._prepare_inputs(
                    [cases[i].scene for i in batch.indices]  # type: ignore[union-attr]
                )
            except Exception:
                batch.model_batch = None
        return batch

    def predict_batch(
        self, batch: InferenceBatch, on_reader: Callable[..., Any] | None = None
    ) -> None:
        """Execute the rank's model without Source, scoring or output IO.

        A failing batch is split in halves, each prepared and driven again, so only the failing
        cases are lost. ``on_reader(fn, *args)`` runs a retry's preparation on the reader thread, as
        the ``PreparesInputs`` contract requires; by default it runs on the calling thread.
        """
        if not batch.indices:
            return
        indices = batch.indices
        # Not Driver: its protocol has no model_batch keyword, and indices non-empty means a driver.
        driver: Any = self.driver

        def drive(part: Sequence[int]) -> None:
            """Infer one batch or retry a failed subset."""
            scenes = [batch.cases[i].scene for i in part]  # type: ignore[union-attr]
            if not self._prepare_inputs:
                plans = driver.drive_batch(scenes)
            elif part is indices and batch.model_batch is not None:
                plans = driver.drive_batch(scenes, model_batch=batch.model_batch)
            else:
                prepared = (
                    on_reader(self._prepare_inputs, scenes)
                    if on_reader
                    else self._prepare_inputs(scenes)
                )
                plans = driver.drive_batch(scenes, model_batch=prepared)
            planned = planning_outputs(plans, len(scenes))
            # Drivers may reuse the buffers on the next inference. Commit only a complete batch.
            batch.outputs.update({i: deepcopy(plan) for i, plan in zip(part, planned, strict=True)})

        def fail(i: int, error: Exception) -> None:
            """Record the isolated prediction failure."""
            batch.failures[i] = (
                f"inference.batch: {type(error).__name__}: {scene_error_message(error)}"
            )

        split_on_failure(indices, drive, fail)

    def finish_batches(
        self, batches: list[InferenceBatch]
    ) -> list[tuple[EvaluationResult, PlanningOutput | None]]:
        """Score consecutive inference batches together, retaining source order and failures."""
        rows = [
            (case, batch.outputs.get(i), batch.failures.get(i))
            for batch in batches
            for i, case in enumerate(batch.cases)
        ]
        # Failed rows still carry recording boundaries, even when no Scene could be read.
        predictions = (
            (
                case.case_id,
                case.evaluators if error is None else (),
                EvaluatorInput(
                    planning_scene=case.scene, planner_output=output, span_s=case.span_s
                ),
            )
            if case is not None
            else ("", (), EvaluatorInput())
            for case, output, error in rows
        )
        scored = self.evaluation.score_batch(predictions)
        results = []
        for (case, output, error), result in zip(rows, scored, strict=True):
            if case is None:
                continue
            if error is not None:
                result.errors["runtime.prediction"] = error
                for name in case.evaluators:
                    result.errors[f"evaluator.{name}"] = "not evaluated: prediction unavailable"
            results.append((result, None if "runtime.prediction" in result.errors else output))
        return results
