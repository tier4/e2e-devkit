"""T4 adapter for the NavSim v1 PDMS and v2 EPDMS formulas: one torch implementation for any device.

The tensor kernels live in :mod:`e2e_devkit.evaluation.evaluators.proposal_score.kernels`; this
module selects metrics, applies the human filter and aggregates.
"""

from __future__ import annotations

from dataclasses import replace
from math import isfinite, isnan
from typing import Any, Mapping, Optional, Sequence

from t4scene import PlanningOutput, T4Scene

from e2e_devkit.evaluation.evaluators.proposal_score.types import (
    NAVSIM_AGGREGATION,
    NAVSIM_COMPONENT_METRICS,
    NavSimScoringError,
    T4NavSimResult,
    T4NavSimScorerConfig,
    required_navsim_metric_names,
    resolve_navsim_metric_names,
)


def _result_values(
    metric_names: Sequence[str],
    components: Mapping[str, Any],
    *,
    score: Optional[float],
    extended_comfort: Optional[float],
) -> dict[str, float]:
    """Keep the caller's metric order while omitting unavailable values."""

    values: dict[str, float] = {}
    for name in metric_names:
        if name == "score" and score is not None:
            values[name] = float(score)
        elif name == "extended_comfort" and extended_comfort is not None:
            values[name] = float(extended_comfort)
        elif name in components:
            values[name] = float(components[name])
    return values


class T4NavSimScorer:
    """Score a T4 plan with NavSim v1 or v2 semantics."""

    def __init__(self, config: Optional[T4NavSimScorerConfig] = None) -> None:
        self.config = config if config is not None else T4NavSimScorerConfig()
        self._simulated: Any = None

    def _resolve_metric_names(
        self,
        metric_names: Optional[Sequence[str]],
    ) -> tuple[str, ...]:
        return resolve_navsim_metric_names(
            self.config.version,
            self.config.metric_names if metric_names is None else metric_names,
        )

    def score(
        self,
        plan: PlanningOutput,
        scene: T4Scene,
        *,
        metric_names: Optional[Sequence[str]] = None,
        previous_plan: Optional[PlanningOutput] = None,
        previous_scene: Optional[T4Scene] = None,
        human_plan: Optional[PlanningOutput] = None,
    ) -> T4NavSimResult:
        return self.score_batch(
            [plan],
            [scene],
            metric_names=metric_names,
            previous_plans=[previous_plan],
            previous_scenes=[previous_scene],
            human_plans=[human_plan],
        )[0]

    def score_batch(
        self,
        plans: Sequence[PlanningOutput],
        scenes: Sequence[T4Scene],
        *,
        metric_names: Optional[Sequence[str]] = None,
        previous_plans: Optional[Sequence[PlanningOutput | None]] = None,
        previous_scenes: Optional[Sequence[T4Scene | None]] = None,
        human_plans: Optional[Sequence[PlanningOutput | None]] = None,
    ) -> tuple[T4NavSimResult, ...]:
        """Score a batch on the configured device.

        The simulator and every tensor metric are batched across all windows. Native-map footprint
        and stop-line checks run on the CPU.
        """

        if len(plans) != len(scenes) or not scenes:
            raise NavSimScoringError("plans and scenes must have the same non-zero length")
        selected_metrics = self._resolve_metric_names(metric_names)
        batch_size = len(scenes)
        previous_plans = [None] * batch_size if previous_plans is None else list(previous_plans)
        previous_scenes = [None] * batch_size if previous_scenes is None else list(previous_scenes)
        human_plans = [None] * batch_size if human_plans is None else list(human_plans)
        if any(
            len(values) != batch_size
            for values in (
                previous_plans,
                previous_scenes,
                human_plans,
            )
        ):
            raise NavSimScoringError("all optional plan batches must match scenes")
        from e2e_devkit.evaluation.evaluators.proposal_score.kernels.navsim import (
            SimulatedPlans,
            score_navsim_batch,
        )

        if self._simulated is None:
            self._simulated = SimulatedPlans()
        outputs = score_navsim_batch(
            plans,
            scenes,
            replace(self.config, metric_names=selected_metrics),
            previous_plans=previous_plans,
            previous_scenes=previous_scenes,
            human_plans=human_plans,
            simulated=self._simulated,
        )
        results: list[T4NavSimResult] = []
        for scene, output in zip(scenes, outputs, strict=True):
            current = dict(output["components"])
            human = output.get("human_components")
            if human is not None:
                current = _apply_human_filter(current, human)
            extended = output.get("extended_comfort")
            if extended is not None and not isfinite(float(extended)):
                extended = None
            required_metrics = required_navsim_metric_names(self.config.version, selected_metrics)
            if (
                "extended_comfort" in required_metrics
                and extended is None
                and self.config.require_extended_comfort
            ):
                raise NavSimScoringError(
                    "v2 EPDMS requires a previous consecutive plan for extended comfort"
                )
            values = {
                key: float(current[key])
                for key in required_metrics
                if key in NAVSIM_COMPONENT_METRICS and key in current
            }
            score = (
                self._aggregate(values, None if extended is None else float(extended))
                if "score" in selected_metrics
                else None
            )
            metadata = dict(output.get("metadata", {}))
            metadata["human_filter_applied"] = float(human is not None)
            metadata["extended_comfort_available"] = float(extended is not None)
            if score is not None:
                metadata["weighted_metric_weight"] = float(self._available_weight(extended))
            results.append(
                T4NavSimResult(
                    version=self.config.version,
                    metrics=_result_values(
                        selected_metrics,
                        current,
                        score=score,
                        extended_comfort=extended,
                    ),
                    token=scene.scene_metadata.scene_id,
                    metadata=metadata,
                )
            )
        return tuple(results)

    def _aggregate(self, values: Mapping[str, float], extended: Optional[float]) -> float:
        """``prod(multiplicative) * weighted mean``, per ``NAVSIM_AGGREGATION``.

        Which metrics fall in which group is defined by ``NAVSIM_AGGREGATION``, not here.
        """

        spec = NAVSIM_AGGREGATION[self.config.version]
        if spec.extended is not None and extended is None and self.config.require_extended_comfort:
            raise NavSimScoringError("v2 EPDMS cannot aggregate without extended comfort")
        # Missing component evidence passes for scoring; retain NaN in raw results.
        values = {name: 1.0 if isnan(value) else value for name, value in values.items()}
        weighted = [(weight, values[name]) for name, weight in spec.weighted]
        if spec.extended is not None and extended is not None:
            weighted.append((spec.extended[1], float(extended)))
        denominator = sum(weight for weight, _ in weighted)
        if denominator <= 0.0:
            raise NavSimScoringError("weighted metric denominator is zero")
        multiplier = 1.0
        for name in spec.multiplicative:
            multiplier *= values[name]
        return float(multiplier * sum(weight * value for weight, value in weighted) / denominator)

    def _available_weight(self, extended: Optional[float]) -> float:
        """The weight actually in play, which ``extended`` can be missing from."""

        spec = NAVSIM_AGGREGATION[self.config.version]
        total = sum(weight for _, weight in spec.weighted)
        if spec.extended is not None and extended is not None:
            total += spec.extended[1]
        return total


def _apply_human_filter(agent: Mapping[str, Any], human: Mapping[str, Any]) -> dict[str, Any]:
    filtered = dict(agent)
    for key in (*NAVSIM_COMPONENT_METRICS, "extended_comfort"):
        if (
            key in human
            and human[key] is not None
            and float(human[key]) == 0.0
            and key in agent
            and agent[key] is not None
            and not isnan(float(agent[key]))
        ):
            filtered[key] = 1.0
    return filtered


__all__ = ["T4NavSimScorer"]
