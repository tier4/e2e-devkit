"""Named evaluator construction, independent of model and Source types."""

from collections.abc import Callable
from importlib import import_module
from typing import Any

from e2e_devkit.common.errors import DevkitError, from_settings
from e2e_devkit.common.validation import require_mapping, require_text
from e2e_devkit.evaluation.base.episode_evaluator import EpisodeEvaluator
from e2e_devkit.evaluation.base.evaluator import Evaluator

BUILTINS = {
    "simulation_health": ("simulation_health", "SimulationHealthEvaluator"),
    "road_user_contact": ("road_user_contact", "RoadUserContactEvaluator"),
    "speed_limit": ("driving_quality.speed_limit", "SpeedLimitEvaluator"),
    "unnecessary_stop": ("driving_quality.unnecessary_stop", "UnnecessaryStopEvaluator"),
    "weaving": ("driving_quality.weaving", "WeavingEvaluator"),
    "sudden_acceleration": ("driving_quality.sudden_speed_change", "SuddenAccelerationEvaluator"),
    "sudden_braking": ("driving_quality.sudden_speed_change", "SuddenBrakingEvaluator"),
    "drac": ("driving_quality.drac", "DracEvaluator"),
    "time_to_collision": ("driving_quality.time_to_collision", "TimeToCollisionEvaluator"),
    "arrival": ("behavior.arrival", "ArrivalEvaluator"),
    "departure": ("behavior.departure", "DepartureEvaluator"),
    "lane_follow": ("behavior.lane_follow", "LaneFollowEvaluator"),
    "yield_progress": ("behavior.yield_progress", "YieldProgressEvaluator"),
    "simple_turn": ("behavior.simple_turn", "SimpleTurnEvaluator"),
    "object_avoidance": ("behavior.object_avoidance", "ObjectAvoidanceEvaluator"),
    "stop_line": ("behavior.stop_line", "StopLineEvaluator"),
    "stop_overshoot": ("behavior.stop_overshoot", "StopOvershootEvaluator"),
    "lane_change": ("behavior.lane_change", "LaneChangeEvaluator"),
    "prediction_error": ("trajectory.prediction_error", "PredictionErrorEvaluator"),
    "trajectory_hit": ("trajectory.trajectory_hit", "TrajectoryHitEvaluator"),
    "proposal_score": ("proposal_score.evaluator", "ProposalScoreEvaluator"),
    "yield_crossing": ("yield_crossing.evaluator", "YieldCrossingEvaluator"),
    "margin": ("margin.evaluator", "MarginEvaluator"),
    "lead_departure": ("lead_departure.evaluator", "LeadDepartureEvaluator"),
    "lane_goal": ("lane_goal.evaluator", "LaneGoalEvaluator"),
    "turn_indicator": ("turn_indicator.evaluator", "TurnIndicatorEvaluator"),
}


def evaluator_class(kind: str) -> type[Evaluator] | type[EpisodeEvaluator]:
    """The evaluator class of the built-in type `kind`; an unknown type raises KeyError."""
    module, cls = BUILTINS[kind]
    return getattr(import_module(f"{__package__}.{module}"), cls)


def reads_reference(kind: str) -> bool:
    """Whether evaluators of the built-in type `kind` read the recorded (human) ego future or drive.

    Their verdict on a scene whose ego was moved still follows what the recorded driver did from
    the original pose.
    """
    return evaluator_class(kind).reference


def evaluator_settings(config: object) -> dict[str, dict[str, Any]]:
    """Validate and copy named settings without importing or constructing evaluators."""
    result = {}
    for name, settings in require_mapping(config, "evaluators").items():
        require_text(name, "evaluators key")
        spec = require_mapping(settings, f"evaluators.{name}")
        kind = require_text(spec.get("type"), f"evaluators.{name}.type")
        if kind not in BUILTINS:
            raise ValueError(f"evaluators.{name}.type: unknown evaluator {kind!r}")
        result[name] = spec
    return result


def build_evaluators(config: object) -> dict[str, Evaluator | EpisodeEvaluator]:
    """Construct each named evaluator without mutating the caller’s settings."""
    result: dict[str, Evaluator | EpisodeEvaluator] = {}
    for name, settings in evaluator_settings(config).items():
        kind = settings.pop("type")
        build: Callable[..., Evaluator | EpisodeEvaluator] = evaluator_class(kind)
        try:
            result[name] = from_settings(build, settings, kind)
        except DevkitError as error:
            raise DevkitError(f"evaluators.{name}: {error}") from error
    return result
