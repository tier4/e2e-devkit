"""PDMS/EPDMS configuration, metric vocabulary and result types."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isnan
from numbers import Real
from typing import Any, Mapping, Optional, Sequence

from e2e_devkit.common.devices import resolve_device
from e2e_devkit.common.errors import DevkitError
from e2e_devkit.common.timestamps import NOMINAL_INTERVAL_S, grid_steps, s_to_ns
from e2e_devkit.common.validation import (
    require_bool,
    require_choice,
    require_float,
    require_mapping,
    require_string_tuple,
    require_text,
)
from e2e_devkit.evaluation.contacts.collisions import ttc_projection_steps
from e2e_devkit.evaluation.evaluators.proposal_score.constants import (
    EXTENDED_COMFORT_WEIGHT,
    HISTORY_COMFORT_WEIGHT,
    LANE_KEEPING_WEIGHT,
    PDM_HORIZON_FRAMES,
    PROGRESS_WEIGHT,
    TTC_WEIGHT,
)

#: The metric versions the scorer implements, and the metric names a caller selects from. The
#: config validates against them.
NAVSIM_VERSIONS = ("v1", "v2")
NAVSIM_COMPONENT_METRICS = (
    "no_at_fault_collisions",
    "drivable_area_compliance",
    "driving_direction_compliance",
    "traffic_light_compliance",
    "ego_progress",
    "time_to_collision_within_bound",
    "lane_keeping",
    "history_comfort",
)
NAVSIM_V1_METRICS = (*NAVSIM_COMPONENT_METRICS, "score")
NAVSIM_V2_METRICS = (*NAVSIM_COMPONENT_METRICS, "extended_comfort", "score")
#: The metrics that read each Scene input beyond the ego: the evaluator requests these inputs
#: and the kernel prepares them from the same sets.
MAP_METRICS = frozenset(
    {
        "no_at_fault_collisions",
        "drivable_area_compliance",
        "driving_direction_compliance",
        "traffic_light_compliance",
        "time_to_collision_within_bound",
        "lane_keeping",
    }
)
OBJECT_METRICS = frozenset({"no_at_fault_collisions", "time_to_collision_within_bound"})
ROUTE_METRICS = frozenset(
    {"driving_direction_compliance", "lane_keeping", "traffic_light_compliance"}
)

# Matches the indicator freshness of the T4Scene generator presets.
DEFAULT_OBSERVATION_MAX_AGE_S = 0.2


@dataclass(frozen=True)
class NavSimAggregation:
    """How one version's metrics combine into ``score``.

    The aggregation reads this definition instead of naming metrics inline. A consumer that
    mirrors the formula can assert against it.
    """

    #: Multiply the weighted mean; any zero zeroes the score.
    multiplicative: tuple[str, ...]
    #: ``(metric, weight)``.
    weighted: tuple[tuple[str, float], ...]
    #: Weighted as well, but only over the windows where it is available.
    extended: tuple[str, float] | None = None

    @property
    def dependencies(self) -> frozenset[str]:
        """Every metric ``score`` needs."""
        names = {name for name, _ in self.weighted} | set(self.multiplicative)
        if self.extended is not None:
            names.add(self.extended[0])
        return frozenset(names)


NAVSIM_AGGREGATION: Mapping[str, NavSimAggregation] = {
    "v1": NavSimAggregation(
        multiplicative=("no_at_fault_collisions", "drivable_area_compliance"),
        weighted=(
            ("ego_progress", PROGRESS_WEIGHT),
            ("time_to_collision_within_bound", TTC_WEIGHT),
            ("history_comfort", HISTORY_COMFORT_WEIGHT),
        ),
    ),
    "v2": NavSimAggregation(
        multiplicative=(
            "no_at_fault_collisions",
            "drivable_area_compliance",
            "driving_direction_compliance",
            "traffic_light_compliance",
        ),
        weighted=(
            ("ego_progress", PROGRESS_WEIGHT),
            ("time_to_collision_within_bound", TTC_WEIGHT),
            ("lane_keeping", LANE_KEEPING_WEIGHT),
            ("history_comfort", HISTORY_COMFORT_WEIGHT),
        ),
        extended=("extended_comfort", EXTENDED_COMFORT_WEIGHT),
    ),
}
_V1_SCORE_DEPENDENCIES = NAVSIM_AGGREGATION["v1"].dependencies
_V2_SCORE_DEPENDENCIES = NAVSIM_AGGREGATION["v2"].dependencies


def _normalize_navsim_version(version: str) -> str:
    return require_choice(version, "version", NAVSIM_VERSIONS)


def resolve_navsim_metric_names(
    version: str,
    metric_names: Optional[Sequence[str]] = None,
) -> tuple[str, ...]:
    """Validate and order the metrics exposed by one scorer call.

    ``None`` selects every metric available in the requested version.  An
    explicit selection preserves caller order.
    Dependencies needed to calculate ``score`` are added internally and are
    not added to the returned selection.
    """

    normalized_version = _normalize_navsim_version(version)
    available = NAVSIM_V1_METRICS if normalized_version == "v1" else NAVSIM_V2_METRICS
    if metric_names is None:
        return available
    if isinstance(metric_names, str):
        metric_names = (metric_names,)
    names = require_string_tuple(metric_names, "metric_names")
    if not names:
        raise ValueError("metric_names must contain at least one metric")
    duplicates = sorted({name for name in names if names.count(name) > 1})
    unknown = sorted(set(names) - set(available))
    if duplicates:
        raise ValueError(f"metric_names contains duplicates: {duplicates}")
    if unknown:
        raise ValueError(
            f"unknown metrics for version {normalized_version!r}: {unknown}; "
            f"available metrics are {list(available)}"
        )
    return names


def required_navsim_metric_names(
    version: str,
    metric_names: Sequence[str],
) -> frozenset[str]:
    """Return the metrics that must be computed for an exposed selection."""

    normalized_version = _normalize_navsim_version(version)
    selected = set(resolve_navsim_metric_names(version, metric_names))
    if "score" in selected:
        selected.update(
            _V1_SCORE_DEPENDENCIES if normalized_version == "v1" else _V2_SCORE_DEPENDENCIES
        )
    return frozenset(selected)


class NavSimScoringError(DevkitError):
    """A NavSim score cannot be computed from the supplied T4 window."""


@dataclass(frozen=True)
class T4NavSimScorerConfig:
    """Configuration shared by the v1 and v2 PDM metric versions."""

    version: str = "v2"
    metric_names: Optional[Sequence[str]] = None
    #: The torch device every metric runs on: "auto" (this process's GPU when CUDA is available,
    #: else the CPU), "cpu", "cuda" or "cuda:N".
    device: str = "auto"
    horizon_s: float = PDM_HORIZON_FRAMES * NOMINAL_INTERVAL_S
    interval_s: float = NOMINAL_INTERVAL_S
    observation_interval_s: float = 0.5
    human_penalty_filter: Optional[bool] = None
    require_extended_comfort: bool = False
    # CUDA Graph capture is opt-in until a deployment validates numerical
    # parity against eager simulation on its target driver and GPU.
    compile_rollout: bool = False
    # Objects and turn indicators keep their values and measurement times. An observation may
    # precede its row by at most this many seconds; zero requires exact row times. A positive
    # limit also allows an object observation up to 1 µs after its row.
    observation_max_age_s: float = DEFAULT_OBSERVATION_MAX_AGE_S

    def __post_init__(self) -> None:
        version = require_choice(self.version, "version", NAVSIM_VERSIONS)
        object.__setattr__(self, "version", version)
        if self.metric_names is not None:
            object.__setattr__(
                self,
                "metric_names",
                resolve_navsim_metric_names(version, self.metric_names),
            )
        object.__setattr__(self, "device", str(resolve_device(require_text(self.device, "device"))))
        for name in ("horizon_s", "interval_s", "observation_interval_s"):
            object.__setattr__(
                self,
                name,
                require_float(getattr(self, name), name, minimum=0.0, inclusive=False),
            )
        grid_steps(s_to_ns(self.horizon_s), s_to_ns(self.interval_s), "horizon_s")
        if self.human_penalty_filter is not None:
            object.__setattr__(
                self,
                "human_penalty_filter",
                require_bool(self.human_penalty_filter, "human_penalty_filter"),
            )
        for name in ("require_extended_comfort", "compile_rollout"):
            object.__setattr__(self, name, require_bool(getattr(self, name), name))
        if self.version == "v1" and self.require_extended_comfort:
            raise ValueError("require_extended_comfort is only valid for version='v2'")
        if self.version == "v1" and self.human_penalty_filter:
            # Cancelling a penalty the human also incurs is an EPDMS addition that v1 PDMS does
            # not have, so the filter is only valid for v2.
            raise ValueError("human_penalty_filter is only valid for version='v2'")
        for name in ("observation_max_age_s",):
            object.__setattr__(
                self,
                name,
                require_float(getattr(self, name), name, minimum=0.0),
            )

    @property
    def num_steps(self) -> int:
        return round(self.horizon_s / self.interval_s)

    @property
    def ttc_lookahead_steps(self) -> int:
        """The rows past the horizon that time to collision reads.

        NavSim v1.1 projects from every pose of the plan. v2 projects only from the poses whose
        projection ends within the horizon.
        """
        return ttc_projection_steps(self.interval_s)[-1] if self.version == "v1" else 0

    @property
    def use_human_filter(self) -> bool:
        if self.human_penalty_filter is not None:
            return self.human_penalty_filter
        return self.version == "v2"

    @property
    def selected_metric_names(self) -> tuple[str, ...]:
        """Metrics exposed by default calls using this configuration."""

        return resolve_navsim_metric_names(self.version, self.metric_names)


@dataclass(frozen=True)
class T4NavSimResult:
    """One T4 window's selected NavSim metrics.

    Only requested metrics are stored in :attr:`values`. An unavailable component
    is NaN; aggregation treats it as passing without changing this value. Missing
    extended comfort is omitted because it needs a previous plan; it is
    never encoded as a fake zero. Diagnostic coverage belongs in ``metadata``.
    """

    version: str
    metrics: Mapping[str, float]
    token: Optional[str] = None
    metadata: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        version = _normalize_navsim_version(self.version)
        if not isinstance(self.metrics, Mapping):
            raise ValueError("metrics must be a mapping")
        names = require_string_tuple(tuple(self.metrics), "metrics") if self.metrics else ()
        resolve_navsim_metric_names(version)
        if names:
            resolve_navsim_metric_names(version, names)
        values = {}
        for name in names:
            value: Any = self.metrics[name]
            values[name] = (
                float(value)
                if isinstance(value, Real) and isnan(value)
                else require_float(value, f"metric {name!r}")
            )
        object.__setattr__(self, "version", version)
        object.__setattr__(self, "metrics", values)
        if self.token is not None:
            object.__setattr__(self, "token", require_text(self.token, "token"))
        object.__setattr__(self, "metadata", require_mapping(self.metadata, "metadata"))

    @property
    def metric_names(self) -> tuple[str, ...]:
        """Names in the exact order selected for this result."""

        return tuple(self.metrics)

    @property
    def values(self) -> dict[str, float]:
        return dict(self.metrics)

    def value(self, name: str) -> float:
        """Return one selected metric, with a clear error for unselected data."""

        try:
            return float(self.metrics[str(name)])
        except KeyError as error:
            raise NavSimScoringError(
                f"metric {name!r} was not requested for this result; "
                f"available metrics are {list(self.metric_names)}"
            ) from error

    @property
    def score(self) -> float:
        """Return the aggregate score when it was explicitly requested."""

        return self.value("score")

    @property
    def extended_comfort(self) -> Optional[float]:
        """Return selected extended comfort, or ``None`` when unavailable."""

        value = self.metrics.get("extended_comfort")
        return None if value is None else float(value)

    def as_dict(self) -> dict[str, Any]:
        return {
            "version": self.version,
            "token": self.token,
            "values": self.values,
            "metadata": dict(self.metadata),
        }
