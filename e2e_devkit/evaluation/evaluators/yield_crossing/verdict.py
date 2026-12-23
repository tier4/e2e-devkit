"""The yielding verdict of measured crossings (``contacts.conflict``), batched in torch.

A road user that went first is judged on its PET against the line of its
``TrackedObjectType``; when the ego went first, on the entry gap against one line
for every type. The ego going first while nearly stopped gives no verdict: a
replayed road user cannot wait for it. Values are seconds (ticks times the
episode interval, unrounded, in float64); a value at or above its line passes,
compared with a tolerance against float noise in that product. A PET of n ticks
means the later party arrived n ticks after the earlier one's last tick in the
cell.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import IntEnum
from types import MappingProxyType

import torch

from e2e_devkit.common.timestamps import GRID_TOLERANCE_S
from e2e_devkit.common.validation import require_float
from e2e_devkit.data.standstill import STANDSTILL_MPS
from e2e_devkit.evaluation.contacts.conflict import CrossingOrder, Crossings
from e2e_devkit.vendor.nuplan.actor_state.tracked_objects_types import TrackedObjectType

# PET lines per road-user type, seconds: started from the 5th percentile of human drives and lowered
# by review.
DEFAULT_PET_LINES_S: Mapping[TrackedObjectType, float] = MappingProxyType(
    {
        TrackedObjectType.PEDESTRIAN: 1.3,
        TrackedObjectType.BICYCLE: 1.2,
        TrackedObjectType.VEHICLE: 1.0,
    }
)


class Measure(IntEnum):
    """What a road user was judged on."""

    NONE = 0
    PET = 1
    ENTRY_GAP = 2


class Unjudged(IntEnum):
    """Why a road user got no verdict (JUDGED when it got one)."""

    JUDGED = 0
    NO_SHARED_CELL = 1
    NO_CROSSING = 2
    EGO_NEARLY_STOPPED = 3
    NO_LINE = 4


UNJUDGED_TEXT: Mapping[Unjudged, str] = MappingProxyType(
    {
        Unjudged.NO_SHARED_CELL: "never shared a cell with the ego",
        Unjudged.NO_CROSSING: "shared cells without a crossing",
        Unjudged.EGO_NEARLY_STOPPED: "the ego went first while nearly stopped",
        Unjudged.NO_LINE: "no PET line for its type",
    }
)


def tracked_object_type(name: str | TrackedObjectType) -> TrackedObjectType:
    """A ``TrackedObjectType`` from itself or its name (``"vehicle"``, ``"PEDESTRIAN"``)."""
    if isinstance(name, TrackedObjectType):
        return name
    try:
        return TrackedObjectType[str(name).upper()]
    except KeyError:
        raise ValueError(f"unknown road-user type {name!r}") from None


@dataclass(frozen=True, kw_only=True)
class YieldLines:
    """Pass lines of the yielding verdict; a value below its line fails.

    pet_s: road user first, the PET line per type, seconds; a type left out is
    not judged on PET (``Unjudged.NO_LINE``). Keys are ``TrackedObjectType`` or
    their names; it is stored as a plain dict, to be read only (changing it skips
    the validation and changes the hash). entry_gap_s: ego first, the entry-gap line for every
    type, seconds; the default is provisional. standstill_mps: ego first while slower than this when it leaves the deciding
    cell gives no verdict.
    """

    pet_s: Mapping[TrackedObjectType, float] = field(
        default_factory=lambda: dict(DEFAULT_PET_LINES_S)
    )
    entry_gap_s: float = 2.4
    standstill_mps: float = STANDSTILL_MPS

    def __post_init__(self) -> None:
        if not isinstance(self.pet_s, Mapping):
            raise ValueError("pet_s must map road-user types to seconds")
        lines = {}
        for name, value in self.pet_s.items():
            kind = tracked_object_type(name)
            lines[kind] = require_float(value, f"pet_s.{kind.name.lower()}", minimum=0.0)
        # A plain dict, so the lines pickle, copy and ``asdict`` like other configs; read only by convention.
        object.__setattr__(self, "pet_s", lines)
        require_float(self.entry_gap_s, "entry_gap_s", minimum=0.0)
        require_float(self.standstill_mps, "standstill_mps", minimum=0.0)

    def __hash__(self) -> int:
        pet = tuple(sorted((int(kind), value) for kind, value in self.pet_s.items()))
        return hash((pet, self.entry_gap_s, self.standstill_mps))

    def pet_line_s(self, types: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
        """The PET line per road user from `types` (``int(TrackedObjectType)``); NaN without one."""
        line = torch.full(types.shape, float("nan"), dtype=dtype, device=types.device)
        for kind, value in self.pet_s.items():
            line = torch.where(types == int(kind), value, line)
        return line


@dataclass(frozen=True)
class CrossingVerdicts:
    """Each road user's verdict; every field is `[B, A]`.

    measure: ``Measure`` values. value_s / line_s: seconds, NaN without a measure.
    judged: a verdict was given; passed: it passed (False when not judged).
    unjudged: ``Unjudged`` values.
    """

    measure: torch.Tensor
    value_s: torch.Tensor
    line_s: torch.Tensor
    judged: torch.Tensor
    passed: torch.Tensor
    unjudged: torch.Tensor


def judge_crossings(
    crossings: Crossings,
    types: torch.Tensor,
    ego_speeds_mps: torch.Tensor,
    *,
    interval_s: float,
    lines: YieldLines | None = None,
) -> CrossingVerdicts:
    """Judge every measured road user against the lines.

    types `(B, A)`: ``int(TrackedObjectType)`` per road user. ego_speeds_mps
    `(B, T)`: the ego's speed per tick; only the tick on which it leaves the
    deciding cell is read, when it went first. interval_s: seconds per tick.
    """
    lines = YieldLines() if lines is None else lines
    interval = require_float(interval_s, "interval_s", minimum=0.0, inclusive=False)
    dtype = torch.float64
    order = crossings.order
    if types.shape != order.shape:
        raise ValueError(f"types must be [B, A] = {list(order.shape)}, got {list(types.shape)}")
    needed = int(crossings.exit_tick.max()) + 1 if crossings.exit_tick.numel() else 0
    if (
        ego_speeds_mps.dim() != 2
        or ego_speeds_mps.shape[0] != order.shape[0]
        or ego_speeds_mps.shape[1] < needed
    ):
        raise ValueError(
            f"ego_speeds_mps must be [B, T] with B = {order.shape[0]} and T above every exit "
            f"tick, got {list(ego_speeds_mps.shape)}"
        )
    if types.device != order.device or ego_speeds_mps.device != order.device:
        raise ValueError("types and ego_speeds_mps must be on the crossings' device")
    road_first = order == CrossingOrder.ROAD_USER_FIRST
    ego_first = order == CrossingOrder.EGO_FIRST
    pet = crossings.pet_ticks.to(dtype) * interval
    gap = crossings.entry_gap_ticks.to(dtype) * interval
    pet_line = lines.pet_line_s(types, dtype)
    nan = torch.full_like(pet, float("nan"))
    value = torch.where(road_first, pet, torch.where(ego_first, gap, nan))
    line = torch.where(road_first, pet_line, torch.where(ego_first, lines.entry_gap_s, nan))
    exit_speed = ego_speeds_mps.double().gather(1, crossings.exit_tick.clamp(min=0))
    # Not moving at least standstill_mps (a NaN speed included): no verdict.
    stopped = ego_first & ~(exit_speed >= lines.standstill_mps)
    unjudged = torch.full_like(order, int(Unjudged.JUDGED))
    unjudged = torch.where(order == CrossingOrder.NONE, int(Unjudged.NO_SHARED_CELL), unjudged)
    unjudged = torch.where(order == CrossingOrder.NO_CROSSING, int(Unjudged.NO_CROSSING), unjudged)
    unjudged = torch.where(stopped, int(Unjudged.EGO_NEARLY_STOPPED), unjudged)
    unjudged = torch.where(road_first & pet_line.isnan(), int(Unjudged.NO_LINE), unjudged)
    judged = unjudged == Unjudged.JUDGED
    measure = torch.where(
        road_first, int(Measure.PET), torch.where(ego_first, int(Measure.ENTRY_GAP), 0)
    )
    return CrossingVerdicts(
        measure=measure,
        value_s=value,
        line_s=line,
        judged=judged,
        passed=judged & (value >= line - GRID_TOLERANCE_S),
        unjudged=unjudged,
    )
