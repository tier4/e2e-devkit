"""Who passes a shared spot first, the post-encroachment time (PET) and the entry gap, batched in torch.

Two boxes moving over time cross where their footprints cover the same ground at
a clear angle. The ground is cut into square cells of ``cell_m`` around a
per-episode origin. Every box is sampled on a grid of points at most ``sample_m``
apart along and across it, corners and edges included; each party's grid size is
fixed by its longest box sides, and each sample marks the cell it falls in. The
raster is approximate: a box corner that reaches less than ``sample_m`` into a
cell can miss it. The arithmetic is fixed operation for operation (the order of
the sample sums, numpy's linspace), so a box always marks the same cells. Per cell, each party
keeps its first and last tick in it. A cell both parties covered is a crossing
cell when their headings there differ by more than ``crossing_angle_deg``: the
road user's heading when it last left the cell against the ego's when it first
entered it. A smaller difference is the ego's own way, such as a car ahead in the
same lane.

Order and conflict zone, decided in this sequence:

- road user first: the crossing cells the road user left before the ego entered
  them, when there are at least ``min_cells`` of them;
- ego first: the crossing cells the ego left before the road user entered them,
  with the same minimum;
- no crossing: neither order reaches ``min_cells``: the boxes shared ground only
  along the ego's way, over too few cells, or at the same time (an overlap).

A cell both parties are in on a common tick counts for neither order, so a road
user that overlaps the ego in some cells can still be ordered by its other cells.

The PET is the smallest per-cell number of ticks from the earlier party's last
tick in a cell to the later party's first tick there (ties: the cell with the
smallest index, x first): an earlier party last there on tick t and a later
party first there on tick t + 1 give 1. The
entry gap, defined only when the ego goes first, is the number of ticks from the
ego's first tick in the zone to the road user's first tick in it. Up to the ego's
entry a replayed road user is still where it really was, so the gap stays
meaningful when the road user cannot react to the ego.

Shapes follow ``contacts.collisions.TrackTensors``: B episodes, T ticks on one
time grid, A road users per episode with the road-user axis padded. ``valid``
marks the ticks a party is observed on; a road user never valid (padding) gets
``CrossingOrder.NONE`` and cannot change any other result, whatever its padded
values. Coordinates are any planar metric frame shared by both parties; corners
are ordered front-left, rear-left, rear-right, front-right, as
``geometry.boxes.box_corners`` returns them (the samples run from the
rear-right corner). Everything is computed in float64 on the inputs' device; a
valid box, heading or origin that is not finite is an error. Results are ticks
(seconds are ticks times the caller's interval).
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from enum import IntEnum

import torch

from e2e_devkit.common.validation import require_float, require_int
from e2e_devkit.geometry.angles import wrap_angle

# Box samples rasterized in one step. This bounds one step's temporaries only: the
# ego's sampled cells are kept for the whole batch, so the peak memory grows with
# B x T (about 0.2 GiB on CUDA for one 40 s episode at 0.1 s ticks).
_CHUNK_SAMPLES = 1 << 20
_UNSET = -1


class CrossingOrder(IntEnum):
    """Who passed the shared ground first (see the module notes)."""

    NONE = 0  # never shared a cell with the ego, or a padded road user
    NO_CROSSING = 1
    ROAD_USER_FIRST = 2
    EGO_FIRST = 3


@dataclass(frozen=True, kw_only=True)
class CrossingGrid:
    """Raster and crossing parameters; the defaults are the yielding metric's.

    cell_m: side of the square ground cells, metres. sample_m: largest spacing of
    the points sampled inside a box, metres, at most cell_m. crossing_angle_deg:
    smallest heading difference of a crossing cell, degrees. min_cells: smallest
    number of cells that makes a conflict zone.
    """

    cell_m: float = 0.1
    sample_m: float = 0.05
    crossing_angle_deg: float = 30.0
    min_cells: int = 10

    def __post_init__(self) -> None:
        cell = require_float(self.cell_m, "cell_m", minimum=0.0, inclusive=False)
        sample = require_float(self.sample_m, "sample_m", minimum=0.0, inclusive=False)
        if sample > cell:
            raise ValueError("sample_m must not exceed cell_m")
        angle = require_float(self.crossing_angle_deg, "crossing_angle_deg", minimum=0.0)
        if angle >= 180.0:
            raise ValueError("crossing_angle_deg must be below 180")
        require_int(self.min_cells, "min_cells", minimum=1)


@dataclass(frozen=True)
class Crossings:
    """How each road user shared ground with its episode's ego; every field is `[B, A]` (or `[B, A, 2]`).

    order: ``CrossingOrder`` values. shared_cells: cells both covered; zone_cells:
    the conflict zone. exit_tick / entry_tick: the earlier party's last and the
    later party's first tick in the cell that decides the PET, centred at
    pet_cell_xy. ego_zone_ticks / road_user_zone_ticks: each party's first and last
    tick in the zone. Tick fields are -1 and pet_cell_xy is NaN unless ordered.
    """

    order: torch.Tensor
    shared_cells: torch.Tensor
    zone_cells: torch.Tensor
    exit_tick: torch.Tensor
    entry_tick: torch.Tensor
    pet_cell_xy: torch.Tensor
    ego_zone_ticks: torch.Tensor
    road_user_zone_ticks: torch.Tensor

    @property
    def ordered(self) -> torch.Tensor:
        """`[B, A]` the road user or the ego passed first."""
        return (self.order == CrossingOrder.ROAD_USER_FIRST) | (
            self.order == CrossingOrder.EGO_FIRST
        )

    @property
    def pet_ticks(self) -> torch.Tensor:
        """`[B, A]` the PET in ticks; -1 unless ordered."""
        return torch.where(self.ordered, self.entry_tick - self.exit_tick, _UNSET)

    @property
    def entry_gap_ticks(self) -> torch.Tensor:
        """`[B, A]` ticks from the ego's to the road user's first tick in the zone; -1 unless the ego went first."""
        gap = self.road_user_zone_ticks[..., 0] - self.ego_zone_ticks[..., 0]
        return torch.where(self.order == CrossingOrder.EGO_FIRST, gap, _UNSET)


def _full(size: int, value: int, device: torch.device) -> torch.Tensor:
    """A `(size,)` int64 tensor of `value`."""
    return torch.full((size,), value, dtype=torch.long, device=device)


def _divide(values: torch.Tensor, divisor: float) -> torch.Tensor:
    """True division on every device: CUDA multiplies by the reciprocal of a Python
    scalar, which can move a sample on a cell boundary into the next cell."""
    return values / torch.tensor(divisor, dtype=values.dtype, device=values.device)


def _steps(
    corners: torch.Tensor, party: torch.Tensor, parties: int, sample_m: float
) -> tuple[torch.Tensor, torch.Tensor]:
    """Samples per side of each box, from its party's longest sides: (along, across) `(N,)`."""

    def length(side: torch.Tensor) -> torch.Tensor:
        # sqrt(x*x + y*y) as separate float64 operations, as numpy's norm computes it.
        return torch.sqrt(side[:, 0] * side[:, 0] + side[:, 1] * side[:, 1])

    counts = []
    for side in (corners[:, 3] - corners[:, 2], corners[:, 1] - corners[:, 2]):
        longest = torch.zeros(parties, dtype=torch.float64, device=corners.device)
        longest = longest.scatter_reduce(0, party, length(side), "amax")
        counts.append((torch.ceil(_divide(longest, sample_m)) + 1).long()[party])
    return counts[0], counts[1]


def _fraction(k: torch.Tensor, n: torch.Tensor) -> torch.Tensor:
    """``numpy.linspace(0, 1, n)[k]``: k times the step, the last sample exactly 1."""
    step = 1.0 / (n - 1).clamp(min=1).to(torch.float64)
    return torch.where((k == n - 1) & (n > 1), 1.0, k.to(torch.float64) * step)


def _sample_cells(
    corners: torch.Tensor,
    origin: torch.Tensor,
    along_n: torch.Tensor,
    across_n: torch.Tensor,
    cell_m: float,
) -> Iterator[tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
    """The cell of every sample of every box, in chunks: (box index, ix, iy) per chunk.

    corners `(N, 4, 2)` and origin `(N, 2)` per box; along_n / across_n `(N,)`
    samples per side. The arithmetic is fixed operation for operation (the
    sample sum's order, numpy's linspace), so a box marks the same cells.
    """
    rear_right = corners[:, 2]
    along = corners[:, 3] - corners[:, 2]
    across = corners[:, 1] - corners[:, 2]
    count = along_n * across_n
    total = torch.cumsum(count, 0)
    start = 0
    while start < len(count):
        before = int(total[start - 1]) if start else 0
        stop = int(torch.searchsorted(total, before + _CHUNK_SAMPLES, right=True))
        stop = max(stop, start + 1)
        chunk = count[start:stop]
        owner = torch.repeat_interleave(torch.arange(start, stop, device=corners.device), chunk)
        offset = torch.cumsum(chunk, 0) - chunk
        local = torch.arange(int(chunk.sum()), device=corners.device)
        local = local - torch.repeat_interleave(offset, chunk)
        rows = across_n[owner]
        u = _fraction(local // rows, along_n[owner])
        w = _fraction(local % rows, rows)
        samples = rear_right[owner] + u[:, None] * along[owner] + w[:, None] * across[owner]
        index = torch.floor(_divide(samples - origin[owner], cell_m)).long()
        yield owner, index[:, 0], index[:, 1]
        start = stop


def _check_shapes(
    ego_corners: torch.Tensor,
    ego_yaw: torch.Tensor,
    agent_corners: torch.Tensor,
    agent_valid: torch.Tensor,
    agent_yaw: torch.Tensor,
    ego_valid: torch.Tensor | None,
    origin: torch.Tensor | None,
) -> None:
    """Raise unless the crossing inputs share the [B, T] and road-user axes."""
    batch, ticks = ego_yaw.shape
    roads = agent_valid.shape[-1]
    if (
        ego_corners.shape != (batch, ticks, 4, 2)
        or agent_corners.shape != (batch, ticks, roads, 4, 2)
        or agent_valid.shape != (batch, ticks, roads)
        or agent_yaw.shape != (batch, ticks, roads)
        or (ego_valid is not None and ego_valid.shape != (batch, ticks))
        or (origin is not None and origin.shape != (batch, 2))
    ):
        raise ValueError(
            "crossing inputs must share the [B, T] and road-user axes (see the docstring)"
        )


def _check_finite(
    ego_corners: torch.Tensor,
    ego_yaw: torch.Tensor,
    agent_corners: torch.Tensor,
    agent_valid: torch.Tensor,
    agent_yaw: torch.Tensor,
    ego_valid: torch.Tensor,
    origin: torch.Tensor,
) -> None:
    """Raise unless every valid box, heading and the origin is finite."""
    if not (
        bool(torch.isfinite(ego_corners[ego_valid]).all())
        and bool(torch.isfinite(ego_yaw[ego_valid]).all())
        and bool(torch.isfinite(agent_corners[agent_valid]).all())
        and bool(torch.isfinite(agent_yaw[agent_valid]).all())
        and bool(torch.isfinite(origin[ego_valid.any(dim=1)]).all())
    ):
        raise ValueError("valid boxes, headings and the origin must be finite")


def measure_crossings(
    ego_corners: torch.Tensor,
    ego_yaw: torch.Tensor,
    agent_corners: torch.Tensor,
    agent_valid: torch.Tensor,
    agent_yaw: torch.Tensor,
    *,
    ego_valid: torch.Tensor | None = None,
    origin: torch.Tensor | None = None,
    grid: CrossingGrid | None = None,
) -> Crossings:
    """Measure every road user against its episode's ego; see the module notes.

    ego_corners `(B, T, 4, 2)`, ego_yaw `(B, T)`, ego_valid `(B, T)` (default: every
    tick); agent_corners `(B, T, A, 4, 2)`, agent_valid `(B, T, A)`, agent_yaw
    `(B, T, A)`; yaws in radians. origin `(B, 2)` fixes the cell boundaries
    (default: the centre of each episode's first valid ego box).
    """
    grid = CrossingGrid() if grid is None else grid
    batch, ticks = ego_yaw.shape
    roads = agent_valid.shape[-1]
    if ticks < 1:
        raise ValueError("crossing inputs need at least one tick")
    if agent_valid.dtype != torch.bool or (ego_valid is not None and ego_valid.dtype != torch.bool):
        raise ValueError("agent_valid and ego_valid must be bool masks")
    _check_shapes(ego_corners, ego_yaw, agent_corners, agent_valid, agent_yaw, ego_valid, origin)
    device, cell = ego_corners.device, grid.cell_m
    ego_corners, ego_yaw = ego_corners.double(), ego_yaw.double()
    agent_corners, agent_yaw = agent_corners.double(), agent_yaw.double()
    if ego_valid is None:
        ego_valid = torch.ones(batch, ticks, dtype=torch.bool, device=device)
    if origin is None:
        first = ego_valid.long().argmax(dim=1)
        origin = ego_corners[torch.arange(batch, device=device), first].mean(dim=-2)
    origin = origin.double()
    _check_finite(ego_corners, ego_yaw, agent_corners, agent_valid, agent_yaw, ego_valid, origin)
    pairs = batch * roads

    # The ego, rasterized once per episode: every cell it covers, first and last tick there.
    eb, et = ego_valid.nonzero(as_tuple=True)
    boxes = ego_corners[eb, et]
    along_n, across_n = _steps(boxes, eb, batch, grid.sample_m)
    owners, xs, ys = [], [], []
    for owner, ix, iy in _sample_cells(boxes, origin[eb], along_n, across_n, cell):
        owners.append(owner)
        xs.append(ix)
        ys.append(iy)
    if not owners:
        return _empty(batch, roads, device)
    owner, ix, iy = torch.cat(owners), torch.cat(xs), torch.cat(ys)
    cell_b, cell_t = eb[owner], et[owner]
    # A dense local index per episode: x-major over the episode's ego cells.
    big = torch.iinfo(torch.long).max
    x_lo = _full(batch, big, device).scatter_reduce(0, cell_b, ix, "amin")
    y_lo = _full(batch, big, device).scatter_reduce(0, cell_b, iy, "amin")
    x_hi = _full(batch, -big, device).scatter_reduce(0, cell_b, ix, "amax")
    y_hi = _full(batch, -big, device).scatter_reduce(0, cell_b, iy, "amax")
    present = x_hi >= x_lo
    width = torch.where(present, y_hi - y_lo + 1, 0)
    span = torch.where(present, (x_hi - x_lo + 1) * width, 0)
    base = torch.cumsum(span, 0) - span
    key = base[cell_b] + (ix - x_lo[cell_b]) * width[cell_b] + (iy - y_lo[cell_b])
    ego_key, inverse = torch.unique(key, return_inverse=True)
    cells = len(ego_key)
    ego_in = _full(cells, ticks, device).scatter_reduce(0, inverse, cell_t, "amin")
    ego_out = _full(cells, _UNSET, device).scatter_reduce(0, inverse, cell_t, "amax")
    ego_b = _full(cells, 0, device).scatter(0, inverse, cell_b)
    ego_x = _full(cells, 0, device).scatter(0, inverse, ix)
    ego_y = _full(cells, 0, device).scatter(0, inverse, iy)
    ego_heading = ego_yaw[ego_b, ego_in]

    # Road users: every valid box sampled; only the cells the ego covered are kept.
    ab, at, aa = agent_valid.nonzero(as_tuple=True)
    boxes = agent_corners[ab, at, aa]
    along_n, across_n = _steps(boxes, ab * roads + aa, pairs, grid.sample_m)
    lo = torch.floor(_divide(boxes.amin(dim=-2) - origin[ab], cell)).long() - 1
    hi = torch.floor(_divide(boxes.amax(dim=-2) - origin[ab], cell)).long() + 1
    near = (
        present[ab]
        & (lo[:, 0] <= x_hi[ab])
        & (hi[:, 0] >= x_lo[ab])
        & (lo[:, 1] <= y_hi[ab])
        & (hi[:, 1] >= y_lo[ab])
    )
    ab, at, aa, boxes = ab[near], at[near], aa[near], boxes[near]
    along_n, across_n = along_n[near], across_n[near]
    found_pair, found_cell, found_tick = [], [], []
    for owner, ix, iy in _sample_cells(boxes, origin[ab], along_n, across_n, cell):
        b = ab[owner]
        inside = (ix >= x_lo[b]) & (ix <= x_hi[b]) & (iy >= y_lo[b]) & (iy <= y_hi[b])
        owner, ix, iy, b = owner[inside], ix[inside], iy[inside], b[inside]
        key = base[b] + (ix - x_lo[b]) * width[b] + (iy - y_lo[b])
        index = torch.searchsorted(ego_key, key).clamp(max=cells - 1)
        shared = ego_key[index] == key
        found_pair.append(b[shared] * roads + aa[owner[shared]])
        found_cell.append(index[shared])
        found_tick.append(at[owner[shared]])
    pair = torch.cat(found_pair) if found_pair else _full(0, 0, device)
    if not len(pair):
        return _empty(batch, roads, device)

    # Per (road user, shared cell): the road user's first and last tick there.
    combined, inverse = torch.unique(pair * cells + torch.cat(found_cell), return_inverse=True)
    tick = torch.cat(found_tick)
    entries = len(combined)
    road_in = _full(entries, ticks, device).scatter_reduce(0, inverse, tick, "amin")
    road_out = _full(entries, _UNSET, device).scatter_reduce(0, inverse, tick, "amax")
    pair, index = combined // cells, combined % cells
    ef, el = ego_in[index], ego_out[index]
    road_heading = agent_yaw[pair // roads, road_out, pair % roads]
    difference = road_heading - ego_heading[index]
    difference = wrap_angle(difference).abs()
    crosses = torch.rad2deg(difference) > grid.crossing_angle_deg
    road_first = crosses & (road_out < ef)
    ego_first = crosses & (el < road_in)

    def count(mask: torch.Tensor) -> torch.Tensor:
        return _full(pairs, 0, device).index_add_(0, pair, mask.long())

    shared_cells = count(torch.ones_like(crosses))
    road_count, ego_count = count(road_first), count(ego_first)
    order = _full(pairs, int(CrossingOrder.NONE), device)
    order = torch.where(shared_cells > 0, int(CrossingOrder.NO_CROSSING), order)
    order = torch.where(ego_count >= grid.min_cells, int(CrossingOrder.EGO_FIRST), order)
    order = torch.where(road_count >= grid.min_cells, int(CrossingOrder.ROAD_USER_FIRST), order)
    road_led = order[pair] == CrossingOrder.ROAD_USER_FIRST
    zone = torch.where(road_led, road_first, ego_first & (order[pair] == CrossingOrder.EGO_FIRST))
    earlier = torch.where(road_led, road_out, el)
    later = torch.where(road_led, ef, road_in)

    # The PET cell: the smallest gap, then the smallest cell index.
    gap = torch.where(zone, later - earlier, big)
    least = _full(pairs, big, device).scatter_reduce(0, pair, gap, "amin")
    tied = zone & (gap == least[pair])
    first_key = _full(pairs, big, device).scatter_reduce(
        0, pair, torch.where(tied, index, big), "amin"
    )
    decides = tied & (index == first_key[pair])
    at_pair = pair[decides]
    exit_tick = _full(pairs, _UNSET, device).index_put_((at_pair,), earlier[decides])
    entry_tick = _full(pairs, _UNSET, device).index_put_((at_pair,), later[decides])
    centre = torch.stack((ego_x[index[decides]], ego_y[index[decides]]), -1).double()
    pet_cell = torch.full((pairs, 2), float("nan"), dtype=torch.float64, device=device)
    pet_cell[at_pair] = origin[at_pair // roads] + (centre + 0.5) * cell

    def span_of(first: torch.Tensor, last: torch.Tensor) -> torch.Tensor:
        low = _full(pairs, big, device).scatter_reduce(
            0, pair, torch.where(zone, first, big), "amin"
        )
        high = _full(pairs, _UNSET, device).scatter_reduce(
            0, pair, torch.where(zone, last, _UNSET), "amax"
        )
        return torch.stack((torch.where(low == big, _UNSET, low), high), -1)

    return Crossings(
        order=order.view(batch, roads),
        shared_cells=shared_cells.view(batch, roads),
        zone_cells=count(zone).view(batch, roads),
        exit_tick=exit_tick.view(batch, roads),
        entry_tick=entry_tick.view(batch, roads),
        pet_cell_xy=pet_cell.view(batch, roads, 2),
        ego_zone_ticks=span_of(ef, el).view(batch, roads, 2),
        road_user_zone_ticks=span_of(road_in, road_out).view(batch, roads, 2),
    )


def _empty(batch: int, roads: int, device: torch.device) -> Crossings:
    unset = torch.full((batch, roads), _UNSET, dtype=torch.long, device=device)
    return Crossings(
        order=torch.full((batch, roads), int(CrossingOrder.NONE), dtype=torch.long, device=device),
        shared_cells=torch.zeros(batch, roads, dtype=torch.long, device=device),
        zone_cells=torch.zeros(batch, roads, dtype=torch.long, device=device),
        exit_tick=unset,
        entry_tick=unset.clone(),
        pet_cell_xy=torch.full((batch, roads, 2), float("nan"), dtype=torch.float64, device=device),
        ego_zone_ticks=torch.stack((unset, unset), -1),
        road_user_zone_ticks=torch.stack((unset, unset), -1),
    )
