"""Join broken object tracks once per Scene, before any evaluator.

``find_track_aliases`` finds short, nonoverlapping continuations in one recorded
Scene; ``merge_scene_tracks`` applies the same aliases to recorded or executed
Scenes. No evaluator has private aliases, and no Source is preprocessed automatically.
``find_kept_track_joins`` closes longer gaps, only for road users a caller keeps
(a scene's yielding targets), on a recording whose short-gap aliases are applied.

Matches use the same public category, similar median box dimensions and heading,
and the earlier piece's fitted velocity. Position tolerances and time limits are
configurable. Both ends must have a clearly better candidate; uncertain links
stay separate. Ignored IDs never participate. The earliest piece names a chain.

These CPU preprocessing functions accept NumPy Scenes. Boxes and cylinders with
known XY, facing and size can match; polygons and missing geometry are retained
unchanged. Merging changes only IDs and refuses aliases that put two
observations of one joined track on the same row, across every geometry group.
No rows are interpolated and no velocities, categories or sensor payloads are
rewritten. A caller must use one alias map for every version of the same scene;
it must never apply it to a different recording.
"""

from __future__ import annotations

from collections.abc import Iterator, Mapping
from dataclasses import dataclass, fields, replace
from typing import Any

import numpy as np
import torch
from t4scene import T4Scene
from t4scene.data.array_ops import is_tensor

from e2e_devkit.common.validation import (
    require_float,
    require_int,
    require_mapping,
    require_string_tuple,
    require_text,
)
from e2e_devkit.data.annotations import cylinder_box_extents
from e2e_devkit.data.scene_boxes import track_id_codes
from e2e_devkit.data.scene_times import require_grid_times, scene_step_s
from e2e_devkit.evaluation.object_kinds import (
    ROAD_USER_TYPES,
    VEHICLE_CATEGORIES,
)
from e2e_devkit.geometry.angles import wrap_angle
from e2e_devkit.sim.kinematics import fitted_velocities


@dataclass(frozen=True, kw_only=True)
class PositionTolerance:
    """How far (m) a piece may start from where the earlier piece was heading.

    ``base_m + per_ego_m * d + per_s_m * s + per_s2_m * s**2 + travel_fraction * v * s``,
    with d the earlier piece's distance (m) from the ego where it ended, s the
    gap (s) between the two pieces, and v the earlier piece's speed (m/s) where it
    ended. base_m and per_ego_m describe the tracker's position noise, which grows
    with range; the other terms how far a road user strays from a straight line
    during the gap (per_s2_m: half its acceleration; travel_fraction: a share of
    the distance it travels).
    """

    base_m: float
    per_ego_m: float = 0.0
    per_s_m: float = 0.0
    per_s2_m: float = 0.0
    travel_fraction: float = 0.0

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            require_float(value, name, minimum=0.0)

    def at(self, ego_m: torch.Tensor, gap_s: torch.Tensor, speed_mps: torch.Tensor) -> torch.Tensor:
        """The tolerance (m) for these distances from the ego, gaps and speeds (one shape)."""
        return (
            self.base_m
            + self.per_ego_m * ego_m
            + self.per_s_m * gap_s
            + self.per_s2_m * gap_s * gap_s
            + self.travel_fraction * speed_mps * gap_s
        )


@dataclass(frozen=True, kw_only=True)
class StitchRules:
    """What makes two track pieces one road user (see the module notes).

    The defaults are tuned on recorded yielding scenes; check them on each
    tracker and dataset before preprocessing production evidence.
    Distances are metres, times seconds and angles degrees; a time that is not
    zero must round to at least one row of the layout it is used on.

    The same road user:

    - length_m, length_fraction: the pieces' median lengths differ by at most
      the larger of length_m and length_fraction of the longer one;
    - width_m, width_fraction: the same for their median widths;
    - vehicle_turn_deg: a vehicle's heading changes by at most this from the
      end of one piece to the start of the next (other types turn on the spot);
    - end_fit_s: a piece's velocity where it ends is fitted over this long.

    Stitching:

    - gap_s: a piece starts at most this long after the piece it continues ended;
    - vehicle, other: the position tolerance for vehicles and for other types;
    - rank_per_s: pairs are linked in the order of error / tolerance, plus this
      for every second of rows missing between them, so that the next piece in
      time wins over a later one that fits a little better;
    - repeat_s, repeat_factor: when a piece starts at most repeat_s after the
      earlier one ended, it also fits when it starts within repeat_factor times
      the tolerance of where the earlier piece ended, wherever that one was
      heading. Trackers repeat a box, or give a single box an ID of its own,
      before they hand out a new ID, and a velocity fitted to such rows means
      nothing. 0 turns this off;
    - passes: the most passes over the merged layout.

    Ambiguity:

    - unique: a match must beat the next candidate at both ends by this factor.
      1 disables this guard; the default 1.2 leaves near-equal matches separate;
    - unique_floor: normalized scores below this count as this value when
      comparing a runner-up, so two almost-perfect fits remain ambiguous.
    """

    length_m: float = 0.6
    length_fraction: float = 0.15
    width_m: float = 0.4
    width_fraction: float = 0.2
    vehicle_turn_deg: float = 35.0
    end_fit_s: float = 0.4
    gap_s: float = 0.5
    vehicle: PositionTolerance = PositionTolerance(base_m=1.0, per_ego_m=0.03)
    other: PositionTolerance = PositionTolerance(base_m=0.5, per_ego_m=0.03)
    rank_per_s: float = 2.0
    repeat_s: float = 0.2
    repeat_factor: float = 1.5
    passes: int = 4
    unique: float = 1.2
    unique_floor: float = 0.1

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if name in ("vehicle", "other"):
                if not isinstance(value, PositionTolerance):
                    raise ValueError(f"{name} must be a PositionTolerance")
            elif name == "passes":
                require_int(value, name, minimum=1)
            else:
                require_float(value, name, minimum=0.0)
        for name in ("end_fit_s", "repeat_factor"):
            require_float(getattr(self, name), name, minimum=0.0, inclusive=False)
        require_float(self.unique, "unique", minimum=1.0)
        if self.vehicle_turn_deg > 180.0:
            raise ValueError("vehicle_turn_deg must be at most 180")


@dataclass(frozen=True, kw_only=True)
class JoinRules:
    """How far apart a kept road user's pieces may be (``find_kept_track_joins``).

    The same-road-user tests (box sizes, a vehicle's turn, the end velocity) are
    ``StitchRules``'; these are the longer gaps. The defaults are tuned on
    recorded yielding scenes; check them on a new tracker or dataset.

    - gap_s: a piece starts at most this long after the kept road user ended, or
      ends at most this long before it started;
    - vehicle, other: the position tolerance, which grows with the gap;
    - rank_m_per_s: pieces are compared by their cost, the error plus this for
      every second from the end of one to the start of the other;
    - unique, unique_floor_m: the best piece joins only when no other fitting
      piece costs less than unique (at least 1) times its cost; a cost below the
      floor counts as the floor, so that two near-perfect fits stay ambiguous.
    """

    gap_s: float = 3.0
    vehicle: PositionTolerance = PositionTolerance(base_m=1.0, per_s2_m=1.0, travel_fraction=0.15)
    other: PositionTolerance = PositionTolerance(base_m=0.5, per_s_m=0.5)
    rank_m_per_s: float = 0.5
    unique: float = 2.0
    unique_floor_m: float = 0.1

    def __post_init__(self) -> None:
        for name, value in vars(self).items():
            if name in ("vehicle", "other"):
                if not isinstance(value, PositionTolerance):
                    raise ValueError(f"{name} must be a PositionTolerance")
            else:
                require_float(value, name, minimum=0.0)
        require_float(self.unique, "unique", minimum=1.0)


def _rows(seconds: float, interval_s: float, name: str) -> int:
    """Seconds as rounded whole rows; nonzero limits must round to at least one."""
    rows = round(seconds / interval_s)
    if seconds > 0 and rows < 1:
        raise ValueError(f"{name} ({seconds} s) rounds to zero rows ({interval_s} s each)")
    return rows


def _checked_aliases(aliases: Any, field_name: str = "track aliases") -> dict[str, str]:
    """``{piece ID: road-user ID}`` as a checked copy.

    Keys and values are non-empty text, and a road-user ID is not renamed itself:
    a chain (a to b, b to c) would leave the pieces of one road user apart.
    """
    checked = {
        require_text(piece, f"{field_name} key"): require_text(road_user, f"{field_name} value")
        for piece, road_user in require_mapping(aliases, field_name).items()
    }
    for road_user in checked.values():
        if checked.get(road_user, road_user) != road_user:
            raise ValueError(
                f"{field_name} must name the road user of every piece: {road_user!r} is renamed too"
            )
    return checked


@dataclass(frozen=True)
class _Tracks:
    track_ids: tuple[str, ...]
    types: torch.Tensor
    xy: torch.Tensor
    yaw: torch.Tensor
    length: torch.Tensor
    width: torch.Tensor
    valid: torch.Tensor
    first_seen: torch.Tensor  # Full public ID extent, including rows with unusable geometry.
    last_seen: torch.Tensor


def _merge_pieces(users: _Tracks, aliases: Mapping[str, str]) -> _Tracks:
    names: dict[str, int] = {}
    owner = [names.setdefault(aliases.get(name, name), len(names)) for name in users.track_ids]
    ticks, count = users.valid.shape
    group = torch.tensor(owner, dtype=torch.long)
    columns = torch.arange(count)
    source = torch.full((ticks, len(names)), count, dtype=torch.long)
    source.scatter_reduce_(
        1, group.expand(ticks, count), torch.where(users.valid, columns, count), "amin"
    )
    valid = source < count
    source = source.clamp(max=count - 1)

    def merged(values: torch.Tensor) -> torch.Tensor:
        index = source if values.ndim == 2 else source[..., None].expand(-1, -1, 2)
        seen = valid if values.ndim == 2 else valid[..., None]
        return torch.where(seen, values.gather(1, index), 0.0)

    first = torch.full((len(names),), count, dtype=torch.long).scatter_reduce(
        0, group, columns, "amin"
    )
    return _Tracks(
        tuple(names),
        users.types[first],
        merged(users.xy),
        merged(users.yaw),
        merged(users.length),
        merged(users.width),
        valid,
        torch.full((len(names),), ticks, dtype=torch.long).scatter_reduce(
            0, group, users.first_seen, "amin"
        ),
        torch.full((len(names),), -1, dtype=torch.long).scatter_reduce(
            0, group, users.last_seen, "amax"
        ),
    )


def _unique_matches(
    score: torch.Tensor, a: torch.Tensor, b: torch.Tensor, count: int, rules: StitchRules
) -> torch.Tensor:
    keep = torch.ones(len(score), dtype=torch.bool)
    pairs = torch.arange(len(score))
    for ends in (a, b):
        best = torch.full((count,), torch.inf, dtype=score.dtype).scatter_reduce(
            0, ends, score, "amin"
        )
        winner = torch.full((count,), len(score), dtype=torch.long).scatter_reduce(
            0, ends, torch.where(score == best[ends], pairs, len(score)), "amin"
        )
        second = torch.full_like(best, torch.inf).scatter_reduce(
            0, ends, torch.where(pairs != winner[ends], score, torch.inf), "amin"
        )
        keep &= (pairs == winner[ends]) & (
            second[ends] > rules.unique * best[ends].clamp(min=rules.unique_floor)
        )
    return keep


@dataclass(frozen=True)
class _Pieces:
    """Where each column of a layout starts and ends: `(A,)`, positions and the velocity `(A, 2)`.

    length and width are its median box sides; end_velocity is fitted over its
    last ``end_fit_s``; end_ego_m is its distance from the ego where it ends.
    """

    seen: torch.Tensor
    types: torch.Tensor
    length: torch.Tensor
    width: torch.Tensor
    first: torch.Tensor
    last: torch.Tensor
    start_xy: torch.Tensor
    start_yaw: torch.Tensor
    end_xy: torch.Tensor
    end_yaw: torch.Tensor
    end_velocity: torch.Tensor
    end_ego_m: torch.Tensor


def _median(values: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """The median over the valid rows of each column, `(T, A)` to `(A,)`; NaN without one."""
    ordered = torch.where(valid, values, torch.inf).sort(dim=0).values
    count = valid.sum(dim=0)
    low = ((count - 1).clamp(min=0) // 2)[None]
    high = (count // 2).clamp(max=len(values) - 1)[None]
    middle = (ordered.gather(0, low)[0] + ordered.gather(0, high)[0]) / 2
    return torch.where(count > 0, middle, torch.nan)


def _pieces(users: _Tracks, ego_xy: torch.Tensor, interval_s: float, rules: StitchRules) -> _Pieces:
    valid = users.valid
    ticks, count = valid.shape
    if ego_xy.shape != (ticks, 2):
        raise ValueError("ego_xy must hold the ego's position on every row of the layout")
    columns = torch.arange(count, device=valid.device)
    marks = valid.to(torch.int8)
    first = marks.argmax(dim=0)
    last = ticks - 1 - marks.flip(0).argmax(dim=0)
    # At a piece's last tick only the ticks before it are valid: the fit looks back.
    velocity, _ = fitted_velocities(
        users.xy,
        valid,
        half_window_rows=_rows(rules.end_fit_s, interval_s, "end_fit_s"),
        interval_s=interval_s,
    )
    length, width = users.length, users.width
    end_xy = users.xy[last, columns]
    return _Pieces(
        seen=valid.any(dim=0),
        types=users.types,
        length=_median(length, valid),
        width=_median(width, valid),
        first=first,
        last=last,
        start_xy=users.xy[first, columns],
        start_yaw=users.yaw[first, columns],
        end_xy=end_xy,
        end_yaw=users.yaw[last, columns],
        end_velocity=velocity[last, columns],
        end_ego_m=torch.linalg.vector_norm(end_xy - ego_xy[last], dim=-1),
    )


def _fit(
    pieces: _Pieces,
    a: torch.Tensor,
    b: torch.Tensor,
    *,
    interval_s: float,
    rules: StitchRules,
    vehicle: PositionTolerance,
    other: PositionTolerance,
    repeat_ticks: int,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """For pairs of pieces `(P,)`: how far (m) b starts from where a was heading, the tolerance, and the gap in ticks.

    The error is +inf where a and b cannot be one road user: another type,
    another box size, or a vehicle that turned more than ``vehicle_turn_deg``.
    """
    gap = pieces.first[b] - pieces.last[a]
    seconds = gap * interval_s
    is_vehicle = torch.isin(pieces.types[a], torch.tensor(VEHICLE_CATEGORIES, device=a.device))
    length_a, length_b = pieces.length[a], pieces.length[b]
    width_a, width_b = pieces.width[a], pieces.width[b]
    turn = pieces.start_yaw[b] - pieces.end_yaw[a]
    turn = torch.rad2deg(wrap_angle(turn).abs())
    same = (
        (pieces.types[a] == pieces.types[b])
        & (
            (length_a - length_b).abs()
            <= (rules.length_fraction * torch.maximum(length_a, length_b)).clamp(min=rules.length_m)
        )
        & (
            (width_a - width_b).abs()
            <= (rules.width_fraction * torch.maximum(width_a, width_b)).clamp(min=rules.width_m)
        )
        & (~is_vehicle | (turn <= rules.vehicle_turn_deg))
    )
    expected = pieces.end_xy[a] + pieces.end_velocity[a] * seconds[:, None]
    error = torch.linalg.vector_norm(expected - pieces.start_xy[b], dim=-1)
    if repeat_ticks:
        ended = torch.linalg.vector_norm(pieces.end_xy[a] - pieces.start_xy[b], dim=-1)
        error = torch.where(
            gap <= repeat_ticks, torch.minimum(error, ended / rules.repeat_factor), error
        )
    speed = torch.linalg.vector_norm(pieces.end_velocity[a], dim=-1)
    ego_m = pieces.end_ego_m[a]
    tolerance = torch.where(
        is_vehicle, vehicle.at(ego_m, seconds, speed), other.at(ego_m, seconds, speed)
    )
    return torch.where(same, error, torch.inf), tolerance, gap


def _following(pieces: _Pieces, gap_ticks: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Every pair `(P,)` of a piece a and a piece b that starts 1 to gap_ticks after a ended.

    A layout has thousands of pieces and every pair would be millions, so the
    pairs are read off the pieces sorted by their first tick.
    """
    device = pieces.first.device
    order = torch.argsort(pieces.first, stable=True)
    starts = pieces.first[order].contiguous()
    low = torch.searchsorted(starts, pieces.last + 1)
    high = torch.searchsorted(starts, pieces.last + gap_ticks, right=True)
    counts = torch.where(pieces.seen, high - low, 0).clamp(min=0)
    a = torch.repeat_interleave(torch.arange(len(order), device=device), counts)
    within = torch.arange(len(a), device=device) - torch.repeat_interleave(
        counts.cumsum(dim=0) - counts, counts
    )
    b = order[torch.repeat_interleave(low, counts) + within]
    both = pieces.seen[b]
    return a[both], b[both]


def _best_first(score: torch.Tensor, a: torch.Tensor, b: torch.Tensor, count: int) -> torch.Tensor:
    """Which pairs `(P,)` a greedy one-to-one linking takes, best score first.

    A pair is linked unless a better pair already used its a or its b; a tie
    goes to the earlier pair. In rounds on the device: every pair that is the
    best one left for both its a and its b is linked at once.
    """
    device = score.device
    pairs = len(score)
    order = torch.argsort(score, stable=True)
    rank = torch.empty_like(order)
    rank[order] = torch.arange(pairs, device=device)
    linked = torch.zeros(pairs, dtype=torch.bool, device=device)
    left = torch.ones(pairs, dtype=torch.bool, device=device)
    while bool(left.any()):
        key = torch.where(left, rank, pairs)
        best_a = torch.full((count,), pairs, device=device).scatter_reduce(0, a, key, "amin")
        best_b = torch.full((count,), pairs, device=device).scatter_reduce(0, b, key, "amin")
        mutual = left & (key == best_a[a]) & (key == best_b[b])
        linked |= mutual
        used_a = torch.zeros(count, dtype=torch.bool, device=device)
        used_b = torch.zeros(count, dtype=torch.bool, device=device)
        used_a[a[mutual]] = True
        used_b[b[mutual]] = True
        left &= ~(used_a[a] | used_b[b])
    return linked


def _stitch_pass(
    users: _Tracks, ego_xy: torch.Tensor, interval_s: float, rules: StitchRules
) -> dict[str, str]:
    """One pass: ``{column ID: ID of the column it continues, through every link}``."""
    count = len(users.track_ids)
    device = users.valid.device
    pieces = _pieces(users, ego_xy, interval_s, rules)
    a, b = _following(pieces, _rows(rules.gap_s, interval_s, "gap_s"))
    # Missing geometry cannot shorten an ID's public lifetime or hide coexistence.
    separate = users.last_seen[a] < users.first_seen[b]
    a, b = a[separate], b[separate]
    error, tolerance, gap = _fit(
        pieces,
        a,
        b,
        interval_s=interval_s,
        rules=rules,
        vehicle=rules.vehicle,
        other=rules.other,
        repeat_ticks=_rows(rules.repeat_s, interval_s, "repeat_s"),
    )
    fits = error <= tolerance
    a, b = a[fits], b[fits]
    score = error[fits] / tolerance[fits].clamp(min=torch.finfo(torch.float64).tiny)
    score += (rules.rank_per_s * interval_s) * (gap[fits] - 1)
    if rules.unique > 1.0:
        unambiguous = _unique_matches(score, a, b, count, rules)
        a, b, score = a[unambiguous], b[unambiguous], score[unambiguous]
    # The guard already leaves at most one pair per endpoint, so all survive.
    # Greedy selection matters only with the ambiguity guard disabled (unique=1).
    linked = _best_first(score, a, b, count)
    # Follow the links back to the first piece of each chain.
    columns = torch.arange(count, device=device)
    root = columns.clone()
    root[b[linked]] = a[linked]
    while not torch.equal(root[root], root):
        root = root[root]
    return {
        track_id: users.track_ids[first]
        for column, (track_id, first) in enumerate(zip(users.track_ids, root.tolist(), strict=True))
        if first != column
    }


def _stitch_pieces(
    users: _Tracks,
    ego_xy: torch.Tensor,
    *,
    interval_s: float,
    rules: StitchRules | None = None,
) -> dict[str, str]:
    """``{piece ID: road-user ID}`` for every piece that continues an earlier one.

    ego_xy `(T, 2)`: the ego's position on the layout's rows, on its device.
    """
    rules = StitchRules() if rules is None else rules

    aliases: dict[str, str] = {}
    current = users
    for _ in range(rules.passes):
        links = _stitch_pass(current, ego_xy, interval_s, rules)
        if not links:
            break
        aliases = {piece: links.get(owner, owner) for piece, owner in aliases.items()} | links
        current = _merge_pieces(users, aliases)
    return aliases


def _join_round(
    users: _Tracks,
    ego_xy: torch.Tensor,
    kept_ids: list[str],
    interval_s: float,
    rules: StitchRules,
    join: JoinRules,
) -> dict[str, str]:
    """One round: ``{piece ID: kept ID}`` for the pieces that join a kept road user now."""
    count = len(users.track_ids)
    column = {track_id: index for index, track_id in enumerate(users.track_ids)}
    kept = torch.tensor([column[track_id] for track_id in kept_ids], dtype=torch.long)
    pieces = _pieces(users, ego_xy, interval_s, rules)
    free = pieces.seen.clone()
    free[kept] = False
    # Every kept road user with every column, `(K * A,)`: as the piece after its end
    # (the first K rows of the costs below), then as the piece before its start.
    keeper = kept.repeat_interleave(count)
    candidate = torch.arange(count).repeat(len(kept))
    gap_ticks = _rows(join.gap_s, interval_s, "gap_s")
    costs = []
    for a, b in ((keeper, candidate), (candidate, keeper)):
        error, tolerance, gap = _fit(
            pieces,
            a,
            b,
            interval_s=interval_s,
            rules=rules,
            vehicle=join.vehicle,
            other=join.other,
            repeat_ticks=0,
        )
        # Missing geometry cannot shorten an ID's public lifetime or hide coexistence.
        separate = users.last_seen[a] < users.first_seen[b]
        fits = free[candidate] & separate & (gap >= 1) & (gap <= gap_ticks) & (error <= tolerance)
        cost = torch.where(fits, error + (join.rank_m_per_s * interval_s) * gap, torch.inf)
        costs.append(cost.reshape(len(kept), count))
    cost = torch.cat(costs)
    best, piece = cost.min(dim=1)
    next_best = cost.scatter(1, piece[:, None], torch.inf).amin(dim=1)
    alone = torch.isfinite(best) & ~(next_best < join.unique * best.clamp(min=join.unique_floor_m))
    # A piece joins only the road user it fits best, even when that one takes another piece first.
    rows = torch.arange(len(cost))
    takes = alone & (cost.argmin(dim=0)[piece] == rows)
    owners = kept.repeat(2)
    return {
        users.track_ids[joining]: users.track_ids[owner]
        for joining, owner in zip(piece[takes].tolist(), owners[takes].tolist(), strict=True)
    }


# Each geometry group's time-to-object offsets in an ObjectSequence.
_OFFSETS = {"boxes": "box_offsets", "cylinders": "cylinder_offsets", "polygons": "polygon_offsets"}


def _groups(scene: T4Scene) -> Iterator[tuple[str, Any, np.ndarray]]:
    """Each geometry group of the Scene with the row index of every object."""
    sequence = scene.annotations
    if sequence is None:
        raise ValueError("track preprocessing needs annotations")
    if is_tensor(scene.timestamps_ns) or any(
        is_tensor(getattr(sequence, field.name)) for field in fields(sequence)
    ):
        raise ValueError("track preprocessing needs NumPy time rows")
    for name, group in sequence.values.iter_groups():
        if any(is_tensor(getattr(group, field.name)) for field in fields(group)):
            raise ValueError("track preprocessing needs NumPy annotations")
        offsets = getattr(sequence, _OFFSETS[name])
        if offsets is None or is_tensor(offsets):
            raise ValueError("track preprocessing needs NumPy time offsets")
        yield name, group, np.repeat(np.arange(len(sequence.available)), np.diff(offsets))


def _known(values: np.ndarray | torch.Tensor | None, count: int) -> np.ndarray:
    """Per object, whether every value is unmasked and finite."""
    if values is None:
        return np.zeros(count, bool)
    data = np.ma.asarray(values)
    raw = np.asarray(np.ma.getdata(data)).reshape(count, -1)
    return ~np.ma.getmaskarray(data).reshape(count, -1).any(axis=1) & np.isfinite(raw).all(axis=1)


def _observations(
    scene: T4Scene, ignored: set[str]
) -> tuple[list[np.ndarray], list[np.ndarray], list[tuple[np.ndarray, ...]]]:
    """Per geometry group: every identified observation's id and row, and the usable road-user ones."""
    # Every identified observation (for the tracks' extents) and the usable road-user ones,
    # each starting with an empty one so that a Scene without any still concatenates.
    named_ids = [np.empty(0, dtype=str)]
    named_ticks = [np.empty(0, dtype=np.int64)]
    seen = [
        (
            np.empty(0, dtype=object),
            np.empty(0, dtype=np.int64),
            *[np.empty(0)] * 5,
            np.empty(0, dtype=np.int64),
        )
    ]
    for name, group, ticks in _groups(scene):
        if group.track_ids is None:
            continue
        names = np.array(group.track_ids, dtype=object)
        named = names != None  # noqa: E711 (elementwise on an object array)
        named_ids.append(names[named])
        named_ticks.append(ticks[named])
        if name == "polygons" or not len(group):
            continue
        count = len(group)
        if group.headings is None or group.labels is None or group.dimensions is None:
            continue
        sizes = (
            cylinder_box_extents(group.dimensions)
            if name == "cylinders"
            else group.dimensions[:, :2]
        )
        known = (
            _known(group.positions[:, :2], count)
            & _known(group.headings, count)
            & _known(group.labels, count)
            & _known(sizes, count)
            & named
            & (names != "")
        )
        take = np.flatnonzero(known)
        ids = names[take]
        label = np.asarray(np.ma.getdata(group.labels), dtype=np.float64)[take].astype(np.int64)
        width_length = np.asarray(np.ma.getdata(sizes), dtype=np.float64)[take]
        usable = (
            ~np.fromiter((track_id in ignored for track_id in ids), dtype=bool, count=len(ids))
            & np.isin(label, list(ROAD_USER_TYPES))
            & (width_length.min(axis=1) > 0)
        )
        take = take[usable]
        ids = ids[usable]
        label = label[usable]
        width_length = width_length[usable]
        position = np.asarray(np.ma.getdata(group.positions), dtype=np.float64)[take]
        seen.append(
            (
                ids,
                ticks[take],
                position[:, 0],
                position[:, 1],
                np.asarray(np.ma.getdata(group.headings), dtype=np.float64)[take],
                width_length[:, 1],
                width_length[:, 0],
                label,
            )
        )
    return named_ids, named_ticks, seen


def _read_tracks(scene: T4Scene, ignored: set[str]) -> _Tracks:
    named_ids, named_ticks, seen = _observations(scene, ignored)
    ids, tick, x, y, heading, length, width, label = map(np.concatenate, zip(*seen, strict=True))
    every = np.concatenate(named_ids)
    every_ticks = np.concatenate(named_ticks)
    # Ids as codes in sorted order, on the exact strings (`track_id_codes`).
    vocabulary, codes = track_id_codes([*every.tolist(), *ids.tolist()])
    extent, at = np.unique(codes[: len(every)], return_inverse=True)
    first = np.full(len(extent), np.iinfo(np.int64).max, np.int64)
    last = np.full(len(extent), -1, np.int64)
    np.minimum.at(first, at, every_ticks)
    np.maximum.at(last, at, every_ticks)
    # One column per track with a usable observation, by its first row, then its ID.
    observed, owner = np.unique(codes[len(every) :], return_inverse=True)
    extents = np.searchsorted(extent, observed)
    order = np.lexsort((observed, first[extents]))
    column_of = np.empty(len(observed), np.int64)
    column_of[order] = np.arange(len(observed))
    column = column_of[owner]
    rows, tracks = len(scene.timestamps_ns), len(observed)
    xy = np.zeros((rows, tracks, 2))
    yaw, lengths, widths = (np.zeros((rows, tracks)) for _ in range(3))
    valid = np.zeros((rows, tracks), dtype=bool)
    xy[tick, column] = np.stack([x, y], axis=1)
    yaw[tick, column] = heading
    lengths[tick, column] = length
    widths[tick, column] = width
    valid[tick, column] = True
    # A track's type is its most frequent category, a tie going to the lowest.
    pairs, votes = np.unique(np.stack([column, label]), axis=1, return_counts=True)
    ranked = np.lexsort((pairs[1], -votes, pairs[0]))
    best = ranked[np.unique(pairs[0][ranked], return_index=True)[1]]
    types = pairs[1][best]
    return _Tracks(
        tuple(vocabulary[code] for code in observed[order].tolist()),
        torch.from_numpy(types),
        torch.from_numpy(xy),
        torch.from_numpy(yaw),
        torch.from_numpy(lengths),
        torch.from_numpy(widths),
        torch.from_numpy(valid),
        torch.from_numpy(first[extents][order]),
        torch.from_numpy(last[extents][order]),
    )


def _recorded_tracks(
    scene: T4Scene, rules: StitchRules, ignored_track_ids: tuple[str, ...]
) -> tuple[_Tracks, torch.Tensor, float] | None:
    """The tracks to match, the ego's XY `(T, 2)` and the row interval; None without tracks."""
    if not isinstance(rules, StitchRules):
        raise ValueError("rules must be StitchRules")
    ignored = set(require_string_tuple(ignored_track_ids, "ignored_track_ids"))
    if is_tensor(scene.timestamps_ns):
        raise ValueError("track preprocessing needs NumPy time rows")
    interval_s = scene_step_s(scene)
    for name in ("gap_s", "repeat_s", "end_fit_s"):
        _rows(getattr(rules, name), interval_s, name)
    sequence = scene.annotations
    if sequence is None:
        raise ValueError("track preprocessing needs annotations")
    require_grid_times(scene, sequence.timestamps_ns, name="track preprocessing annotations")
    tracks = _read_tracks(scene, ignored)
    if not tracks.track_ids:
        return None
    if scene.ego is None or scene.ego.poses is None or is_tensor(scene.ego.poses):
        raise ValueError("track preprocessing needs known NumPy ego poses")
    require_grid_times(
        scene, scene.ego.odometry_timestamps_ns, name="track preprocessing ego poses"
    )
    if scene.ego.available is not None:
        if is_tensor(scene.ego.available):
            raise ValueError("track preprocessing needs NumPy ego availability")
        available = np.ma.asarray(scene.ego.available)
        if (
            available.shape != (len(scene.timestamps_ns),)
            or np.ma.getmaskarray(available).any()
            or not available.all()
        ):
            raise ValueError("track preprocessing needs known ego XY on every row")
    ego_xy = np.ma.asarray(scene.ego.poses[:, :2])
    if ego_xy.shape != (len(scene.timestamps_ns), 2) or not _known(ego_xy, len(ego_xy)).all():
        raise ValueError("track preprocessing needs known ego XY on every row")
    return tracks, torch.from_numpy(np.asarray(ego_xy, dtype=np.float64)), interval_s


def find_track_aliases(
    scene: T4Scene, *, rules: StitchRules | None = None, ignored_track_ids: tuple[str, ...] = ()
) -> dict[str, str]:
    """Find ``{piece ID: earliest-piece ID}`` once on one recorded NumPy Scene.

    Ignored IDs are retained in the Scene but never matched. The returned dict
    is an independent copy.
    """
    rules = StitchRules() if rules is None else rules
    recorded = _recorded_tracks(scene, rules, ignored_track_ids)
    if recorded is None:
        return {}
    tracks, ego_xy, interval_s = recorded
    return _stitch_pieces(tracks, ego_xy, interval_s=interval_s, rules=rules)


def find_kept_track_joins(
    scene: T4Scene,
    kept_track_ids: tuple[str, ...],
    *,
    rules: StitchRules | None = None,
    join_rules: JoinRules | None = None,
    ignored_track_ids: tuple[str, ...] = (),
) -> dict[str, str]:
    """``{piece ID: kept ID}``: the pieces of each kept road user that short gaps left apart.

    Run it on a recorded NumPy Scene whose ``find_track_aliases`` aliases are
    applied, with the road users a caller keeps (for example a scene's yielding
    targets), and apply the result with ``merge_scene_tracks`` to the recorded
    Scene and to every executed version after those aliases. The gaps can be
    longer than stitching's (``JoinRules``); box sizes, a vehicle's turn and the
    end velocity are tested as in stitching (``rules``).

    In every round each kept road user looks at the pieces after its end and at
    those before its start. The best-fitting piece on each side joins it, unless
    another piece fits nearly as well (``JoinRules.unique``) or the piece fits
    another kept road user better: that one may reach it in a later round,
    through the pieces in between. Rounds repeat on the merged layout while
    anything joins. A kept road user never joins another, and keeps its ID.
    Ignored IDs and kept IDs not in the Scene are never matched.
    """
    rules = StitchRules() if rules is None else rules
    join_rules = JoinRules() if join_rules is None else join_rules
    if not isinstance(join_rules, JoinRules):
        raise ValueError("join_rules must be JoinRules")
    wanted = set(require_string_tuple(kept_track_ids, "kept_track_ids"))
    recorded = _recorded_tracks(scene, rules, ignored_track_ids)
    if recorded is None:
        return {}
    tracks, ego_xy, interval_s = recorded
    _rows(join_rules.gap_s, interval_s, "gap_s")
    kept_ids = [track_id for track_id in tracks.track_ids if track_id in wanted]
    joined: dict[str, str] = {}
    current = tracks
    while kept_ids:
        links = _join_round(current, ego_xy, kept_ids, interval_s, rules, join_rules)
        if not links:
            break
        joined |= links
        current = _merge_pieces(tracks, joined)
    return joined


def merge_scene_tracks(scene: T4Scene, aliases: Mapping[str, str]) -> T4Scene:
    """Return a Scene with joined public IDs, preserving every measured observation.

    Refuse aliases if two observations of one owner share a Scene row, including
    observations in different geometry groups. Unknown IDs remain unknown.
    A piece may be renamed even when its owner is outside the Scene. Build
    model_data after preprocessing; nonempty model-owned caches cannot be safely
    rewritten here. Input Scenes and the caller's mapping are never mutated.
    """
    aliases = _checked_aliases(aliases)
    if not aliases:
        return scene
    if scene.model_data:
        raise ValueError("build model_data after track preprocessing")
    sequence = scene.annotations
    if sequence is None:
        raise ValueError("track preprocessing needs annotations")
    seen: dict[tuple[int, str], str] = {}
    values = {}
    for name, group, ticks in _groups(scene):
        names: list[str | None] = []
        for row, track_id in enumerate(() if group.track_ids is None else group.track_ids):
            owner = None if track_id is None else aliases.get(track_id, track_id)
            if track_id is not None:
                owner = aliases.get(track_id, track_id)
                key = (int(ticks[row]), owner)
                if key in seen:
                    raise ValueError(
                        f"track IDs {seen[key]!r} and {track_id!r} name owner {owner!r} "
                        f"on the same Scene row {key[0]}"
                    )
                seen[key] = track_id
            names.append(owner)
        values[name] = group if group.track_ids is None else replace(group, track_ids=tuple(names))
    return replace(scene, annotations=replace(sequence, values=replace(sequence.values, **values)))


#: How many rows before the earlier piece's last row a later piece's lone first row may lie.
SWITCH_LEAD_ROWS = 2


def drop_switch_rows(
    scene: T4Scene, aliases: Mapping[str, str]
) -> tuple[T4Scene, tuple[tuple[str, int], ...]]:
    """Return a Scene without the doubled observation on a tracker's switch rows.

    A tracker that switches a road user's ID reports both IDs on its switch frame:
    the earlier piece's last row is the later piece's first. A recording sampled less
    often than its source may lose that frame while a run of the same drive keeps it,
    so two pieces of one owner (``aliases``) share that row. There the earlier
    piece's observation is dropped and the later one's kept. A run's replay can also
    land that frame up to ``SWITCH_LEAD_ROWS`` rows before the earlier piece's last
    row: the later piece's first observation is then alone (its next, if any, comes
    only after the earlier piece ends), and that lone observation is dropped instead.
    Every other row two pieces of one owner share is left as it is, for
    ``merge_scene_tracks`` to refuse: a longer overlap, a lone row further ahead, the
    later piece going on before the earlier ends, the earlier piece coming back, two
    pieces that start on the same row, or three pieces. Returns the Scene and the
    dropped observations as (track ID, row) pairs, by row. Input Scenes and the
    caller's mapping are never mutated.
    """
    aliases = _checked_aliases(aliases)
    if not aliases:
        return scene, ()
    if scene.model_data:
        raise ValueError("build model_data after track preprocessing")
    sequence = scene.annotations
    if sequence is None:
        raise ValueError("track preprocessing needs annotations")
    groups = list(_groups(scene))
    count = len(sequence.available)
    # Every observation of the groups that carry IDs, in group order; `known` keeps those
    # with an ID: each one's piece and row.
    names = np.array(
        [track_id for _, group, _ in groups for track_id in (group.track_ids or ())], dtype=object
    )
    identified = [ticks for _, group, ticks in groups if group.track_ids is not None]
    ticks = np.concatenate(identified) if identified else np.empty(0, np.int64)
    known = np.flatnonzero(names != None)  # noqa: E711 (elementwise on an object array)
    if not len(known):
        return scene, ()
    names_known, piece = track_id_codes(names[known].tolist())
    pieces = np.array(names_known, dtype=object)
    owner = track_id_codes([aliases.get(track_id, track_id) for track_id in names_known])[1]
    row = ticks[known].astype(np.int64)
    first = np.full(len(pieces), count, np.int64)
    last = np.full(len(pieces), -1, np.int64)
    np.minimum.at(first, piece, row)
    np.maximum.at(last, piece, row)
    # Each piece's row after its first (count for a piece of one row).
    following = np.full(len(pieces), count, np.int64)
    later_rows = row > first[piece]
    np.minimum.at(following, piece[later_rows], row[later_rows])
    # Each (owner, row) cell with its distinct pieces, sorted by cell. A cell exactly two
    # pieces share that is the later piece's first row (the earlier piece started before)
    # is a switch when it is also the earlier piece's last row, and the later piece's lone
    # first row when the earlier piece ends at most SWITCH_LEAD_ROWS rows after it and the
    # later piece has no other row until then.
    cells = np.unique(np.stack([owner[piece] * (count + 1) + row, piece], axis=1), axis=0)
    keys, at, sharing = np.unique(cells[:, 0], return_index=True, return_counts=True)
    pairs = at[sharing == 2]
    a, b = cells[pairs, 1], cells[pairs + 1, 1]
    earlier, later = np.where(first[a] <= first[b], a, b), np.where(first[a] <= first[b], b, a)
    cell_row = keys[sharing == 2] % (count + 1)
    starts = (first[earlier] < cell_row) & (first[later] == cell_row)
    switch = starts & (last[earlier] == cell_row)
    lead = last[earlier] - cell_row
    lone = starts & (lead > 0) & (lead <= SWITCH_LEAD_ROWS) & (following[later] > last[earlier])
    dropped = np.concatenate(
        [
            earlier[switch] * (count + 1) + cell_row[switch],
            later[lone] * (count + 1) + cell_row[lone],
        ]
    )
    if not len(dropped):
        return scene, ()
    keep = np.ones(len(names), bool)
    keep[known] = ~np.isin(piece * (count + 1) + row, dropped)
    values: dict[str, Any] = {}
    offsets: dict[str, Any] = {}
    start = 0
    for name, group, group_ticks in groups:
        size = len(group_ticks)
        kept = keep[start : start + size] if group.track_ids is not None else np.ones(size, bool)
        start += size if group.track_ids is not None else 0
        values[name] = group.take(np.flatnonzero(kept))
        counts = np.bincount(group_ticks[kept], minlength=count)
        offsets[_OFFSETS[name]] = np.concatenate([[0], np.cumsum(counts)]).astype(np.int64)
    observations = zip(
        pieces[dropped // (count + 1)].tolist(), (dropped % (count + 1)).tolist(), strict=True
    )
    return (
        replace(
            scene,
            annotations=replace(sequence, values=replace(sequence.values, **values), **offsets),
        ),
        tuple(sorted(observations, key=lambda observation: (observation[1], observation[0]))),
    )
