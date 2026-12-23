"""The lanes a lane goal judges, read from the route alone: the lane the ego starts in and a lane change's or a pull-out's target lane.

A route is a list of segments; each segment lists the parallel lanelets of one stretch
(``lane_ids``) and the one the route prefers (``preferred_lane_id``). The preferred
lanelets, in route order, form the preferred lane. Walking it from the lanelet the ego
starts in, each next preferred lanelet either continues the previous one (it is its
successor in the map) or does not: then the preferred lane jumps sideways, which is the
lane change the route asks for (the shift).

- The start lane: the preferred lanelets from the start up to the shift (or the route's
  end). An avoidance comes back to it.
- A lane change's target lane: the lanelet after the shift with the preferred lanelets
  that continue it, up to the next shift or the route's end. It starts at the shift: the
  lanelets beside the start lane before it are not part of it.

The shift is a lane change only when the lanelet after it lies one lane beside the start
lane: beside the lanelet that continues the start lane in its segment or, where the start
lane ends there (a merge), its predecessor beside the start lane's last lanelet. Two lanes
over is a double lane change; a lanelet that is not beside the start lane at all is not a
lane change. Neither gets a target.

A run that starts off the preferred lane (a lane change into the lane the route already
prefers, or a pull-out from a stop beside the travel lane) has no start lane; its target
is the segment's lane (``segment_lane``): the preferred lanelet of the route segment it
starts in, with the preferred lanelets that continue it. A lane change takes it only when
that lanelet lies one lane beside a lanelet it starts on (``segment_lane_change``): two
lanes over is a double lane change, one not beside it no lane change, as above.

Only IDs are read here (the map's successors and lateral neighbours, ``maps.lanes``); the
caller finds the lanelets under the ego and measures the lanes.
"""

from __future__ import annotations

from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass

# Why a route gives no lane to judge (``RouteLanes.undecided``).
STARTS_OFF_PREFERRED = "starts_off_preferred"
NO_LANE_CHANGE = "no_lane_change"
DOUBLE_LANE_CHANGE = "double_lane_change"
NOT_A_LANE_CHANGE = "not_a_lane_change"
STARTS_OFF_ROUTE = "starts_off_route"


@dataclass(frozen=True)
class RouteLanes:
    """The start lane and, for a lane change or a pull-out, the target lane (lanelet IDs), or why there is none."""

    start: tuple[int, ...] = ()
    target: tuple[int, ...] = ()
    undecided: str | None = None


def _steps(
    origins: Collection[int],
    goals: Collection[int],
    neighbors: Mapping[int, Collection[int]],
    stretch: Collection[int],
) -> int | None:
    """The fewest sideways steps from any of `origins` to any of `goals` through lateral neighbours within `stretch`, or None."""
    seen, frontier, steps = set(origins), list(origins), 0
    while frontier:
        if any(lane in goals for lane in frontier):
            return steps
        following = []
        for current in frontier:
            for lane in neighbors.get(current, ()):
                if lane in stretch and lane not in seen:
                    seen.add(lane)
                    following.append(lane)
        frontier, steps = following, steps + 1
    return None


def _continues(
    preferred: Sequence[int], first: int, successors: Mapping[int, Sequence[int]]
) -> int:
    """The last index from `first` at which each preferred lanelet continues the one before it."""
    last = first
    while last + 1 < len(preferred) and preferred[last + 1] in successors.get(preferred[last], ()):
        last += 1
    return last


def route_lanes(
    segments: Sequence[tuple[Sequence[int], int | None]],
    under_start: Collection[int],
    successors: Mapping[int, Sequence[int]],
    neighbors: Mapping[int, Collection[int]],
    *,
    lane_change: bool,
) -> RouteLanes:
    """The start lane, and for a lane change its target lane, of a route (see the module notes).

    segments: the route's segments in order, each its lane IDs and its preferred lane ID
    (None for none). under_start: the lanelets under the ego's box centre on its first
    row; the start is the first preferred lanelet among them, in route order.
    successors, neighbors: the map's lane successors and same-direction lateral
    neighbours (``maps.lanes.lane_successors``, ``lane_neighbors``).
    """
    owner: list[int] = []  # the segment of each preferred lanelet
    preferred: list[int] = []
    for index, (_, lane) in enumerate(segments):
        if lane is not None:
            owner.append(index)
            preferred.append(lane)
    first = next((k for k, lane in enumerate(preferred) if lane in under_start), None)
    if first is None:
        return RouteLanes(undecided=STARTS_OFF_PREFERRED)
    end = _continues(preferred, first, successors)
    start = tuple(preferred[first : end + 1])
    if not lane_change:
        return RouteLanes(start=start)
    if end + 1 == len(preferred):
        return RouteLanes(start=start, undecided=NO_LANE_CHANGE)
    before, shifted = preferred[end], preferred[end + 1]
    stretch = set(segments[owner[end + 1]][0])
    predecessors: dict[int, list[int]] = {}
    for lane, following in successors.items():
        for after in following:
            predecessors.setdefault(after, []).append(lane)
    continued = [lane for lane in successors.get(before, ()) if lane in stretch]
    if continued:
        steps = _steps(continued, {shifted}, neighbors, stretch)
    else:  # the start lane ends here: a merge into the lane beside it
        steps = _steps(
            {before}, predecessors.get(shifted, ()), neighbors, set(segments[owner[end]][0])
        )
    if not steps:
        return RouteLanes(start=start, undecided=NOT_A_LANE_CHANGE)
    if steps > 1:
        return RouteLanes(start=start, undecided=DOUBLE_LANE_CHANGE)
    target = preferred[end + 1 : _continues(preferred, end + 1, successors) + 1]
    return RouteLanes(start=start, target=tuple(target))


def located_lanelet(
    segments: Sequence[tuple[Sequence[int], int | None]], lanelets: Collection[int]
) -> tuple[int, int] | None:
    """The first of `lanelets`, in route order, that a route segment preferring a lane holds: that segment's index and the lanelet; None when none is."""
    return next(
        (
            (k, lane)
            for k, (lanes, preferred) in enumerate(segments)
            if preferred is not None
            for lane in lanes
            if lane in lanelets
        ),
        None,
    )


def segment_lane(
    segments: Sequence[tuple[Sequence[int], int | None]],
    owner: int,
    successors: Mapping[int, Sequence[int]],
) -> tuple[int, ...]:
    """The preferred lane of route segment `owner` (``located_lanelet``): its preferred lanelet with the preferred lanelets that continue it, up to the next shift or the route's end.

    segments: the route's segments in order, each its lane IDs and its preferred lane ID;
    successors: the map's lane successors. A segment that prefers no lane is an error.
    """
    if segments[owner][1] is None:
        raise ValueError(f"route segment {owner} prefers no lane")
    preferred = [lane for _, lane in segments if lane is not None]
    first = sum(1 for _, lane in segments[:owner] if lane is not None)
    return tuple(preferred[first : _continues(preferred, first, successors) + 1])


def segment_lane_change(
    segments: Sequence[tuple[Sequence[int], int | None]],
    under_start: Collection[int],
    successors: Mapping[int, Sequence[int]],
    neighbors: Mapping[int, Collection[int]],
) -> RouteLanes:
    """The target lane of a lane change that starts off the preferred lane: its segment's lane (``segment_lane``), when one lane beside the start.

    The segment is the first that prefers a lane and holds a lanelet of `under_start` (the
    lanelets under the ego's box centre on its first row); none: ``STARTS_OFF_ROUTE``. Its
    preferred lanelet must be one sideways step, within the segment, from a lanelet of
    `under_start` there: more is ``DOUBLE_LANE_CHANGE``, none ``NOT_A_LANE_CHANGE``, as for
    a start on the preferred lane (``route_lanes``).
    """
    found = located_lanelet(segments, under_start)
    if found is None:
        return RouteLanes(undecided=STARTS_OFF_ROUTE)
    owner = found[0]
    target = segment_lane(segments, owner, successors)
    stretch = set(segments[owner][0])
    steps = _steps(set(under_start) & stretch, {target[0]}, neighbors, stretch)
    if not steps:
        return RouteLanes(undecided=NOT_A_LANE_CHANGE)
    if steps > 1:
        return RouteLanes(undecided=DOUBLE_LANE_CHANGE)
    return RouteLanes(target=target)
