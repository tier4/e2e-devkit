"""The road borders a batch is judged against: which segments it keeps and what the clearances measure."""

from __future__ import annotations

import math

import pytest
import torch

from e2e_devkit.evaluation.evaluators.batched_replay.segments import NEAR_MISS_M
from e2e_devkit.geometry.boxes import ego_box_reach
from e2e_devkit.geometry.segments import same_level
from e2e_devkit.maps.batch_borders import (
    NEAREST_SEGMENTS,
    ROUTE_MARGIN_M,
    BatchBorders,
    route_gap,
)
from e2e_devkit.sim.batched.metrics import Clearances, ObservedTick


def _origin_poses(count: int) -> torch.Tensor:
    """`count` map-frame poses `[x, y, cos, sin]` at the origin facing +x."""
    pose = torch.zeros(count, 4, dtype=torch.float64)
    pose[:, 2] = 1.0
    return pose


def _short_segments(count: int, y: float) -> torch.Tensor:
    """`count` 0.05 m segments along `y`, one every 0.1 m from x = 0."""
    x = 0.1 * torch.arange(count, dtype=torch.float64)
    y_values = torch.full_like(x, y)
    return torch.stack((torch.stack((x, y_values), -1), torch.stack((x + 0.05, y_values), -1)), 1)


def _borders(*rows: torch.Tensor) -> BatchBorders:
    """A batch whose row `i` keeps every segment of `rows[i]` `(N, 2, 2)`: its route runs through their end points."""
    routes = [
        row.reshape(-1, 2) if len(row) else torch.zeros(1, 2, dtype=torch.float64) for row in rows
    ]
    return BatchBorders(list(rows), routes)


def _kept(local: torch.Tensor, valid: torch.Tensor, segment: torch.Tensor) -> bool:
    """Whether `segment` `(2, 2)` is among the first row's valid nearest segments (identity pose)."""
    return any(torch.allclose(row, segment) for row in local[0][valid[0].all(-1)])


def test_a_refilled_row_is_judged_against_its_new_map() -> None:
    """A row refilled with an episode 1 km away serves the new map's border 2 m to its left, also once its judged points extend its route, never the first map's."""
    first = torch.tensor([[[0.0, 2.0], [10.0, 2.0]]], dtype=torch.float64)
    second = first + 1000.0
    borders = _borders(first, first)
    borders.replace([0], _borders(second))
    pose = _origin_poses(1)
    pose[:, :2] = 1000.0
    path = torch.tensor([[[1050.0, 1000.0]]], dtype=torch.float64)
    local, valid = borders.near(torch.tensor([0]), pose, path)
    assert _kept(local, valid, torch.tensor([[0.0, 2.0], [10.0, 2.0]], dtype=torch.float64))
    assert int(valid[0].all(-1).sum()) == 1


def test_a_long_segment_beside_the_ego_is_kept_though_its_midpoint_is_far() -> None:
    """A 100 m segment 0.5 m beside the ego outranks the many short segments 5 m away."""
    long = torch.tensor([[0.0, 0.5], [100.0, 0.5]], dtype=torch.float64)
    borders = _borders(torch.cat((_short_segments(NEAREST_SEGMENTS, 5.0), long[None])))
    pose = _origin_poses(1)
    assert _kept(*borders.near(torch.tensor([0]), pose), long)


def test_a_cutoff_within_reach_raises() -> None:
    """More nearest segments than kept within `reach` raise; a cutoff beyond `reach` does not."""
    borders = _borders(_short_segments(NEAREST_SEGMENTS + 1, 1.0))
    pose = _origin_poses(1)
    with pytest.raises(ValueError, match="reach"):
        borders.near(torch.tensor([0]), pose, reach=torch.tensor([40.0]))
    borders.near(torch.tensor([0]), pose, reach=torch.tensor([5.0]))


def test_a_path_cutoff_within_the_ego_box_reach_raises() -> None:
    """Dense roadside segments along a judged path push out a border across the ego's front at its end: the path query raises within the ego box's reach, and drops that border without it."""
    side = _short_segments(NEAREST_SEGMENTS, 1.5)
    across = torch.tensor([[42.0, -0.5], [42.0, 0.5]], dtype=torch.float64)
    borders = _borders(torch.cat((side, across[None])))
    pose = _origin_poses(1)
    path = torch.stack((torch.linspace(0.0, 40.0, 41), torch.zeros(41)), -1)[None].double()
    reach = ego_box_reach(torch.tensor([[4.0, 5.0, 2.0, 2.8]], dtype=torch.float64))
    with pytest.raises(ValueError, match="reach"):
        borders.near(torch.tensor([0]), pose, path, reach)
    local, valid = borders.near(torch.tensor([0]), pose, path)
    assert not (local[valid.all(-1)] == across).all(-1).all(-1).any()


def test_the_live_border_distance_raises_when_the_cutoff_is_within_its_margin() -> None:
    """Dense kerb segments behind the ego, beyond its box's reach but within the judging margin, push out a border 0.05 m from its front corner: the live observer raises with the margin and counts the miss as clear without it."""
    angles = torch.linspace(math.pi / 2, 3 * math.pi / 2, NEAREST_SEGMENTS + 1, dtype=torch.float64)
    arc = 4.14 * torch.stack((angles.cos(), angles.sin()), -1)
    kerb = torch.stack((arc[:-1], arc[1:]), 1)
    front = torch.tensor([[[4.05, 1.0], [4.05, 1.02]]], dtype=torch.float64)
    segments = torch.cat((kerb, front))
    tick = ObservedTick(
        scene={
            "ego_shape": torch.tensor([[4.0, 5.0, 2.0, 2.8]]),
            "neighbor_agents_past": torch.zeros(1, 1, 31, 4),
            "agent_shape": torch.zeros(1, 1, 2),
            "lanes": torch.zeros(1, 1, 20, 6),
            "road_borders": torch.zeros(1, 1, 2, 2),
        },
        pose=_origin_poses(1),
        previous_pose=_origin_poses(1),
        speed=torch.zeros(1),
        frame=torch.zeros(1, dtype=torch.long),
        active=torch.ones(1, dtype=torch.bool),
    )
    borders = _borders(segments)
    with pytest.raises(ValueError, match="reach"):
        Clearances(borders=borders, border_margin_m=0.1).observe(tick)
    unguarded = Clearances(borders=borders, border_margin_m=0.0)
    unguarded.observe(tick)
    assert unguarded.results()["border_m"].item() > 0.1


def test_a_batch_without_nearby_segments_has_no_valid_borders() -> None:
    """A batch whose routes have no road-border segment nearby gets only padding, with or without `reach`."""
    empty = torch.zeros(0, 2, 2, dtype=torch.float64)
    borders = _borders(empty, empty)
    pose = _origin_poses(2)
    local, valid = borders.near(torch.tensor([0, 1]), pose, reach=torch.tensor([5.0, 5.0]))
    assert local.shape == (2, NEAREST_SEGMENTS, 2, 2)
    assert not valid.any()


def test_within_reach_keeps_the_nearest_segments_up_to_the_most_a_row_has_within_its_reach() -> (
    None
):
    """With `within_reach`, the polylines are the leading ones of the full query, as many as the row with the most segments within its reach has: 12 segments 1 m beside the first row's pose lie within 1.5 m of it, none of the second row's."""
    near_row = _short_segments(40, 1.0)
    far_row = _short_segments(40, 4.0)
    borders = _borders(near_row, far_row)
    pose, rows, reach = _origin_poses(2), torch.tensor([0, 1]), torch.tensor([1.5, 1.5])
    full_local, full_valid = borders.near(rows, pose, reach=reach)
    local, valid = borders.near(rows, pose, reach=reach, within_reach=True)
    within = 12  # x = 0, 0.1, ..., 1.1: sqrt(x**2 + 1) <= 1.5
    assert local.shape == (2, within, 2, 2)
    assert torch.equal(local, full_local[:, :within])
    assert torch.equal(valid, full_valid[:, :within])


def test_within_reach_without_segments_keeps_one_invalid_column_and_needs_a_reach() -> None:
    empty = torch.zeros(0, 2, 2, dtype=torch.float64)
    borders = _borders(empty)
    local, valid = borders.near(
        torch.tensor([0]), _origin_poses(1), reach=torch.tensor([5.0]), within_reach=True
    )
    assert local.shape == (1, 1, 2, 2)
    assert not valid.any()
    with pytest.raises(ValueError, match="reach"):
        borders.near(torch.tensor([0]), _origin_poses(1), within_reach=True)


def test_borders_along_the_judged_path_are_kept() -> None:
    """A narrowing 110 m ahead is kept when the judged path reaches it, and dropped without the path."""
    ahead = torch.tensor([[109.0, 0.5], [111.0, 0.5]], dtype=torch.float64)
    borders = _borders(torch.cat((_short_segments(NEAREST_SEGMENTS, 3.0), ahead[None])))
    pose = _origin_poses(1)
    path = torch.stack((torch.linspace(0.0, 120.0, 81), torch.zeros(81)), -1)[None].double()
    assert not _kept(*borders.near(torch.tensor([0]), pose), ahead)
    assert _kept(*borders.near(torch.tensor([0]), pose, path), ahead)


def test_each_row_gets_its_own_map_s_nearest_segments_in_its_frame() -> None:
    """Row 0 facing +y sees its one segment and padding; row 1 sees its three segments nearest first."""
    row1 = torch.tensor(
        [[[0.0, 2.0], [1.0, 2.0]], [[1.0, 2.0], [2.0, 2.0]], [[100.0, 2.0], [101.0, 2.0]]],
        dtype=torch.float64,
    )
    row0 = torch.tensor([[[5.0, -1.0], [6.0, -1.0]]], dtype=torch.float64)
    borders = _borders(row0, row1)
    pose = torch.tensor([[0.0, 0.0, 0.0, 1.0], [5.0, 0.0, 1.0, 0.0]], dtype=torch.float64)
    local, valid = borders.near(torch.tensor([0, 1]), pose)
    assert local.shape == (2, NEAREST_SEGMENTS, 2, 2)
    assert valid[0].sum() == 2 and valid[0, 0].all()
    assert torch.allclose(local[0, 0], torch.tensor([[-1.0, -5.0], [-1.0, -6.0]]).double())
    assert local[0, 1:].abs().sum() == 0
    assert valid[1].sum() == 6
    nearest = torch.tensor([[-4.0, 2.0], [-5.0, 2.0], [95.0, 2.0]], dtype=torch.float64)
    assert torch.allclose(local[1, :3, 0], nearest)


def test_clearances_measure_the_map_borders() -> None:
    """An ego between map borders 3 m to each side is 2.05 m from them, whatever its scene holds."""
    shape = torch.tensor([[3.8, 4.8, 1.9]])
    tick = ObservedTick(
        scene={
            "ego_shape": shape,
            "neighbor_agents_past": torch.zeros(1, 1, 31, 4),
            "agent_shape": torch.zeros(1, 1, 2),
            "lanes": torch.zeros(1, 1, 20, 6),
            "road_borders": torch.zeros(1, 1, 2, 2),
        },
        pose=torch.tensor([[100.0, 50.0, 1.0, 0.0]], dtype=torch.float64),
        previous_pose=torch.tensor([[100.0, 50.0, 1.0, 0.0]], dtype=torch.float64),
        speed=torch.zeros(1),
        frame=torch.zeros(1, dtype=torch.long),
        active=torch.ones(1, dtype=torch.bool),
    )
    sides = torch.tensor(
        [[[90.0, 53.0], [110.0, 53.0]], [[90.0, 47.0], [110.0, 47.0]]], dtype=torch.float64
    )
    mapped = Clearances(borders=_borders(sides), border_margin_m=NEAR_MISS_M)
    mapped.observe(tick)
    assert mapped.results()["border_m"].item() == pytest.approx(3.0 - 1.9 / 2)


def test_a_border_past_the_recorded_route_is_found_along_the_plan() -> None:
    """A row recorded from x = -10 to 0 whose plan runs on to x = 120 finds the border across x = 119: the plan's points join the row's route instead of leaving the row to the 100 m around the recording."""
    across = torch.tensor([[[119.0, -2.0], [119.0, 2.0]]], dtype=torch.float64)
    route = torch.stack((torch.linspace(-10.0, 0.0, 11), torch.zeros(11)), -1).double()
    borders = BatchBorders([across], [route])
    assert bool(borders.padding.all())
    pose = _origin_poses(1)
    path = torch.stack((torch.linspace(0.0, 120.0, 121), torch.zeros(121)), -1)[None].double()
    reach = torch.tensor([3.0], dtype=torch.float64)
    local, valid = borders.near(torch.tensor([0]), pose, path, reach)
    assert _kept(local, valid, across[0])


def test_exactly_the_kept_number_of_segments_within_reach_does_not_raise() -> None:
    """`NEAREST_SEGMENTS` segments within `reach` and one more 70 m away keep every segment within reach, so the query does not raise; one more within reach does."""
    beside = _short_segments(NEAREST_SEGMENTS, 1.0)
    far = torch.tensor([[[0.0, 70.0], [1.0, 70.0]]], dtype=torch.float64)
    pose = _origin_poses(1)
    reach = torch.tensor([40.0], dtype=torch.float64)
    _borders(torch.cat((beside, far))).near(torch.tensor([0]), pose, reach=reach)
    with pytest.raises(ValueError, match="reach"):
        _borders(_short_segments(NEAREST_SEGMENTS + 1, 1.0)).near(
            torch.tensor([0]), pose, reach=reach
        )


def test_the_live_border_distance_skips_ended_rows() -> None:
    """A row whose episode ended, with more segments within reach than are kept, does not stop the tick: only active rows are queried, and the ended row's distance is infinite."""
    sparse = torch.tensor([[[-10.0, 3.0], [10.0, 3.0]]], dtype=torch.float64)
    tick = ObservedTick(
        scene={
            "ego_shape": torch.tensor([[3.8, 4.8, 1.9]] * 2),
            "neighbor_agents_past": torch.zeros(2, 1, 31, 4),
            "agent_shape": torch.zeros(2, 1, 2),
            "lanes": torch.zeros(2, 1, 20, 6),
            "road_borders": torch.zeros(2, 1, 2, 2),
        },
        pose=_origin_poses(2),
        previous_pose=_origin_poses(2),
        speed=torch.zeros(2),
        frame=torch.zeros(2, dtype=torch.long),
        active=torch.tensor([True, False]),
    )
    dense = _short_segments(NEAREST_SEGMENTS + 1, 1.0) * torch.tensor([0.05, 1.0]).double()
    clearances = Clearances(borders=_borders(sparse, dense), border_margin_m=NEAR_MISS_M)
    clearances.observe(tick)
    border = clearances.results()["border_m"][:, 0]
    assert border[0].item() == pytest.approx(3.0 - 1.9 / 2)
    assert math.isinf(border[1].item())


def test_a_border_on_another_road_level_is_not_one_of_the_route() -> None:
    """A route along +x at 10 m climbs to 14 m: the border beside it at its own height and one of unknown height are kept, the border of a road 8 m above it right over it is not, and one 8 m above it 100 m to its side (too far to tell its level) is."""
    route = torch.stack(
        (torch.arange(0.0, 81.0, dtype=torch.float64), torch.zeros(81).double()), -1
    )
    route_heights = torch.linspace(10.0, 14.0, 81, dtype=torch.float64)

    def segment(y: float) -> torch.Tensor:
        return torch.tensor([[[30.0, y], [50.0, y]]], dtype=torch.float64)

    own, unknown, above, aside = segment(2.0), segment(-2.0), segment(1.0), segment(100.0)
    heights = torch.tensor([12.0, math.nan, 20.0, 20.0], dtype=torch.float64)
    borders = BatchBorders(
        [torch.cat((own, unknown, above, aside))], [route], [(heights, route_heights)], (4.0, 0.05)
    )
    assert borders.kept[0].tolist() == torch.cat((own, unknown)).tolist()


def _unfiltered(segments, route, heights, route_heights, thresholds):
    """The kept segments by projecting every segment onto the route, level test first."""
    gap, nearest = route_gap(segments, route)
    level = same_level(heights, route_heights[nearest], gap, *thresholds)
    return segments[level][gap[level] < ROUTE_MARGIN_M]


def test_the_bounding_box_prefilter_keeps_exactly_the_segments_of_the_full_projection() -> None:
    """Against projecting every segment: border segments just inside, exactly at and just outside the margin of a route (kept only when strictly inside), a far one on another level, and random ones; the same after `cover` grows the route toward a far segment on another level (which stays out) and one on its level (which comes in)."""
    route = torch.stack((torch.linspace(0.0, 50.0, 26), torch.zeros(26)), -1).double()
    route_heights = torch.zeros(26, dtype=torch.float64)

    def at(y: float, x: float = 25.0) -> torch.Tensor:
        return torch.tensor([[[x, y], [x + 1.0, y]]], dtype=torch.float64)

    edge = [at(ROUTE_MARGIN_M - 1e-6), at(ROUTE_MARGIN_M), at(ROUTE_MARGIN_M + 1e-6)]
    generator = torch.Generator().manual_seed(0)
    random = (torch.rand(300, 2, 2, generator=generator, dtype=torch.float64) - 0.5) * 600.0
    far_same, far_other = at(160.0, 300.0), at(160.0, 310.0)
    segments = torch.cat((*edge, random, far_same, far_other))
    heights = torch.zeros(len(segments), dtype=torch.float64)
    heights[-1] = 30.0
    heights[::7] = 3.0
    thresholds = (4.0, 0.05)
    borders = BatchBorders([segments], [route], [(heights, route_heights)], thresholds)
    expected = _unfiltered(segments, route, heights, route_heights, thresholds)
    assert torch.equal(borders.kept[0], expected)
    assert [bool((expected == piece).all(-1).all(-1).any()) for piece in edge] == [
        True,
        False,
        False,
    ]

    reach = torch.tensor([0.0], dtype=torch.float64)
    borders.cover(torch.tensor([0]), torch.tensor([[[300.0, 100.0]]], dtype=torch.float64), reach)
    grown = torch.cat((route, torch.tensor([[300.0, 100.0]], dtype=torch.float64)))
    gap, nearest = route_gap(segments, grown)
    first_gap, first_nearest = route_gap(segments, route)
    level = same_level(heights, route_heights[first_nearest], first_gap, *thresholds)
    assert torch.equal(borders.kept[0], segments[level & (gap < ROUTE_MARGIN_M)])
    assert any(torch.equal(row, far_same[0]) for row in borders.kept[0])
    assert not any(torch.equal(row, far_other[0]) for row in borders.kept[0])


def test_a_float32_route_selects_float64_borders_as_its_projection_measures_them() -> None:
    """The box test and the exact projection see the route in the map's dtype: a border 99.999999 m
    from a float32 route point, which float32 rounding would put past the margin, is kept."""
    route = torch.tensor([[0.1, 0.0]], dtype=torch.float32)
    border = torch.tensor([[[100.099999, -1.0], [100.099999, 1.0]]], dtype=torch.float64)
    assert route_gap(border, route)[0].item() < ROUTE_MARGIN_M
    assert torch.equal(BatchBorders([border], [route]).kept[0], border)


@pytest.mark.parametrize("maps, routes, levels", [(2, 1, None), (1, 2, None), (1, 1, 2)])
def test_rows_that_do_not_pair_up_are_refused(maps, routes, levels) -> None:
    """A surplus map, route or level pair is refused, not ignored."""
    segment = torch.tensor([[[0.0, 1.0], [10.0, 1.0]]], dtype=torch.float64)
    route = torch.tensor([[0.0, 0.0], [5.0, 0.0]], dtype=torch.float64)
    heights = (torch.zeros(1, dtype=torch.float64), torch.zeros(2, dtype=torch.float64))
    with pytest.raises(ValueError, match="one map, one route"):
        BatchBorders(
            [segment] * maps,
            [route] * routes,
            None if levels is None else [heights] * levels,
            None if levels is None else (1.0, 0.1),
        )
