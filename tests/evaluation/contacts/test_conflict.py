"""Crossing order, PET and entry gap on synthetic straight-line tracks (0.1 s ticks), batched."""

import math
from dataclasses import fields

import numpy as np
import pytest
import torch
from shapely.geometry import Polygon, box

from e2e_devkit.evaluation.contacts.conflict import (
    CrossingGrid,
    CrossingOrder,
    Crossings,
    measure_crossings,
)
from e2e_devkit.geometry.boxes import box_corners

TICKS = 91
ORIGIN = torch.zeros(1, 2, dtype=torch.float64)


def boxes(x, y, yaw, length, width):
    """Corners `(N, 4, 2)` of boxes centred on x/y with one heading and size."""
    x, y = torch.broadcast_tensors(
        torch.as_tensor(x, dtype=torch.float64), torch.as_tensor(y, dtype=torch.float64)
    )
    yaw = torch.full_like(x, yaw)
    pose = torch.stack([x, y, torch.cos(yaw), torch.sin(yaw)], -1)
    ones = torch.ones_like(x)
    return box_corners(pose, 0 * ones, length * ones, width * ones)


def ego(front0, speed):
    """A 4 m x 1.95 m ego driving +x along y = 0; its front starts at front0."""
    t = torch.arange(TICKS, dtype=torch.float64) * 0.1
    return boxes(front0 + speed * t - 2.0, 0.0, 0.0, 4.0, 1.95), torch.zeros(
        TICKS, dtype=torch.float64
    )


def crossing_road_user(y0, speed, length, width):
    """A road user crossing the ego's path along +y at x = 10 m."""
    t = torch.arange(TICKS, dtype=torch.float64) * 0.1
    return boxes(10.0, y0 + speed * t, math.pi / 2, length, width), torch.full(
        (TICKS,), math.pi / 2, dtype=torch.float64
    )


def measure(ego_track, *road_users, valid=None, grid=None):
    """One episode: the ego and road users `(corners (T, 4, 2), yaws (T,))`."""
    corners = torch.stack([r[0] for r in road_users], 1)[None]
    yaws = torch.stack([r[1] for r in road_users], 1)[None]
    valid = torch.ones(corners.shape[:3], dtype=torch.bool) if valid is None else valid
    return measure_crossings(
        ego_track[0][None], ego_track[1][None], corners, valid, yaws, origin=ORIGIN, grid=grid
    )


def pedestrian_first() -> Crossings:
    return measure(ego(-21.05, 5.0), crossing_road_user(-4.05, 1.0, 0.45, 0.45))


def bicycle_after_ego() -> Crossings:
    return measure(ego(0.45, 5.0), crossing_road_user(-20.0, 4.0, 1.8, 0.5))


def test_pedestrian_clears_the_spot_one_second_before_the_ego_arrives():
    # The pedestrian's box last touches the ego's lane at tick 52; the ego's front
    # reaches its cells at tick 62 (front at 9.95 m, after 9.45 m at tick 61).
    crossing = pedestrian_first()
    assert crossing.order.tolist() == [[CrossingOrder.ROAD_USER_FIRST]]
    assert crossing.pet_ticks.tolist() == [[10]]
    assert (crossing.exit_tick.item(), crossing.entry_tick.item()) == (52, 62)
    assert crossing.ego_zone_ticks[0, 0, 0].item() == 62
    assert crossing.entry_gap_ticks.tolist() == [[-1]]
    assert crossing.zone_cells.item() >= CrossingGrid().min_cells
    x, y = crossing.pet_cell_xy[0, 0].tolist()
    assert 9.7 < x < 10.3 and 0.9 < y < 1.0


def test_ego_goes_first_and_the_bicycle_arrives_two_point_seven_seconds_later():
    # The ego's front enters the bicycle's cells at tick 19; the bicycle first
    # reaches the ego's lane at tick 46, after the ego has left (tick 27).
    crossing = bicycle_after_ego()
    assert crossing.order.tolist() == [[CrossingOrder.EGO_FIRST]]
    assert crossing.ego_zone_ticks[0, 0].tolist() == [19, 27]
    assert crossing.road_user_zone_ticks[0, 0, 0].item() == 46
    assert crossing.entry_gap_ticks.tolist() == [[27]]
    assert (crossing.exit_tick.item(), crossing.entry_tick.item()) == (27, 46)
    assert crossing.pet_ticks.tolist() == [[19]]


def test_a_car_ahead_in_the_same_lane_is_not_a_crossing():
    t = torch.arange(TICKS, dtype=torch.float64) * 0.1
    lead = boxes(10.0 + 5.0 * t, 0.0, 0.0, 4.5, 1.8), torch.zeros(TICKS, dtype=torch.float64)
    crossing = measure(ego(0.0, 5.0), lead)
    assert crossing.order.tolist() == [[CrossingOrder.NO_CROSSING]]
    assert crossing.shared_cells.item() > 0
    assert crossing.zone_cells.item() == 0 and crossing.pet_ticks.item() == -1
    assert crossing.pet_cell_xy.isnan().all()


def test_too_few_crossing_cells_make_no_zone():
    crossing = measure(
        ego(-21.05, 5.0),
        crossing_road_user(-4.05, 1.0, 0.45, 0.45),
        grid=CrossingGrid(min_cells=10**6),
    )
    assert crossing.order.tolist() == [[CrossingOrder.NO_CROSSING]]


def test_boxes_that_never_share_ground_give_none():
    far = (
        boxes(10.0, torch.full((TICKS,), 30.0), 0.0, 4.5, 1.8),
        torch.zeros(TICKS, dtype=torch.float64),
    )
    crossing = measure(ego(0.0, 5.0), far)
    assert crossing.order.tolist() == [[CrossingOrder.NONE]] and crossing.shared_cells.item() == 0
    empty = measure_crossings(
        *(x[None] for x in ego(0.0, 5.0)),
        torch.zeros(1, TICKS, 0, 4, 2, dtype=torch.float64),
        torch.zeros(1, TICKS, 0, dtype=torch.bool),
        torch.zeros(1, TICKS, 0, dtype=torch.float64),
    )
    assert empty.order.shape == (1, 0)


def test_partial_observation_keeps_tick_alignment():
    # Without the pedestrian's even ticks, every remaining box stays on its tick.
    valid = torch.zeros(1, TICKS, 1, dtype=torch.bool)
    valid[0, 1::2] = True
    crossing = measure(ego(-21.05, 5.0), crossing_road_user(-4.05, 1.0, 0.45, 0.45), valid=valid)
    assert crossing.order.tolist() == [[CrossingOrder.ROAD_USER_FIRST]]
    assert crossing.exit_tick.item() % 2 == 1 and crossing.entry_tick.item() == 62


def test_padded_road_users_change_nothing():
    # The invariant pad_and_stack_tracks documents: a never-valid column is inert.
    pedestrian = crossing_road_user(-4.05, 1.0, 0.45, 0.45)
    pad = boxes(10.0, torch.zeros(TICKS), 0.0, 4.5, 1.8), torch.zeros(TICKS, dtype=torch.float64)
    valid = torch.ones(1, TICKS, 3, dtype=torch.bool)
    valid[..., 0] = False
    valid[..., 2] = False
    padded = measure(ego(-21.05, 5.0), pad, pedestrian, pad, valid=valid)
    alone = pedestrian_first()
    assert padded.order[0].tolist() == [
        CrossingOrder.NONE,
        CrossingOrder.ROAD_USER_FIRST,
        CrossingOrder.NONE,
    ]
    for field in fields(Crossings):
        got, want = getattr(padded, field.name)[:, 1], getattr(alone, field.name)[:, 0]
        assert torch.equal(got.nan_to_num(-9.0), want.nan_to_num(-9.0)), field.name


def test_episodes_in_one_batch_match_their_own_calls():
    first, second = pedestrian_first(), bicycle_after_ego()
    egos = [ego(-21.05, 5.0), ego(0.45, 5.0)]
    users = [crossing_road_user(-4.05, 1.0, 0.45, 0.45), crossing_road_user(-20.0, 4.0, 1.8, 0.5)]
    batch = measure_crossings(
        torch.stack([e[0] for e in egos]),
        torch.stack([e[1] for e in egos]),
        torch.stack([u[0] for u in users])[:, :, None],
        torch.ones(2, TICKS, 1, dtype=torch.bool),
        torch.stack([u[1] for u in users])[:, :, None],
        origin=ORIGIN.expand(2, 2),
    )
    for field in fields(Crossings):
        got = getattr(batch, field.name).nan_to_num(-9.0)
        want = torch.cat([getattr(first, field.name), getattr(second, field.name)]).nan_to_num(-9.0)
        assert torch.equal(got, want), field.name


def test_the_raster_marks_the_cells_under_the_box_samples():
    # The documented sampling (the reviewed prototype's): points at most sample_m
    # apart along and across the box from its rear-right corner, each marking its
    # cell. A static ego much larger than the road user shares every cell the road
    # user marks, so shared_cells counts them.
    # Sides off the sample spacing (4.63 m and 1.87 m are not whole multiples of
    # 0.05 m), so the number of samples does not hinge on a side length's last bit.
    corners = boxes(torch.tensor([3.0123]), torch.tensor([2.0071]), 0.37, 4.63, 1.87)[0]
    rear_right, along, across = (
        c.numpy() for c in (corners[2], corners[3] - corners[2], corners[1] - corners[2])
    )

    def samples(side):  # as the prototype: ceil(sqrt(x * x + y * y) / sample_m) + 1
        return math.ceil(math.sqrt(side[0] * side[0] + side[1] * side[1]) / 0.05) + 1

    u = np.linspace(0.0, 1.0, samples(along))
    w = np.linspace(0.0, 1.0, samples(across))
    points = rear_right + u[:, None, None] * along + w[None, :, None] * across
    marked = {tuple(cell) for cell in np.floor(points.reshape(-1, 2) / 0.1).astype(int).tolist()}
    big = boxes(torch.full((3,), 3.0), torch.full((3,), 2.0), 0.0, 30.0, 30.0)
    crossing = measure_crossings(
        big[None],
        torch.zeros(1, 3, dtype=torch.float64),
        corners.expand(1, 3, 1, 4, 2),
        torch.ones(1, 3, 1, dtype=torch.bool),
        torch.full((1, 3, 1), 0.37, dtype=torch.float64),
        origin=ORIGIN,
    )
    assert crossing.shared_cells.item() == len(marked)
    # Approximate: a corner sliver narrower than a sample step can be missed.
    footprint = Polygon(corners.tolist())
    overlapped = {
        (i, j)
        for i in range(
            math.floor(footprint.bounds[0] / 0.1) - 1, math.floor(footprint.bounds[2] / 0.1) + 2
        )
        for j in range(
            math.floor(footprint.bounds[1] / 0.1) - 1, math.floor(footprint.bounds[3] / 0.1) + 2
        )
        if footprint.intersects(box(i * 0.1, j * 0.1, (i + 1) * 0.1, (j + 1) * 0.1))
    }
    assert marked < overlapped


def test_non_finite_valid_boxes_are_rejected_and_padding_may_hold_anything():
    pedestrian = crossing_road_user(-4.05, 1.0, 0.45, 0.45)
    broken = (
        torch.full((TICKS, 4, 2), float("nan"), dtype=torch.float64),
        torch.full((TICKS,), float("inf"), dtype=torch.float64),
    )
    valid = torch.ones(1, TICKS, 2, dtype=torch.bool)
    valid[..., 1] = False
    crossing = measure(ego(-21.05, 5.0), pedestrian, broken, valid=valid)
    assert crossing.order[0].tolist() == [CrossingOrder.ROAD_USER_FIRST, CrossingOrder.NONE]
    valid[0, 7, 1] = True
    with pytest.raises(ValueError, match="finite"):
        measure(ego(-21.05, 5.0), pedestrian, broken, valid=valid)


def test_invalid_ego_ticks_and_per_episode_default_origins_match_single_calls():
    # Episode 0 has two padded ego ticks first; episode 1 lies 1 km away. Each
    # episode's default origin is its own first valid ego box, as in a single call.
    shift = torch.tensor([1000.0, -500.0], dtype=torch.float64)
    first_corners, first_yaw = ego(-21.05, 5.0)
    first_corners = first_corners.clone()
    first_corners[:2] = float("nan")
    second_corners, second_yaw = ego(0.45, 5.0)
    egos = [(first_corners, first_yaw), (second_corners + shift, second_yaw)]
    pedestrian, bicycle = (
        crossing_road_user(-4.05, 1.0, 0.45, 0.45),
        crossing_road_user(-20.0, 4.0, 1.8, 0.5),
    )
    users = [pedestrian, (bicycle[0] + shift, bicycle[1])]
    ego_valid = torch.ones(2, TICKS, dtype=torch.bool)
    ego_valid[0, :2] = False

    def call(index):
        return measure_crossings(
            torch.stack([egos[i][0] for i in index]),
            torch.stack([egos[i][1] for i in index]),
            torch.stack([users[i][0] for i in index])[:, :, None],
            torch.ones(len(index), TICKS, 1, dtype=torch.bool),
            torch.stack([users[i][1] for i in index])[:, :, None],
            ego_valid=ego_valid[index],
        )

    batch, singles = call([0, 1]), [call([0]), call([1])]
    assert batch.order[:, 0].tolist() == [CrossingOrder.ROAD_USER_FIRST, CrossingOrder.EGO_FIRST]
    for field in fields(Crossings):
        got = getattr(batch, field.name).nan_to_num(-9.0)
        want = torch.cat([getattr(single, field.name) for single in singles]).nan_to_num(-9.0)
        assert torch.equal(got, want), field.name


def test_float32_inputs_are_measured_in_float64():
    ego_corners, ego_yaw = ego(-21.05, 5.0)
    corners, yaws = crossing_road_user(-4.05, 1.0, 0.45, 0.45)
    crossing = measure_crossings(
        ego_corners[None].float(),
        ego_yaw[None].float(),
        corners[None, :, None].float(),
        torch.ones(1, TICKS, 1, dtype=torch.bool),
        yaws[None, :, None].double(),
        origin=ORIGIN.float(),
    )
    assert crossing.pet_cell_xy.dtype == torch.float64
    assert crossing.order.tolist() == [[CrossingOrder.ROAD_USER_FIRST]]


def test_rejects_inputs_off_the_shared_axes():
    track, yaws = crossing_road_user(-4.05, 1.0, 0.45, 0.45)
    with pytest.raises(ValueError, match="share"):
        measure_crossings(
            *(x[None] for x in ego(0.0, 5.0)),
            track[None, :-1, None],
            torch.ones(1, TICKS - 1, 1, dtype=torch.bool),
            yaws[None, :-1, None],
        )


@pytest.mark.parametrize(
    "grid",
    [
        {"cell_m": 0.0},
        {"sample_m": 0.0},
        {"sample_m": 0.2},
        {"crossing_angle_deg": 180.0},
        {"min_cells": 0},
        {"min_cells": 1.5},
    ],
)
def test_rejects_invalid_grids(grid):
    with pytest.raises(ValueError):
        CrossingGrid(**grid)


@pytest.mark.gpu
def test_cuda_matches_cpu():
    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    egos = [ego(-21.05, 5.0), ego(0.45, 5.0)]
    users = [crossing_road_user(-4.05, 1.0, 0.45, 0.45), crossing_road_user(-20.0, 4.0, 1.8, 0.5)]
    args = (
        torch.stack([e[0] for e in egos]),
        torch.stack([e[1] for e in egos]),
        torch.stack([u[0] for u in users], 1)[None].expand(2, -1, -1, -1, -1),
        torch.ones(2, TICKS, 2, dtype=torch.bool),
        torch.stack([u[1] for u in users], 1)[None].expand(2, -1, -1),
    )
    cpu = measure_crossings(*args)
    gpu = measure_crossings(*(x.cuda() for x in args))
    for field in fields(Crossings):
        got, want = getattr(gpu, field.name).cpu(), getattr(cpu, field.name)
        assert torch.equal(got.nan_to_num(-9.0), want.nan_to_num(-9.0)), field.name


# ---- the order rules at their boundaries
SPOT_TICKS = 30


def spot(ego_on, road_on, ego_yaw=None, road_yaw=None, grid=None):
    """A standing ego and a 1 m x 1 m road user on one spot, each valid only on its ticks.

    Headings default to 0 (ego) and pi / 2 (road user), a crossing; each cell's
    order then depends only on the ticks the two are valid on.
    """
    still = torch.zeros(SPOT_TICKS, dtype=torch.float64)
    ego_valid = torch.zeros(1, SPOT_TICKS, dtype=torch.bool)
    ego_valid[0, list(ego_on)] = True
    road_valid = torch.zeros(1, SPOT_TICKS, 1, dtype=torch.bool)
    road_valid[0, list(road_on), 0] = True
    ego_yaw = still.clone() if ego_yaw is None else ego_yaw
    road_yaw = torch.full_like(still, math.pi / 2) if road_yaw is None else road_yaw
    return measure_crossings(
        boxes(still, 0.0, 0.0, 4.0, 1.95)[None],
        ego_yaw[None],
        boxes(still, 0.0, math.pi / 2, 1.0, 1.0)[None, :, None],
        road_valid,
        road_yaw[None, :, None],
        ego_valid=ego_valid,
        origin=ORIGIN,
        grid=grid,
    )


def test_one_tick_apart_is_ordered_with_a_one_tick_pet():
    ego_first = spot(range(11), range(11, 21))
    assert ego_first.order.tolist() == [[CrossingOrder.EGO_FIRST]]
    assert ego_first.pet_ticks.tolist() == [[1]] and ego_first.entry_gap_ticks.tolist() == [[11]]
    road_first = spot(range(10, 21), range(10))
    assert road_first.order.tolist() == [[CrossingOrder.ROAD_USER_FIRST]]
    assert road_first.pet_ticks.tolist() == [[1]]


def test_cells_shared_on_a_common_tick_count_for_neither_order():
    for ego_on, road_on in ((range(11), range(10, 21)), (range(10, 21), range(11))):
        crossing = spot(ego_on, road_on)
        assert crossing.order.tolist() == [[CrossingOrder.NO_CROSSING]]
        assert crossing.shared_cells.item() > 0 and crossing.zone_cells.item() == 0


def test_headings_are_the_road_users_on_leaving_and_the_egos_on_entering():
    # Only the road user's last tick (20) and the ego's first tick (0) are 90 degrees apart.
    ego_yaw = torch.full((SPOT_TICKS,), math.pi / 2, dtype=torch.float64)
    ego_yaw[0] = 0.0
    road_yaw = torch.zeros(SPOT_TICKS, dtype=torch.float64)
    road_yaw[20] = math.pi / 2
    crossing = spot(range(11), range(11, 21), ego_yaw=ego_yaw, road_yaw=road_yaw)
    assert crossing.order.tolist() == [[CrossingOrder.EGO_FIRST]]


@pytest.mark.parametrize(
    ("degrees", "order"), [(29.0, CrossingOrder.NO_CROSSING), (31.0, CrossingOrder.EGO_FIRST)]
)
def test_a_crossing_needs_more_than_the_crossing_angle(degrees, order):
    road_yaw = torch.full((SPOT_TICKS,), math.radians(degrees), dtype=torch.float64)
    assert spot(range(11), range(11, 21), road_yaw=road_yaw).order.tolist() == [[order]]


def test_a_lead_car_across_the_heading_wrap_is_not_a_crossing():
    t = torch.arange(TICKS, dtype=torch.float64) * 0.1
    ego_track = (
        boxes(-5.0 * t, 0.0, math.pi - 0.01, 4.0, 1.95),
        torch.full((TICKS,), math.pi - 0.01, dtype=torch.float64),
    )
    lead = (
        boxes(-10.0 - 5.0 * t, 0.0, -math.pi + 0.01, 4.5, 1.8),
        torch.full((TICKS,), -math.pi + 0.01, dtype=torch.float64),
    )
    crossing = measure(ego_track, lead)
    assert (
        crossing.order.tolist() == [[CrossingOrder.NO_CROSSING]]
        and crossing.shared_cells.item() > 0
    )


def test_exactly_min_cells_make_a_zone():
    zone = pedestrian_first().zone_cells.item()
    args = ego(-21.05, 5.0), crossing_road_user(-4.05, 1.0, 0.45, 0.45)
    assert measure(*args, grid=CrossingGrid(min_cells=zone)).order.tolist() == [
        [CrossingOrder.ROAD_USER_FIRST]
    ]
    assert measure(*args, grid=CrossingGrid(min_cells=zone + 1)).order.tolist() == [
        [CrossingOrder.NO_CROSSING]
    ]
    zone = bicycle_after_ego().zone_cells.item()
    args = ego(0.45, 5.0), crossing_road_user(-20.0, 4.0, 1.8, 0.5)
    assert measure(*args, grid=CrossingGrid(min_cells=zone)).order.tolist() == [
        [CrossingOrder.EGO_FIRST]
    ]
    assert measure(*args, grid=CrossingGrid(min_cells=zone + 1)).order.tolist() == [
        [CrossingOrder.NO_CROSSING]
    ]


def test_road_user_first_wins_when_both_orders_qualify():
    # It crosses at x = 10 m before the ego (ticks 0-10), waits off the road, and
    # crosses back at x = 30 m after the ego has gone (from tick 75).
    t = torch.arange(TICKS, dtype=torch.float64) * 0.1
    x = torch.where(t < 1.0, 10.0, 30.0)
    y = torch.where(t < 1.0, -4.0 + 8.0 * t, torch.where(t < 7.5, 4.0, 4.0 - 8.0 * (t - 7.5)))
    yaw = torch.where(t < 1.0, math.pi / 2, -math.pi / 2)
    twice = boxes(x, y, math.pi / 2, 0.45, 0.45), yaw
    crossing = measure(ego(0.0, 5.0), twice)
    assert crossing.order.tolist() == [[CrossingOrder.ROAD_USER_FIRST]]
    assert 9.7 < crossing.pet_cell_xy[0, 0, 0].item() < 10.3
    assert crossing.ego_zone_ticks[0, 0, 1].item() < 40  # the zone is the first crossing only


def test_rejects_non_bool_masks_and_empty_time():
    ego_track = ego(0.0, 5.0)
    road = crossing_road_user(-4.0, 1.0, 0.45, 0.45)
    corners, yaws = road[0][None, :, None], road[1][None, :, None]
    with pytest.raises(ValueError, match="bool masks"):
        measure_crossings(
            ego_track[0][None],
            ego_track[1][None],
            corners,
            torch.ones(1, TICKS, 1, dtype=torch.long),
            yaws,
        )
    with pytest.raises(ValueError, match="at least one tick"):
        measure_crossings(
            torch.zeros(1, 0, 4, 2),
            torch.zeros(1, 0),
            torch.zeros(1, 0, 1, 4, 2),
            torch.zeros(1, 0, 1, dtype=torch.bool),
            torch.zeros(1, 0, 1),
        )
