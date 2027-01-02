"""The time to contact when the ego keeps its speed along its own path."""

import math

import numpy as np
import pytest
import torch
from t4scene.taxonomy import PerceptionLabelV1

from e2e_devkit.data.standstill import STANDSTILL_MPS
from e2e_devkit.evaluation.contacts.road_users import scene_ego, scene_road_users
from e2e_devkit.evaluation.contacts.time_to_contact import path_contact_seconds
from e2e_devkit.geometry.boxes import MIN_BOX_SIDE_M
from tests.fixtures.margin import DT, RIGHT, road_user, scene

CPU = torch.device("cpu")


def seconds(executed, horizon_steps=40):
    """The kernel's `(T, A)` times on the Scene `executed`."""
    ego = scene_ego(executed, CPU)
    road = scene_road_users(executed, min_side_m=MIN_BOX_SIDE_M, device=CPU)
    return path_contact_seconds(
        ego, road, interval_s=DT, horizon_steps=horizon_steps, standstill_mps=STANDSTILL_MPS
    )


def straight(xs, y=RIGHT):
    """Rear-axle poses at the positions `xs` on a line of constant y facing +x."""
    xs = np.asarray(xs, float)
    return np.column_stack([xs, np.full_like(xs, y), np.zeros_like(xs)])


def test_a_stopped_car_ahead_is_reached_at_the_speed_of_each_tick():
    # 10 m/s; the front bumper is 3 m ahead of the pose and reaches the car's rear, at 23.05 m,
    # on row 21.
    poses = straight(np.arange(31) * 1.0)
    car = road_user("car", PerceptionLabelV1.CAR, 25.3, RIGHT, ticks=range(31))
    found = seconds(scene(poses, [car]))[:21, 0]
    assert found.numpy() == pytest.approx((21 - np.arange(21)) * DT)


def test_an_ego_braking_to_a_stop_behind_a_car_still_meets_it_at_its_earlier_speed():
    # From 10 m/s to a stop with the front bumper at 28 m, 2.05 m short of the car's rear: the
    # path ends there, its straight extension reaches the car.
    t = np.arange(41) * DT
    xs = np.where(t < 2.0, 10.0 * t, 20.0 + 10.0 * (t - 2.0) - 5.0 * (t - 2.0) ** 2)
    xs = np.where(t >= 3.0, 25.0, xs)
    car = road_user("car", PerceptionLabelV1.CAR, 32.3, RIGHT, ticks=range(41))
    found = seconds(scene(straight(xs), [car]))[:, 0]
    assert found[0] == pytest.approx(2.8)
    assert torch.isinf(found[-1])  # standing still, the ego drives into nobody


def test_on_a_curve_the_ego_follows_its_path_not_the_tangent():
    # A left turn of radius 20 m at 10 m/s; one car on the tangent, one parked on the arc ahead.
    angle = np.arange(21) * DT * 10.0 / 20.0
    poses = np.column_stack([20.0 * np.sin(angle), 20.0 - 20.0 * np.cos(angle), angle])
    tangent = road_user("tangent", PerceptionLabelV1.CAR, 16.0, 0.0)
    on_arc = road_user(
        "arc", PerceptionLabelV1.CAR, 20.0 * np.sin(0.8), 20.0 - 20.0 * np.cos(0.8), 0.8
    )
    found = seconds(scene(poses, [tangent, on_arc]))
    assert torch.isinf(found[0, 0])
    assert math.isfinite(found[0, 1])


def test_a_road_user_closing_in_from_behind_has_no_contact():
    # 5 m/s, followed by a car at 10 m/s whose centre stays behind the rear bumper for 14 ticks.
    poses = straight(np.arange(21) * 0.5)
    chaser = road_user(
        "chaser", PerceptionLabelV1.CAR, -8.0 + np.arange(21) * 1.0, RIGHT, ticks=range(21)
    )
    assert torch.isinf(seconds(scene(poses, [chaser]))[:14]).all()


def test_a_standing_ego_drives_into_nobody():
    # A car driving head-on into the standing ego reaches it on row 10.
    poses = straight(np.zeros(21))
    oncoming = road_user(
        "oncoming",
        PerceptionLabelV1.CAR,
        15.0 - np.arange(21) * 1.0,
        RIGHT,
        yaw=math.pi,
        ticks=range(21),
    )
    assert torch.isinf(seconds(scene(poses, [oncoming]))).all()


def test_a_road_user_already_touching_has_time_zero():
    poses = straight(np.arange(5) * 1.0)
    beside = road_user("beside", PerceptionLabelV1.CAR, 4.0, RIGHT + 1.5, ticks=range(5))
    assert seconds(scene(poses, [beside]))[0, 0] == 0.0
