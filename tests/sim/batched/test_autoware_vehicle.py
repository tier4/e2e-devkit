"""Test the replay adapter against the documented native Fleet contract."""

from __future__ import annotations

import sys
import types

import numpy as np
import pytest
import torch
import yaml

from e2e_devkit.common.parallel import usable_cpus
from e2e_devkit.common.timestamps import NS_PER_S
from e2e_devkit.drivers.controllers.fleet_controller import FleetController
from e2e_devkit.drivers.controllers.native_fleet import (
    AUTOWARE_CONTROL_INTERFACE_VERSION,
    control_trajectory,
)
from e2e_devkit.sim.batched.autoware_vehicle import AutowareVehicleModel
from e2e_devkit.sim.batched.control import BatchedControl

DT = 0.1
WHEEL_BASE = 2.8
LATENCY_S = 0.05
STEERING, YAW_RATE = 0.03, 0.07
CONTROLLERS, PLANTS = ["a.param.yaml", "geometry.yaml"], ["b.param.yaml", "geometry.yaml"]


class FakeFleet:
    """A binding that moves every row 1 m along +x per `advance` and reports a fixed steering angle and yaw rate, recording its calls."""

    instances: list[FakeFleet] = []

    def __init__(self, controller_files, plant_files, n, workers):
        self.args = (controller_files, plant_files, n, workers)
        self.calls: list[tuple] = []
        self.state = np.zeros((n, 7))
        FakeFleet.instances.append(self)

    def reset(self, rows, state, time_ns):
        self.calls.append(("reset", rows.copy(), state.copy(), time_ns))
        self.state[rows, :6] = state

    def receive(self, rows, trajectories, stamps, arrival):
        self.calls.append(
            ("receive", rows.copy(), trajectories.copy(), stamps.copy(), arrival.copy())
        )

    def advance(self, rows, time_ns):
        self.calls.append(("advance", rows.copy(), time_ns))
        self.state[rows, 0] += 1.0
        self.state[rows, 4], self.state[rows, 6] = STEERING, YAW_RATE
        return self.state[rows].copy(), None


@pytest.fixture
def binding(monkeypatch):
    """A fake `autoware_control` module in `sys.modules`."""
    FakeFleet.instances = []
    module = types.ModuleType("autoware_control")
    module.Fleet = FakeFleet
    module.vehicle_model_source = "example/vehicle-models"
    module.vehicle_model_commit = "abc123"
    module.controller_commit = "controller"
    module.interface_version = AUTOWARE_CONTROL_INTERFACE_VERSION
    monkeypatch.setitem(sys.modules, "autoware_control", module)
    return module


@pytest.fixture
def params_dir(tmp_path):
    return _vehicle_params(tmp_path, WHEEL_BASE)


def _vehicle_params(tmp_path, wheel_base):
    for name in ("a.param.yaml", "b.param.yaml"):
        (tmp_path / name).write_text(
            yaml.safe_dump({"/**": {"ros__parameters": {"ctrl_period": 0.03}}})
        )
    (tmp_path / "geometry.yaml").write_text(
        yaml.safe_dump({"/**": {"ros__parameters": {"wheel_base": wheel_base}}})
    )
    return str(tmp_path)


def _vehicle(*wheel_bases: float) -> torch.Tensor:
    return torch.tensor([[3.8, 4.8, 1.9, base, 0.0] for base in wheel_bases], dtype=torch.float64)


def _pair(params_dir, rows=2):
    """Bind a fleet to vehicles with a matching wheel base."""
    vehicle = _vehicle(*[WHEEL_BASE] * rows)
    return BatchedControl(
        AutowareVehicleModel(vehicle, params_dir, PLANTS),
        lambda: FleetController(params_dir, CONTROLLERS),
        rows,
        round(LATENCY_S * NS_PER_S),
    )


def _tick(tracking, plan_step, active, speed=(5.0, 4.0), steering=(0.01, 0.02), at=None):
    """Execute one tick of two egos at the origin with 3-step plans, histories of `speed` and `steering`."""
    rows = len(plan_step)
    pose = torch.tensor([[0.0, 0.0, 1.0, 0.0]] * rows, dtype=torch.float64) if at is None else at
    plan = pose[:, None].repeat(1, 3, 1)
    motion = torch.arange(rows * 3 * 3, dtype=torch.float64).reshape(rows, 3, 3)
    history_speed = torch.tensor([[s - 0.5, s] for s in speed], dtype=torch.float64)
    history_steering = torch.tensor([[0.0, s] for s in steering], dtype=torch.float64)
    return tracking.advance(
        pose,
        torch.tensor(speed, dtype=torch.float64),
        plan,
        motion,
        torch.tensor(plan_step),
        pose[:, None].repeat(1, 2, 1),
        history_speed,
        history_steering,
        torch.tensor(active),
        DT,
    )


def test_control_trajectory_orders_the_columns_and_times_the_points_from_dt():
    plan = torch.tensor([[[1.0, 2.0, 0.0, 1.0], [3.0, 4.0, 0.0, 1.0]]], dtype=torch.float64)
    motion = torch.tensor([[[5.0, 6.0, 7.0], [8.0, 9.0, 10.0]]], dtype=torch.float64)
    trajectory = control_trajectory(plan, motion, DT)
    assert trajectory.shape == (1, 2, 7)
    expected = [
        [1.0, 2.0, np.pi / 2, 5.0, 6.0, 7.0, DT],
        [3.0, 4.0, np.pi / 2, 8.0, 9.0, 10.0, 2 * DT],
    ]
    np.testing.assert_allclose(trajectory[0].numpy(), expected)


def test_the_tracking_builds_the_fleet_from_its_params_and_the_usable_cpus(binding, params_dir):
    _pair(params_dir, rows=3)
    (fleet,) = FakeFleet.instances
    controllers, plants, rows, workers = fleet.args
    assert [name.rsplit("/", 1)[1] for name in controllers] == CONTROLLERS
    assert [name.rsplit("/", 1)[1] for name in plants] == PLANTS
    assert (rows, workers) == (3, usable_cpus())


def test_the_tracking_refuses_wheel_bases_off_the_vehicle_models(binding, params_dir):
    with pytest.raises(ValueError, match="wheel base of 2.8"):
        AutowareVehicleModel(_vehicle(WHEEL_BASE, WHEEL_BASE + 0.06), params_dir, PLANTS)
    AutowareVehicleModel(_vehicle(WHEEL_BASE, WHEEL_BASE + 0.04), params_dir, PLANTS)


@pytest.mark.parametrize("other_base", [WHEEL_BASE, WHEEL_BASE + 0.1])
def test_nan_wheel_base_is_refused_regardless_of_other_routes(binding, params_dir, other_base):
    vehicle = _vehicle(float("nan"), other_base)
    with pytest.raises(ValueError, match="wheel base"):
        AutowareVehicleModel(vehicle, params_dir, PLANTS)


@pytest.mark.parametrize("wheel_base", [float("nan"), float("inf"), 0.0, -1.0])
def test_vehicle_parameters_require_a_finite_positive_wheel_base(binding, tmp_path, wheel_base):
    with pytest.raises(ValueError, match="wheel_base"):
        _pair(_vehicle_params(tmp_path, wheel_base))


@pytest.mark.parametrize("tolerance", [float("nan"), float("inf"), -0.01])
def test_wheel_base_tolerance_must_be_finite_and_nonnegative(binding, params_dir, tolerance):
    with pytest.raises(ValueError, match="wheel_base_atol_m"):
        AutowareVehicleModel(_vehicle(WHEEL_BASE), params_dir, PLANTS, wheel_base_atol_m=tolerance)


def test_a_new_plan_is_stamped_now_and_arrives_after_the_latency(binding, params_dir):
    tracking = _pair(params_dir)
    moved = _tick(tracking, [0, 0], [True, True]).pose
    (fleet,) = FakeFleet.instances
    reset, receive, advance = fleet.calls
    assert reset[0] == "reset" and reset[1].tolist() == [0, 1] and reset[3] == 0
    # [x, y, yaw, speed, steering, acceleration] from the last pose and the histories
    np.testing.assert_allclose(reset[2][0], [0.0, 0.0, 0.0, 5.0, 0.01, 0.5 / DT])
    assert receive[0] == "receive" and receive[1].tolist() == [0, 1]
    assert receive[2].shape == (2, 3, 7)
    assert receive[3].tolist() == [0, 0]
    assert receive[4].tolist() == [round(LATENCY_S * NS_PER_S)] * 2
    assert advance == ("advance", advance[1], round(DT * NS_PER_S))
    # a later tick on the same plan sends nothing and restarts nothing, and the clock moves on
    moved = _tick(tracking, [1, 1], [True, True], at=moved).pose
    assert [call[0] for call in fleet.calls[3:]] == ["advance"]
    assert fleet.calls[3][2] == 2 * round(DT * NS_PER_S)
    # a replan of one row is stamped at the new time
    _tick(tracking, [0, 2], [True, True], at=moved)
    receive = fleet.calls[-2]
    assert receive[1].tolist() == [0] and receive[3].tolist() == [2 * round(DT * NS_PER_S)]


def test_the_tracking_reports_the_binding_steering_and_yaw_rate_and_holds_inactive_rows(
    binding, params_dir
):
    tracking = _pair(params_dir)
    executed = _tick(tracking, [0, 0], [True, False])
    (fleet,) = FakeFleet.instances
    assert fleet.calls[0][1].tolist() == [0]  # only the active row restarts
    assert fleet.calls[-1][1].tolist() == [0]  # and advances
    assert executed.pose[0, 0].item() == 1.0 and executed.pose[1, 0].item() == 0.0
    assert executed.steering.tolist() == [STEERING, 0.0]
    assert executed.yaw_rate.tolist() == [YAW_RATE, 0.0]
    assert executed.speed[1].item() == 4.0


def test_a_tick_with_no_active_rows_holds_every_vehicle(binding, params_dir):
    tracking = _pair(params_dir)
    pose = torch.tensor([[3.0, 1.0, 1.0, 0.0], [4.0, 2.0, 0.0, 1.0]], dtype=torch.float64)
    executed = _tick(tracking, [0, 0], [False, False], at=pose)
    assert torch.equal(executed.pose, pose)
    assert executed.speed.tolist() == [5.0, 4.0]
    assert executed.steering.tolist() == executed.yaw_rate.tolist() == [0.0, 0.0]


def test_a_binding_returning_another_shape_is_refused_with_its_interface(
    binding, params_dir, monkeypatch
):
    monkeypatch.setattr(
        FakeFleet, "advance", lambda self, rows, time_ns: (np.zeros((len(rows), 6)), None)
    )
    with pytest.raises(ValueError, match=r"shape \(2, 6\).*\(2, 7\)"):
        _tick(_pair(params_dir), [0, 0], [True, True])


def test_a_binding_with_another_or_no_interface_version_is_refused(binding, params_dir):
    _pair(params_dir)  # the fixture's binding reports the current version
    binding.interface_version = AUTOWARE_CONTROL_INTERFACE_VERSION + 1
    with pytest.raises(ValueError, match="interface version"):
        _pair(params_dir)
    del binding.interface_version
    with pytest.raises(ValueError, match="interface version None"):
        _pair(params_dir)


def test_build_records_the_vehicle_source_and_both_revisions(binding):
    assert AutowareVehicleModel.build() == {
        "vehicle_model_source": "example/vehicle-models",
        "vehicle_model": "abc123",
        "controller": "controller",
    }


@pytest.mark.parametrize(
    "field", ["vehicle_model_source", "vehicle_model_commit", "controller_commit"]
)
def test_build_rejects_an_unidentified_source(binding, field):
    setattr(binding, field, "")
    with pytest.raises(ValueError, match=field):
        AutowareVehicleModel.build()


def test_a_missing_binding_stops_before_anything_is_read(monkeypatch, params_dir):
    monkeypatch.setitem(sys.modules, "autoware_control", None)  # an import of it fails
    with pytest.raises(RuntimeError, match="external autoware_control binding"):
        AutowareVehicleModel.build()
    with pytest.raises(RuntimeError, match="external autoware_control binding"):
        _pair(params_dir)
