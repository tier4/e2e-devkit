"""The optional Autoware vehicle model and native Fleet optimization."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
from t4scene import ControlOutput

from e2e_devkit.common.parallel import usable_cpus
from e2e_devkit.common.validation import require_float, require_text
from e2e_devkit.drivers.controllers.contract import Controller
from e2e_devkit.drivers.controllers.fleet_controller import FleetController
from e2e_devkit.drivers.controllers.native_fleet import (
    binding,
    control_trajectory,
    parameter_files,
)


class AutowareVehicleModel:
    """One plant per route. Only a matching native controller can skip the Python command boundary."""

    @staticmethod
    def build() -> dict[str, str]:
        """Return the vehicle model source and the two compiled revisions."""
        native = binding()
        return {
            "vehicle_model_source": require_text(
                native.vehicle_model_source, "vehicle_model_source"
            ),
            "vehicle_model": require_text(native.vehicle_model_commit, "vehicle_model_commit"),
            "controller": require_text(native.controller_commit, "controller_commit"),
        }

    def __init__(
        self,
        vehicle: torch.Tensor,
        params_dir: str,
        plant_files: Sequence[str],
        wheel_base_atol_m: float = 0.05,
    ):
        """Validate each route against the wheel base used by the configured model."""
        self.paths, params = parameter_files(params_dir, plant_files)
        self.wheel_base = require_float(
            params["wheel_base"], "wheel_base", minimum=0.0, inclusive=False
        )
        tolerance = require_float(wheel_base_atol_m, "wheel_base_atol_m", minimum=0.0)
        self.bases = vehicle[:, 3].detach().double().cpu()
        if not ((self.bases - self.wheel_base).abs() <= tolerance).all():
            raise ValueError(
                f"the vehicle model has a wheel base of {self.wheel_base} m, but the routes have {sorted(set(self.bases.tolist()))}"
            )
        self.fleet: Any = None
        self.initial = np.empty((len(vehicle), 3))

    def fuse(self, controller: Controller):
        """Select the native loop only for the exact controller implementation it executes."""
        if type(controller) is not FleetController:
            return None
        if not ((self.bases - controller.wheel_base).abs() <= controller.tolerance).all():
            raise ValueError("controller and simulated vehicle wheel bases differ")
        self.fleet = binding().Fleet(controller.paths, self.paths, len(self.bases), usable_cpus())
        return self._advance

    def reset(self, rows: np.ndarray, states: np.ndarray, time_ns: int) -> None:
        """Start rows with the measured steering, acceleration and velocity held."""
        if self.fleet is None:
            self.fleet = binding().Fleet([], self.paths, len(self.bases), usable_cpus())
        self.initial[rows] = states[:, [4, 5, 3]]
        self.fleet.reset(rows, states, time_ns)

    def step(
        self, rows: np.ndarray, commands: Sequence[ControlOutput | None], until_ns: int
    ) -> np.ndarray:
        """Integrate the held commands up to the next control or observation boundary."""
        targets = self.initial[rows]
        for i, command in enumerate(commands):
            if command is not None:
                if command.acceleration_mps2 is None:
                    raise ValueError("AutowareVehicleModel requires acceleration_mps2")
                targets[i] = (
                    command.steering_tire_angle_rad,
                    command.acceleration_mps2,
                    command.velocity_mps,
                )
        return self.fleet.step(rows, targets, until_ns)

    def _advance(self, rows, new, plan, motion, dt, now_ns, arrival_ns, until_ns):
        """Publish new world plans once and run both clocks inside the binding."""
        if len(new):
            selected = torch.as_tensor(new, device=plan.device)
            trajectory = control_trajectory(plan[selected], motion[selected], dt)
            self.fleet.receive(
                new,
                trajectory.double().cpu().numpy(),
                np.full(len(new), now_ns, dtype=np.int64),
                np.full(len(new), arrival_ns, dtype=np.int64),
            )
        states, _ = self.fleet.advance(rows, until_ns)
        return states
