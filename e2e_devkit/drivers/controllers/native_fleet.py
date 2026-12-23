"""The shared native binding and its trajectory layout."""

from pathlib import Path

import torch
import yaml

from e2e_devkit.common.extras import require_extra
from e2e_devkit.geometry.angles import cos_sin_to_yaw

AUTOWARE_CONTROL_INTERFACE_VERSION = 6
"""The version of the `autoware_control` binding's interface this module is written for (`docs/autoware-control.md`); a binding must report this one as `interface_version`."""


def binding():
    """Load the optional Fleet binding and check its array contract."""
    try:
        binding = require_extra("autoware_control")
    except ImportError as error:
        raise RuntimeError("Build and source the external autoware_control binding") from error
    version = getattr(binding, "interface_version", None)
    if version != AUTOWARE_CONTROL_INTERFACE_VERSION:
        raise ValueError(
            f"the autoware_control binding has interface version {version}, expected "
            f"{AUTOWARE_CONTROL_INTERFACE_VERSION}. Rebuild the external autoware_control binding"
        )
    return binding


def control_trajectory(plan: torch.Tensor, motion: torch.Tensor, dt: float) -> torch.Tensor:
    """Pack world poses and targets as Fleet rows [x, y, yaw, speed, acceleration, front wheel angle, time]."""
    time = dt * torch.arange(1, plan.shape[1] + 1, dtype=plan.dtype, device=plan.device)
    return torch.cat(
        (
            plan[..., :2],
            cos_sin_to_yaw(plan[..., 2:4])[..., None],
            motion.to(plan.dtype),
            time.expand(plan.shape[:2])[..., None],
        ),
        dim=-1,
    )


def parameter_files(params_dir, files):
    """Load the same ordered ROS parameter files passed to the component or native binding."""
    if not files or isinstance(files, str):
        raise ValueError("expected a nonempty sequence of ROS parameter files")
    paths = [str(Path(params_dir) / name) for name in files]
    params = {}
    for path in paths:
        try:
            params.update(yaml.safe_load(Path(path).read_text())["/**"]["ros__parameters"])
        except (KeyError, TypeError, ValueError, yaml.YAMLError) as exc:
            raise ValueError(f"Expected /** ROS parameters in {path}") from exc
    return paths, params
