# Data: Scene concepts

Devkit sources return the installed T4Scene SDK's public Scene and Frame
objects. The SDK owns observation types, coordinate transforms, shared array
operations and Protobuf exchange. [T4Scene Python API](https://github.com/tier4/T4Scene/blob/main/t4scene/python/README.md) · [Protobuf format](https://github.com/tier4/T4Scene/blob/main/t4scene/proto/README.md)

A planning output is a T4Scene `PlanningOutput` (`t4scene.data.plan`): candidate trajectories keyed
to a Scene anchor, with an optional turn decision. The devkit has no plan type of
its own: it reads and builds `PlanningOutput`s. Stored plan files (a directory of
`PlanningOutputs`, one per window) are written and read by [t4/plan_files.py](t4/plan_files.py).

## Plans and the recorded future

[plans.py](plans.py) provides:

- `resample_plan()`: a plan on another grid (a pose count and an interval in
  nanoseconds), a grid beyond its horizon refused unless extrapolation is asked for;
  `resample_poses()` is the same for pose tensors, `plan_horizon_ns()` gives a plan's
  horizon (intervals in seconds become nanoseconds through `common.timestamps.interval_to_ns()`).
  Optional velocity, acceleration and front wheel angle are linearly interpolated per
  candidate, holding the first sample before it starts and the last when extrapolating.
- `published_predictions()` selects candidate zero, resamples to the last whole
  replay tick, and calls `published_plans()`. Each column uses at least float32,
  preserving float64 inputs. Rows with different input precisions are resampled
  separately before the combined result is promoted to a common dtype. The executor receives local poses
  and three motion targets. An explicit velocity keeps its sign. Missing velocity
  uses segment distance divided by the tick duration, starting at the origin.
  Missing acceleration uses forward differences of the resulting velocities and
  zero at the end. Missing front wheel angle defaults to zero. A planned angle
  is independent of measured tire feedback and the controller's steering command.
- `future_plan()`: the recorded ego future of a Scene as a one-candidate plan,
  `future_poses()` the same poses for several Scenes.
- `history_poses()`: checked ego poses through the current row.
- `anchor_ego_pose()`: interpolates an ego pose at the anchor.
- `anchor_ego_poses()`: the same for several Scenes, read together; `anchor_ego_pose()` is its one-Scene case.
  `recorded_future_horizon()`: measures the supported future duration.
- `validate_scene_sampling()`: checks the Scene grid and optionally a prediction's
  interval in nanoseconds. `future_plan()` interpolates recorded ego observations onto a
  uniform future grid.

## Scenes derived with a displaced ego

[augmentation/](augmentation/README.md): the Frenet join back onto the recorded future and the
rigid ego shift of a Scene, the Scenes derived from a recording with the ego moved.

## Identity and fields

[window_id.py](window_id.py) is the one build and parse pair of a window id
(`"{recording}@{frame}@{version}"`, `window_id()` and `parse_window_id()`), and `plan_key()`
keys stored plans by it. [scene_fields.py](scene_fields.py): `requested_fields()` validates the
requested blocks (`None` means all).

## Scene time grid

[scene_times.py](scene_times.py): `scene_step_ns()` / `scene_step_s()` read a Scene's own row
interval, validating its rows as one equally spaced grid, wherever a Scene exists;
`require_grid_times()` rejects known observations off that grid at a row-indexed metric. The unit
conversions and grid arithmetic they use are `common.timestamps`.

## Standstill

[standstill.py](standstill.py) holds `STANDSTILL_MPS`, the one speed under which the
  ego is stopped. Every "is the ego stopped or moving" decision takes a parameter named
  `standstill_mps` with that default. A quantity that is not that keeps its own value and says why:
  the placed executor's slow regime (`sim/batched/executors.py`), a controller threshold that mirrors
  an Autoware node parameter (`drivers/controllers/longitudinal.py`), a tracked box's speed
  (`evaluation/defaults.py`, `database/catalog/centers.py`), a published metric's constant (the PDM collision and
  time-to-collision kernels), the steering singularity guard (`sim/kinematics.py`).
