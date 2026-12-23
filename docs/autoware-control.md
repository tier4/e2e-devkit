# Autoware control for closed-loop evaluation

The Devkit wheel includes the Python controllers and vehicle adapter. Build the native extension
separately for Fleet or the Autoware plant. Supply parameter files from your application.
No planner package supplies runtime code to these adapters.

| Use case | Controller | Vehicle |
| --- | --- | --- |
| Fast batched replay | `FleetController` | `AutowareVehicleModel` in the same native loop |
| Inspect every command | Any compatible `Controller` including Fleet | `VehicleModel.step` |
| Check the Autoware ROS 2 component | `LockstepController` | A configured plant or CARLA |
| CARLA trajectory mode | ACS trajectory follower | CARLA physics |

## Build requirements

Fleet needs an external Python extension named `autoware_control` implementing
the binding contract below. Supply it in the Python environment running the job.
The pure pursuit controller with a compatible Python vehicle model requires no extension.

## Configure batched replay

Start from [the closed-loop job](examples/closed_loop.yaml), remove
`simulator.tracking`, keep the planner factory and add these settings to the existing mappings.

```yaml
driver:
  factory: e2e_devkit.drivers.constant_velocity:constant_velocity_driver
  controller:
    factory: e2e_devkit.drivers.controllers.fleet_controller:FleetController
    kwargs:
      params_dir: /path/to/parameters
      controller_files: [nearest_search.param.yaml, trajectory_follower_node.param.yaml,
                         pid.param.yaml, mpc.param.yaml, vehicle_info.param.yaml]
simulator:
  vehicle_model:
    factory: e2e_devkit.sim.batched.autoware_vehicle:AutowareVehicleModel
    kwargs:
      params_dir: /path/to/parameters
      plant_files: [simulator_model.param.yaml, vehicle_info.param.yaml]
  planner_latency_s: 0.0
  control_mode: auto
recording: none
```

Paths can be absolute or relative to `params_dir`. Supply ordered ROS YAML files with
`/**` and `ros__parameters`. Put the model geometry in both lists. Devkit validates wheel
bases against the routes. Set the latency from your own measurements. The controller period
comes from `ctrl_period`, and the plant uses `timer_sampling_time_ms`.
The PID configuration must supply `brake_keep_dist` and `brake_keep_overshoot_dist`.
For older profiles, put the defaults for these two parameters from the matching PID
package in a file **before** `pid.param.yaml` in `controller_files`. The later vehicle
settings override those defaults.

For a command trace set `simulator.control_mode: step` and `recording: full`. For a
different controller replace only `driver.controller`, for example with
`factory: e2e_devkit.drivers.controllers.pure_pursuit:pure_pursuit_controller`.
The Autoware plant requires steering, acceleration and velocity targets. A controller
receives the current measured ego frame and its held plan. The stepped replay adapter
supplies ego feedback only. Controllers that need additional sensors need a suitable source.

## Run the Autoware Controller node in Lockstep

Use separate ROS overlays for Lockstep and Fleet replay. Both can supply packages
named `autoware_trajectory_follower_node` and `autoware_mpc_lateral_controller`.
Build and run Fleet in a shell sourced with the matching controller
packages. Source the component workspace in a fresh shell for Lockstep.

Set `driver.controller.factory` to
`e2e_devkit.drivers.controllers.lockstep_controller:LockstepController`.
Keep the parameter directory and ordered controller file list. For older parameter sets,
prepend the installed node's `share/autoware_trajectory_follower_node/param/trajectory_follower_node.param.yaml`
by absolute path. This supplies required fields such as `cyclic_message_timeout_thr_sec`
before vehicle overrides. For batched replay use `input.batch_size: 1` and one active
session per process. Use separate processes for independent ROS contexts. For CARLA
use the [control job](carla.md) and omit the replay plant.

The adapter loads the actual Controller component. Each tick publishes odometry,
acceleration, steering and operation mode. A newly delivered plan is transformed once,
with its motion targets and original world anchor. A missing or stale command fails the case.

## Native execution

See the [binding contract](#the-autoware_control-binding) for the required version.

| Construction | Operation | Result |
| --- | --- | --- |
| `Fleet(controller_files, plant_files, size, workers)` | `advance(rows, until_ns)` | Run all due events and return state and the last held command |
| `Fleet(controller_files, [], size, workers)` | `control(rows, feedback, now_ns)` | One command per row from external feedback |
| `Fleet([], plant_files, size, workers)` | `step(rows, commands, until_ns)` | Hold external commands and integrate each vehicle up to the boundary |

All three use `reset(rows, states, time_ns)`. The command columns are front tire
angle in radians, acceleration in m/s² and target speed in m/s. The vehicle
models here consume acceleration and steering. A state contains x, y, yaw,
longitudinal speed, tire angle, acceleration and yaw rate. At equal timestamps
the vehicle finishes the previous interval before control reads feedback.

Each live SessionDriver session owns its follower. `Fleet.control_sessions`
runs single-row followers together with independent clocks, including when
their order changes. The caller submits ready sessions in one `drive_batch`.
The CARLA server does not collect separate RPCs into a batch.

The controller acts over a half-open interval. The plant integrates through the end
boundary before a simultaneous replan and control tick. The following control decision
therefore sees newly published zero-latency plans.

## The `autoware_control` binding

Replay checks the binding before opening the dataset. The merged `run.json` records
the compiled components under `source.build`. These values also contribute to the
run fingerprint, so ranks built from different sources cannot be merged.

| Binding attribute | Field in `source.build` | Meaning |
| --- | --- | --- |
| `vehicle_model_source` | `vehicle_model_source` | Repository identifier for the vehicle model |
| `vehicle_model_commit` | `vehicle_model` | Revision of that repository |
| `controller_commit` | `controller` | Controller revision |

The module also exports the following API.

- `interface_version: int` must equal `AUTOWARE_CONTROL_INTERFACE_VERSION` (6).
  Rebuild the extension if preflight reports a mismatch. Bump both versions
  together when changing metadata, signatures, array layouts, units or semantics.
- `Fleet(controller_params: list[str], plant_params: list[str], size: int, workers: int)`: `size`
  independent controller-and-vehicle pairs (the batch rows); the lists hold paths of parameter
  files, the controllers' and the vehicle model's; `workers` threads step the rows.
- For external feedback, pass an empty `plant_params` list. After reset and plan
  submission, call `Fleet.control(rows, feedback, now_ns)` at the configured period.
  Each row holds world x, y, yaw, longitudinal speed, tire angle, longitudinal
  acceleration and yaw rate in SI units. The result contains tire angle,
  acceleration and speed. Reset affected rows after a control failure.
  `advance` requires both components. Each call requires unique row indices.
- `Fleet.control_sessions(sessions, feedback, ticks)` accepts one distinct
  single-row controller fleet per active session and one time per session.
- For external commands, pass an empty `controller_params` list.
  `Fleet.step(rows, commands, until_ns)` applies the held command in each row
  through the requested boundary and returns `float64[K, 7]` states. Commands
  have shape `[K, 3]` in the same order as the output of `Fleet.control` above.
- `Fleet.reset(rows: int64[K], states: float64[K, 6], time_ns: int)`: start the pairs of `rows` over
  at `states` = `[x (m), y (m), yaw (rad), speed (m/s), steering tire angle (rad), acceleration
  (m/s^2)]` at simulation time `time_ns` (int, nanoseconds).
- `Fleet.receive(rows: int64[K], trajectories: float64[K, N, 7], stamps_ns: int64[K],
  arrivals_ns: int64[K])`: hand each row a trajectory, stamped `stamps_ns` and reaching its
  controller at `arrivals_ns`; a trajectory point is `[x (m), y (m), yaw (rad), speed (m/s),
  acceleration (m/s^2), front wheel angle (rad), time from the stamp (s)]`.
- `Fleet.advance(rows: int64[K], until_ns: int) -> (state, _)`: step the pairs of `rows` to
  `until_ns`; `state` is `float64[K, 7]` `[x, y, yaw, speed, steering tire angle, acceleration, yaw
  rate]` in m, rad, m/s, rad, m/s^2 and rad/s, in the order of `rows`; column 5 contains longitudinal acceleration. The
  second item is ignored.
