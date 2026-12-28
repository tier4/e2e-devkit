# Driving strategies

[`drivers/contract.py`](../e2e_devkit/drivers/contract.py) holds the whole driver contract:

- `Driver` is what every job calls: a `name`, its Scene `requirements`, the `sensors` a closed-loop
  or replay job decodes for it, `runs_torch`, `drive_batch(scenes, session_ids=None)` and the
  session hooks `start_session`/`close_session`. It is a `Protocol`; the jobs check it when they
  build a driver.
- Optional capabilities: `PreparesInputs` (`prepare_batch`, inputs built ahead on the open-loop
  reader thread), `PreparesMaps` (`prepare_map`), `BindsRank` (`bind_rank`),
  `BindsMapResources` (`bind_map_resources`) and `Closes` (`close`, called once when the job ends). A driver offers
  one by defining its method; the jobs refuse a driver that sets one to anything not callable,
  `None` included.
- `ModelDriver` composes a `Planner` and a `PlannerDataAdapter`; Scene calls and prepared-batch
  calls produce `PlanningOutput` values. `SessionDriver` adds per-rollout sessions.
- `StatelessDriver` gives a driver without a model or sessions the members it does not need to
  write (`EgoPlansDriver` is one).
- `observation(scene)` is the part of a Scene a driver may see; an adapter's `prepare_scene` cuts
  with it.

```python
from e2e_devkit.drivers.contract import ModelDriver, Planner


class MyPlanner(Planner):
    def __init__(self, runtime):
        self.runtime = runtime

    def plan_batch(self, batch):
        return self.runtime(batch)


driver = ModelDriver(MyPlanner(runtime), adapter)
plan = driver.drive(scene)  # PlanningOutput
plans = driver.drive_batch(scenes)
```

## Constant-velocity baseline

[`constant_velocity_driver`](../e2e_devkit/drivers/constant_velocity.py) is a `Planner` with
its adapter, built from a factory spec like any other Driver. It is the floor a score is read
against: it extrapolates the anchor's ego velocity and uses no map and no sensors.

```yaml
driver:
  factory: e2e_devkit.drivers.constant_velocity:constant_velocity_driver
  kwargs: {num_poses: 40}
```

A model-owned Driver is built the same way, from its own `module:callable`. A model that
loads weights names them under `identity.artifacts` (hashed into the run identity):

```yaml
identity:
  artifacts: {checkpoint: /path/to/model.ckpt}
```

Configure map/goal fields and sensor channels/sweeps in the Source and job settings; an
adapter declares the fields it needs through `requirements`.

## Recorded replay

A model-owned Driver needs no registration, only a factory.
For open-loop inference and scoring, give its factory to the
[Scene open-loop tool](scene-open-loop.md); a model that writes a plan directory (one
`PlanningOutputs` per window) is scored without running it by `EgoPlansDriver` (see [Store and replay plans](#store-and-replay-plans)), and a plan
must be made at its Scene's anchor, or that case fails.

A data list of T4 Scenes is rolled out in closed loop with a Driver factory on the batched simulator
(install the `closed-loop` extra):

```bash
t4e2e evaluate-closed-loop docs/examples/closed_loop.yaml --output-dir outputs/closed_loop
```

The [closed-loop job example](examples/closed_loop.yaml) names the data list and the Driver (whose adapter's `sensors` say which images and sweeps are read),
and the simulator's settings. A row of the list names the recording and its first frame. The rows of a
rank are batched by map (rows run together, and their Scenes share one map store, so a map is
decoded once per batch), and every row is one episode of the simulator: each tick the rows that ask for a
plan (every `simulator.replan_steps` ticks) give their Driver a live Scene, which the simulator adopts and
the executor follows on the caller's device. Every Driver is called as `drive_batch(scenes, session_ids)`; a
`SessionDriver` gets one session per rollout, opened before the first tick and closed with the run, also on failure.
The Driver's plan, its first candidate on the Scene's tick grid (resampled from its own interval when that
differs), is followed whatever its length, and its `turn_indicator` is what the ego commands (disabled when
the plan has none); the Driver sees the history of the commands it gave, not the human's.

`simulator.perception_mode: reproducer` (the default) serves each tick the recorded frame nearest the simulated ego, as
Autoware's perception reproducer does, with its camera payloads at their recorded poses and its LiDAR sweeps re-expressed
from the recorded base_link to the simulated one (cameras cannot be re-expressed); an ego that stands still
for 50 ticks searches a wider area for its frame and, 50 ticks later, is placed back on the recording. `replayer` serves the recording on the
simulation clock instead. Frames are consecutive LiDAR frames of the recording, so a recording must carry
them, and the tick is their interval.

For indexed Scenes use a [range list](../e2e_devkit/data/t4/README.md#fixed-and-variable-lengths).
Each span defines its start and number of states. Omit `simulator.episode_s`
and `input.center_stride` because the list already specifies the intervals.
Rollout needs at least two consecutive states. Cases in the same recording
can share a decode within a batch.

A Dataset-backed anchor list uses a common `simulator.episode_s` to define
the rollout length. Use a range list for explicit starts and lengths.

Episodes may start at the first recording row. Until a complete history is
available, the driver receives a fixed time grid with unavailable observations
masked. Recorded objects and signals follow the selected recording frame;
simulated ego history advances with each executed tick and restarts on a
simulator reseed. An executor uses the initial measured state for its numerical
startup.

Declaring `annotations` in the driver's required Scene fields moves both the first
inference and the start of scoring to the first available tracked-object batch in
the requested route. An empty batch is a valid observation. A driver with optional
or unrequested annotations starts at the requested row. Recorded history up to the
first plan is available to the driver.

For comparisons on the same recording and route list, match the `route` in both
runs' `segments.jsonl` files. The route ID and `start_row` identify the requested
anchor. Compare `model_start_row` (the first scored row) and `stop_row_exclusive`
(the end of the selected recording interval) to check that the two drivers were
scored from the same start against the same reference interval. For example, if a
route starts at row 31 and the first batch arrives at row 34, a driver requiring
annotations starts scoring at 34 and a driver with optional annotations at 31.
Report such routes separately in a like-for-like comparison. Check each run's
`failures.csv` for routes missing from its scored results. A driver requiring
annotations has no scored segment if the interval contains no batch or fewer
than two rows remain after selecting its start. The trace header also records
all three row bounds for each scored segment.

A rollout ends at three times its recorded ticks,
at the goal (the last replayed frame, within `goal_reach_m`), or when the ego diverges 50 m from the recording. A row that cannot be read, and every row of a batch whose
rollout raises, is a failure in `failures.csv`.

Output of a run: `segments.jsonl` (one judged row per rollout: collision, road-border, strong-brake and
route blocks, a `contact` block with the at-fault contacts and PDM's time-to-collision verdict, and a `comfort` block with top
speed, acceleration, yaw rate and stuck), `tdigests.jsonl`, `summary.json`, `failures.csv`, one trace per rollout under `rollouts/driver/`, and
`run.json` (see [Closed-loop results](#closed-loop-results)). `--launch-ranks N` runs one rank per visible
GPU and merges them; `--rank` and `--world-size` (or `RANK` and `WORLD_SIZE`) split a run by hand. The pass checks are set by the config's `pass_conditions`
(without it, the packaged per-group table [`pass_conditions.yaml`](../e2e_devkit/evaluation/closed_loop/pass_conditions.yaml); a group it does not list is judged on at-fault collision, road border, red light, strong brake, goal reach and snap; a Scene's red lights are judged on the map's stop lines with the served frame's signals).
Agents are the Scene's box and cylinder annotations; polygons are not agents. Reactive traffic is not simulated.

The Driver's observation replaces ego history with simulated
motion and rebases public objects and goals around that ego. Native map and route
references retain their own registration. The Scene's `model_data` is
discarded; the model adapter must rebuild what it needs from public fields or
reject the replay. An adapter that reads only prepared inputs therefore needs
model-owned reconstruction before using this path.

Sensor bytes and calibration come from the recording. The decision clock advances
one tick even when the reproducer repeats or skips a recorded frame. The live Scene
shifts the grid and all measurement timestamps together, preserving each observation's
age relative to its recorded frame. The driver returns its plan at the decision time.
The runner advances the ego in the plane and
requires a planar `global_origin_3d` in the first Scene. It checks this
before opening a Driver session. If a later Scene has a tilted registration,
the observation can use it only at its recorded ego pose.

## Closed-loop job

`t4e2e evaluate-closed-loop` rolls the rows of a data list out with a Driver (see
[Recorded replay](#recorded-replay)), judges every rollout under the job's pass rules and writes the
[result files](#closed-loop-results). The config is a YAML mapping, as in the
[closed-loop job example](examples/closed_loop.yaml):

- `input.data_list` is the data list to roll out; `input.center_stride` and `input.max_rows` thin it.
  `input.batch_size` rows are rolled out together (default 32).
- `driver` is the Driver factory, `{factory: "module:callable", kwargs: {...}}`. A Driver that implements
  `BindsMapResources` gets the lookup of the dataset's stored Lanelet2 OSM, by Scene ID.
- `simulator.perception_mode` is `reproducer` (default) or `replayer`
  ([below](#the-replayer-perception-mode)). A range list may name each span's `perception_mode`
  instead, on every span: each span then runs under its own mode, in batches of one mode, and the
  config takes no `simulator.perception_mode`. `simulator.replan_steps` sets the ticks between replans
  (default 1, a plan every tick), `simulator.goal_reach_m` the goal radius and `simulator.episode_s`
  the seconds of recording a row covers. `simulator.max_steps_per_frame` bounds the ticks per
  recorded frame (default: the perception mode's); 1 under `replayer` ends a row with its recording.
  `simulator.goal_on_arrival` (`replayer` only, default false) ends a row at its goal as soon as the
  ego arrives, its ground match within `goal_reach_m` of the recorded route's end, instead of once
  the last frame is served; for whole routes, whose recording often waits at the destination. A
  restarting route does not start again from a row within `goal_reach_m` of its end: it has arrived.
- `executor` is `{name: placed | pure_pursuit | autoware_control, params}`
  (default `placed`; `autoware_control` takes `params_dir`, [below](#ego-executors)). The engine passes the tick length and each row's vehicle (the
  Scene's `EgoShape` values); `pure_pursuit` is a bicycle model at the rear axle and converts from base_link with
  `base_link_to_rear_axle`. `pure_pursuit` steers to the plan pose `lookahead_s` ahead (default 1 s; `null` takes
  Autoware's distance rule), reaches the commanded curvature `steer_delay_s` late with a `steer_lag_s` lag, and
  covers the plan's next step through an acceleration lag `accel_lag_s` (`longitudinal: first_step`, the default)
  or under a model of the e2e planner node, Autoware's stop point fixer and PID controller (`longitudinal: autoware`,
  reading the speed `controller_speed_lag_s` late). That model has the Autoware packages' default parameters and
  reads no vehicle's: to simulate a specific vehicle, use `autoware_control` with its parameter files. That executor
  also follows a different trajectory, without the node's speed smoothing and force stop or the stop point fixer
  ([Ego executors](#ego-executors)).
  The simulated ego's speed, steering angle and yaw rate are those its executor reports
  (`autoware_control`: the vehicle model's). An executor that reports none (`placed`, `pure_pursuit`) gets the kinematic steering
  angle, atan(wheel base x yaw rate / speed) of each tick at the speed it started with, within
  +-0.7 rad, the last angle held below 0.5 m/s, and the yaw rate of its pose change; an episode
  starts from the recorded speed and steering history.
- `perturbations` is a list of `{start_lateral_m, steering_bias_rad, observed_speed_lag_s,
  observed_accel_lag_s}`; every row is rolled out once under each (the route ends `~p<k>` when there are several
  and the segment row has a `perturbation` field). The ego starts `start_lateral_m` to the left of its recorded
  pose; the Driver reads its steering angle `steering_bias_rad` off and its speed and acceleration late, as the
  localization and the steering sensor of a car report them. A Driver that overwrites those inputs is not
  perturbed by them.
- `pass_conditions` is `{default: {check: bool}, groups: {group: {check: bool}}}` (checks `collision`,
  `road_border`, `red_light_violation`, `strong_brake`, `goal_reach`, `snap`, all enforced unless
  switched off); a group without an entry uses `default`, and every row of a data list is in the group `driver`. A config
  without `pass_conditions` uses the packaged table,
  [`pass_conditions.yaml`](../e2e_devkit/evaluation/closed_loop/pass_conditions.yaml); a config's own
  `pass_conditions` replaces it whole.
- `mining` is `{border_margin_m, moving_mps, credit_gap_ticks, credit_width_ticks, label,
  restart_gap_s, max_lag_m, max_lead_m}`; a key left out keeps its default (0 m, 1.0 m/s, 15, 15,
  the label defaults below, no restart and no lag or lead limit). With it the job mines:
  it finds each route's first offence, credits the frames before it, repairs the label of every
  credited frame and writes the frames whose repaired label is safe as training Scenes
  (`mined_scenes/`, below). It writes `mined.jsonl`, one record per route: its first offence (a
  collision while moving faster than `moving_mps`, or a road-border distance of at most
  `border_margin_m`, by default the ego touching or crossing the border, as in the evaluation's
  `road_border` check; the collision when both start on one tick) and the frames served from
  `credit_gap_ticks + credit_width_ticks` ticks before it to `credit_gap_ticks` ticks before it,
  both included (`credit_width_ticks + 1` ticks, 1.5 s to 3.0 s before the offence by default), each
  with the simulated and the recorded ego pose. `border_margin_m` is at most 0.5 m, the margin within
  which the rollout measures the road-border distance; a larger value is refused. A config without
  `mining` writes neither `mined.jsonl` nor `mined_scenes/` and removes those an earlier run left in
  the output directory.

  Every record of `mined.jsonl` has `route`, `scene`, `start_row` (the row the data list asked for),
  `model_start_row` (the row frame 0 is served from: later than `start_row` when the driver needs
  tracked objects and the recording has none yet), `driven_m` (the distance driven up to the offence,
  or over the whole episode without one) and `outcome`:

  | `outcome` | Meaning | Further fields |
  | --- | --- | --- |
  | `clean` | no offence | none |
  | `start_not_clean` | the episode already offends on its first tick, so nothing is mined | none |
  | `offence` | an offence with its whole credit window inside the episode | below |
  | `offence_before_credit_window` | an offence too early for a credit window | below, with `credited` empty |

  The two offence outcomes carry `offence` (`collision` or `road_border`), `offence_tick`,
  `contact_kind` and `at_fault` (the evaluation judge's kind and fault of the first contact of the
  track the ego overlaps on the offence tick, which may have begun before it at a lower speed;
  `NONE` and `false` when the judge finds no overlap there; both `null` for a road-border offence)
  and `credited`, one entry per
  credited frame: `tick`, `frame` (the episode frame served on that tick), `row`
  (`model_start_row + frame`, the recording row of that frame), `pose` `[x, y, cos, sin]` and `speed`
  of the simulated ego on that tick, and `recorded_pose`, the recorded ego's pose at that frame. A
  record with credited frames also has `driven_poses`, the simulated ego's poses from the first
  credited tick to the offence tick, both included.

  **Label repair.** Only a `mining` block with a `label` mapping repairs labels and writes training
  Scenes; without one, mining writes `mined.jsonl` (the credited entries without `label`) and the
  `mpd` of `summary.json`, and removes a `mined_scenes/` an earlier run left. `mining.label` is
  `{horizon_s, agent_clearance_m}` (a key left out keeps its default, 8.0 s and 0.2 m; `label: {}`
  takes both); `horizon_s` must be a whole number of the input's frames, and both are finite and not
  negative (`horizon_s` positive). The repaired label of a credited frame is the ego future over
  `horizon_s` that joins the simulated ego back onto the recorded ego future of that frame:
  [`data.augmentation.frenet_join.FrenetJoin`](../e2e_devkit/data/augmentation/frenet_join.py) on the recording's frame
  interval, with the merge times and limits it names; a
  merge must end by the label's last step. Every credited entry gets `label`, the first of these
  that applies:

  | `label` | Meaning |
  | --- | --- |
  | `kept` | written as a training Scene; the entry also has its `scene_id` |
  | `no_recorded_history` | the recording has fewer rows before the frame than the driver is shown, or the driver did not yet know all of its history rows on the frame's tick (an episode that starts within its history, whose served frame runs ahead of its ticks) |
  | `no_recorded_future` | the recording has no `horizon_s` of consecutive frames after the frame |
  | `unreadable_recording` | the recording cannot give the label's rows (for instance a missing ego pose or velocity); the job logs why, and the route's evaluation is unaffected |
  | `unobserved_agents` | a future row of the label has no object observation, so its clearance cannot be checked (a row observed with no objects passes) |
  | `no_feasible_join` | no merge time gives a join within the limits that ends inside `horizon_s` |
  | `label_near_agent` | a box of the repaired label comes within `agent_clearance_m` of a recorded agent of its step |
  | `label_near_border` | a box of the repaired label comes within `border_margin_m` of a road border, by default touches or crosses it |
  | `no_recorded_ground` | a step of the label has no recorded segment with a known ground near the recorded row of its time to stand on |

  **Training Scenes.** `mined_scenes/` is a Scene dataset (`index.json`, `metadata.json` with a
  window profile on the input dataset's frame grid, `scenes/`, `maps/`) that any Scene reader opens, with one Scene per kept frame in the order of `mined.jsonl`. A Scene is the
  recorded window of the credited frame, the driver's history rows up to it and `horizon_s` of rows
  after it, placed around the simulated ego: the ego's history rows are the ones the driver was shown
  on that tick (read through the route's speed and acceleration lags and steering bias), its future
  rows are the repaired label in physical units (pose, velocity, acceleration, yaw rate, and the tire
  angle of its speed and yaw rate; the recorded turn indicators and their availability; each step
  standing on the recorded ground under it), and the agents, map, signals and route are the recording's. A
  Scene carries no sensor payloads, even when the input Scenes store them inline; the recording's
  images and sweeps stay reachable through its `recording_id` and row times. Its
  `scene_id` is `<recorded window id>/mined/<route>/<tick>` and it is tagged `mined:<offence>`. A
  model's own Scene converter turns these Scenes into its training rows.

  A mining run's `summary.json` also has `mpd`, the pseudo MpD (km per offence) of its records:
  `routes` and `km`, the routes that start clean (every outcome but `start_not_clean`) and the
  distance they drove up to their first offence (`driven_m`), and under `offences`, per kind, the
  routes whose first offence is of that kind and the km per such offence (`null` without one). The
  kinds are `collision` (every contact, whoever's fault, the ego hit from behind included),
  `collision_at_fault` (a contact whose record has `at_fault`), `road_border`, `any` (every offence)
  and `any_at_fault` (a road-border offence or an at-fault contact). Each route counts one offence
  at most, its first; what it would have done afterwards is not counted, so a route whose first
  contact is not its fault counts no at-fault offence, whatever it hit later. The route itself still
  runs to its end, and its segment row and pass checks judge every tick of it.

  **What MpD counts is a decision.** Only the first offence of each route counts, with the distance
  driven up to it; there is no stall offence; contacts are counted both at fault and whoever's fault.
  The offence rules are `moving_mps` and `border_margin_m` above; the counting is `mining.mpd`.

  **Whole routes.** With `restart_gap_s` (seconds on the frame grid, from a range data list) a
  rollout ends on its first offence instead of running on, and a rollout that ends before its
  route's end (on an offence, or diverged) starts again from the recording `restart_gap_s` after the
  frame it ended on, or after the first frame at or past its ego's ground match when the ego had
  driven further along the recorded route, so no stretch of route is driven twice, to the same end,
  as a row of its own (its `route` is its route's, with `~r<n>` for its `n`-th start again; its
  `start_row` is its new start).
  The restarted rows run in rounds after the rows before them, until every route reaches its end;
  each is a record of `mined.jsonl` and a segment row, so `mining.mpd` counts every offence of a
  whole route with the km between them. A restart into a recorded state that already offends is a
  `start_not_clean` record and counts neither km nor offence. Each rank record lists its restarted
  rows (`restarts`), and `run.json`'s `num_restarted` counts them; `num_completed` counts every row.
  With `max_lag_m` (it needs `restart_gap_s`) a rollout also ends, without an offence, on the first
  tick its ego's ground match lies more than `max_lag_m` of recorded route behind the frame it is
  served: on the clock (the replayer) an ego that falls behind, for example in traffic that drives
  itself, is served the signals, route and agents of a recording that has left it. With `max_lead_m`
  (it needs `restart_gap_s` too) a rollout also ends, without an offence, on the first tick its
  ego's ground match lies more than `max_lead_m` of recorded route ahead of the frame it is served:
  an ego that drives on while the recording waits leaves the recorded scene, its map and agents
  behind. Either way its route starts again from the recording like after an offence.
- `--launch-ranks N` runs N ranks, rank r on the r-th entry of `CUDA_VISIBLE_DEVICES` alone (a GPU
  listed k times runs k ranks), each writing under `<output-dir>/rank-<r>`, and merges them into
  `<output-dir>/merged`; rank logs and status are under `<output-dir>/orchestration`. A launcher gives each rank
  `RANK`, `WORLD_SIZE` and `LOCAL_RANK`, which `--rank` and `--world-size` default from, so a rank can also be
  started by any other launcher, or by hand with those options. The rows are split into contiguous shares of
  the list order.
- `--timing` adds up the wall time of each rollout stage (scoring and the route traces), synchronising the GPU
  around each stage, prints the table and writes it to `<output-dir>/timing_<rank>.json`.

The `autoware_control` ego executor ([below](#ego-executors)) is opt-in, and only it needs a ROS 2
and Autoware build: a Python module `autoware_control` that binds Autoware's controllers and vehicle
model, and the vehicle's parameter files. The devkit holds neither; the project that runs the
executor builds the module, pins the Autoware sources and the parameters, and passes their folder.
The module's interface is [specified below](#the-autoware_control-binding). Its
`pilot_auto_control_commit` and `universe_commit`, the commits its controllers and its vehicle model
were compiled from, enter the closed-loop run's scope as `executor.build`, which `run.json` keeps as
its `source.components` fingerprint; the other executors record nothing. A missing module stops
the command before any row is read.

## Closed-loop results

Per run directory:

| File | Content |
|---|---|
| `segments.jsonl` | One row per rollout: route identity, termination, route completion, deviations, the `object` (clearance, near misses), `contact`, `road_border`, `red_light_violation` and `strong_brake` event blocks, `comfort`, `gt_speed`, `turn_indicator`, `reproducer`, `perception_mode`, `passed` and `group` (`driver`). Under several ranks, `segments_<rank>.jsonl` hold each rank's rows. |
| `tdigests.jsonl` | Each route's object and road-border clearance t-digests. |
| `failures.csv` | The rows that could not be rolled out, with the error. |
| `summary.json` | `groups`: each group's pooled metrics and pass counts; `all`: their totals and the pass rate. |
| `run.json`, `rank_<rank>.json` | The run's scope and each rank's record. |
| `rollouts/driver/<route>_0_<frames>.rollout.jsonl` | The per-tick trace. |

The summaries pool the rollouts of both perception
modes; split them by the rows' `perception_mode`, as the `reproducer` block (repeats, snaps) means
different things in each mode.

## Simulation and scoring

Each row starts on its first recorded frame and ends at its goal (within `goal_reach_m` of the last
replayed frame), after diverging (more than 50 m from the recorded path for 30 ticks), or after three
times the recording's duration. The tick is the Scene's frame interval; the Driver is asked for a plan every tick unless
`simulator.replan_steps` says otherwise, and the ego follows its plan through its executor.
A stalled ego is unstuck, first by widening the frame search, then by teleporting it to the recording.
Recorded agents are replayed from the recorded frame nearest the ego. This is the `reproducer`
perception mode, after Autoware's perception reproducer.

### Ego executors

An executor moves the ego one tick along its latest plan and reports its pose and speed, and
optionally its steering angle and yaw rate. It takes the plans as `sim.batched.plans.published_plans` makes them: per
point `[x, y, cos, sin, speed, acceleration, front wheel angle]`, the last three columns derived from
the model's poses (the speed from the distance between points, the acceleration from the speeds, no
wheel angle).

- `autoware_control`: Autoware's trajectory follower, the MPC lateral and PID longitudinal
  controllers of `pilot_auto_control`, drives `autoware_universe`'s simple planning simulator's
  delayed steering-and-acceleration vehicle model, one of each per ego, on the simulation clock.
  Within each tick the vehicle model steps at its own period and the controllers at `ctrl_period`.
  A plan reaches the controllers `planner_latency_s` after the frame it was planned from, with the
  speed, acceleration and front wheel angle columns of the published plan. The executor's params are
  `params_dir` (the vehicle's parameter files, `<name>.param.yaml`, including `vehicle_info`),
  `controller_files` and `plant_files` (the names of the files the controllers and the vehicle model
  read inside `params_dir`: the file set is part of the contract with the binding),
  `planner_latency_s` (measured on the vehicle) and optionally `wheel_base_atol_m` (default 0.05):
  routes whose wheel base differs from `vehicle_info`'s by more are refused. The controllers of a
  batch step on one thread per usable CPU, while the observers measure the tick. The stages of
  Autoware's planning pipeline between the planner and the controller (trajectory modifier, selector
  and validator) are not simulated.
- `placed`: the ego is placed on the plan's pose of each tick.
- `pure_pursuit`: a kinematic tracker of the plan.

#### The `autoware_control` binding

The module is imported only when this executor is built. It exposes:

- `pilot_auto_control_commit: str`, the `pilot_auto_control` commit its controllers were compiled
  from.
- `universe_commit: str`, the `autoware_universe` commit its vehicle model was compiled from.
- `interface_version: int`, required. It must equal `AUTOWARE_CONTROL_INTERFACE_VERSION`
  (`e2e_devkit.sim.batched.executors`, now 2). A binding without it, or with another version,
  is refused when the executor is built. Both are raised together whenever any of `Fleet`'s
  arguments, array layouts, units or meanings below changes: a stale build can keep the shapes and
  change what they mean, which the per-tick shape check of `advance`'s result cannot see. The
  project that builds the binding asserts in its tests that the two are equal.
- `Fleet(controller_params: list[str], plant_params: list[str], size: int, workers: int)`: `size`
  independent controller-and-vehicle pairs (the batch rows); the lists hold paths of parameter
  files, the controllers' and the vehicle model's; `workers` threads step the rows.
- `Fleet.reset(rows: int64[K], states: float64[K, 6], time_ns: int)`: start the pairs of `rows` over
  at `states` = `[x (m), y (m), yaw (rad), speed (m/s), steering tire angle (rad), acceleration
  (m/s^2)]` at simulation time `time_ns` (int, nanoseconds).
- `Fleet.receive(rows: int64[K], trajectories: float64[K, N, 7], stamps_ns: int64[K],
  arrivals_ns: int64[K])`: hand each row a trajectory, stamped `stamps_ns` and reaching its
  controller at `arrivals_ns`; a trajectory point is `[x (m), y (m), yaw (rad), speed (m/s),
  acceleration (m/s^2), front wheel angle (rad), time from the stamp (s)]`.
- `Fleet.advance(rows: int64[K], until_ns: int) -> (state, _)`: step the pairs of `rows` to
  `until_ns`; `state` is `float64[K, 7]` `[x, y, yaw, speed, steering tire angle, acceleration, yaw
  rate]` in m, rad, m/s, rad, m/s^2 and rad/s, in the order of `rows`; column 5 is not read. The
  second item is ignored.

### The `replayer` perception mode

A `replayer` route follows Autoware's perception replayer: the recording plays on the clock
whatever the ego does, and only the ego is simulated. These rules define the mode, whatever data
backs the simulation:

- **The environment follows the clock.** Each tick serves the last recorded frame due by the
  simulation time, by the recorded frame times rather than a frame index or a fixed interval, so a
  recording with a gap stays aligned with the clock. A frame is due from the tick nearest its time,
  as recorded times jitter around their sampling grid. The agents and traffic lights come from
  that frame; the ego's pose never chooses it.
- **The map follows the ego.** The map and route are static: they describe the road around the
  simulated ego, not around the recorded one.
- **Only the ego is simulated.** The ego follows its plans and is never unstuck or teleported to
  the recording, so the `snap` condition always holds.
- **Deviation is measured over the whole recorded path**, since the served frame no longer tells
  where the ego is. A route that passes the same place twice belongs to the `reproducer`.
- **The scene plays to its end.** A route ends at its goal (within 5 m of the last recorded pose)
  only once the clock has served the last frame, so a scene that starts within reach of its goal,
  or an ego that arrives early, still plays out. With `simulator.goal_on_arrival` it ends as soon as
  the ego has driven the recorded route to within reach of its end.
- **The step limit follows the recorded time.** It is three times the recording's duration from
  its frame times (the last frame's time plus one frame interval), so a recording with a gap gets
  the ticks of the time it spans.

The Scene rollouts implement the mode with these limits:

- An ego that passes more than 5 m beyond its goal before the last frame is served does not end
  as `goal`; it runs on until it diverges or reaches the step limit.
- Once the recording has ended, its last frame stays until the route ends, with its agents and
  traffic lights frozen; the `reproducer` block counts those ticks as repeated frames.
- Recorded agents do not react to the ego.

Events start on a flagged tick after at least three clear ticks. An object collision is a negative
signed clearance between the ego box and an agent box. A road-border hit is a distance between the
ego box and a road border or curbstone of the map (`geometry.boxes.box_border_distance`) of zero or
less, where they touch or cross (negative by how deep the border reaches into the box), whether or
not the ego is in a lane; the 0.5 m near-miss count is a
diagnostic. A red-light violation is the ego's front
passing more than 0.5 m over a stop line at a point within 2 m of the centreline of a route lane that is red in both of its latest two recorded light states, which flags the one tick of the crossing; crossing within 2 m of the ego's previous
violation again, e.g. rocking over the line, does not count. A
strong brake is a tick whose executed acceleration, averaged over it and the next four ticks
(0.5 s), is at or below -2.5 m/s²; its steps count every such tick.

`route_completion` is the furthest arc length along the recorded path that the ego's pose projects
to, on its nearest recorded segment, over the path's length. A route that reaches its goal ends
within 5 m of the path's end, so its completion is just below 1. `progress_m` is the arc length the
ego drove, without the jumps of a teleport. `mean_gt_deviation_m` is the mean distance to the
recorded path over the ticks on which a nearby recorded segment heading the ego's way measured it;
`gt_deviation_unmeasured_rate` is the share of ticks without one. Past the last recorded frame the
recording is no longer served, so the deviation there is unmeasured too.

The ego box is the Scene's `EgoShape` as `[base_link_to_front, length, width]`. Clearances are signed, negative by the penetration depth on overlap.

## Reproducible model runs

Factory specs can declare `identity.model_revision`, `identity.artifacts`
(checkpoint name to path), `identity.preprocessing` and `identity.sampling`
(seed and policy). The templates show these fields. Undeclared values remain
unknown. Checkpoints are hashed by content. Source policy and factory arguments
are retained alongside the declarations. Arbitrary model payloads remain opaque.

Sampling stays model-owned. `identity.sampling` is a record of the seed and policy a run
used, kept in its identity and fingerprint; the devkit never passes it to a Driver. The seed a
model samples with is a `kwargs` entry of its factory (or its own configuration), and the
integration writes the same values into `identity.sampling` so the record is true. For results independent of batch/rank order, derive
each sample's random state from its stable identity and, for replay, its tick.
Identity metadata does not change a model's random-number generator.

Scene predictions persist their original inference identity, including failure
markers. Score-only reload reads this saved identity without initializing the
model or reading its checkpoints. Rank merges reject conflicting
recorded identities. Replay resume includes the content identity in its
configuration fingerprint, so replacing weights at the same path triggers a new
rollout. These checks identify configured inputs; they do not assert numerical
equivalence across runtimes or hardware.

## Component boundaries

| Component | Responsibility |
|---|---|
| `PlannerDataAdapter` | Scene input requirements, observation selection, feature construction, batching and decoding to `PlanningOutput` |
| `Planner` | Execute prepared batches and return model-owned raw predictions |
| `ModelDriver` | Compose adapter and planner, returning one `PlanningOutput` per Scene |
| `SessionDriver` | Policy session registry, lifecycle hooks and per-session tick accounting |

The Planner has no adapter. The ModelDriver does not implement model-specific history
selection, cache handling, tensor construction or output resampling. Simulators own
world advancement and physical execution; evaluation tools own scoring and persistence.

## Adapter input and output contracts

Implement `_build_input(selected_scene)`, `collate_inputs(inputs)` and
`convert_output(raw, batch)`. Callers use **`build_input(scene)`**: it first calls
`prepare_scene`, then `_build_input`. Both serial batching and CPU workers use this
same entry point.

The default `prepare_scene` validates `requirements`, cuts public fields at the
current row and filters opaque `model_data` through `slice_model_data`. That filter
drops payloads unless the adapter explicitly opts into keeping permitted data.
A concrete adapter can override `prepare_scene` for a documented recorded-signal or
validated-cache policy. It must exclude future ego/object targets and must not mutate
the original Scene. Evaluators retain the original Scene for reference scoring.

```python
# CPU worker: observation selection and input validation happen here.
prepared = adapter.build_input(scene)
batch = adapter.collate_inputs(prepared_inputs)
# Execution worker: inference and decoded-output checks.
plans = driver.predict_batch(batch)  # list[PlanningOutput]
```

`predict_batch` cannot reconstruct Scene coverage or an independent batch count.
Scene entry points check that one plan is returned for each input Scene.
Decoded objects are retained without copying, so their identity is preserved in
open-loop evidence. Callers must not mutate borrowed outputs during evaluation.

`validate_output` checks public planning types. Concrete adapters can additionally
check their own output format, including their trajectory grid and any resampling.
There is no default trajectory grid imposed by the generic ModelDriver. Evaluators decide
whether a supplied trajectory has the time coverage/alignment needed by their metric.

## Input requirements and T4 configuration

`t4scene.requirements.SceneRequirements` describes required Scene fields and
minimum history/future row counts, excluding the current row. It has no Source-specific reader
settings or output sampling. `adapter.requirements` declares input coverage;
`ModelDriver.requirements` is the adapter's declaration.
`fields` must be present; `optional_fields` are loaded when available and may be
`None`. Selective readers use `requested_fields`, the union of both sets.
Implementations check their own
required ego components, masks and timing after this block-level check.

The devkit carries no `model_data` of its own, and its windows and observations
carry none: model data in a Scene belongs to the model that wrote it, and an adapter
that reads it must opt in through `slice_model_data`. Sensor settings are the
model's too: a driver declares a `SensorRequest` (steps from the current row, `0`), which
a Source reads. An adapter checks sensor availability
and selects its own history window.

## Planning output

A planning output is a T4Scene
[`PlanningOutput`](https://github.com/tier4/T4Scene/blob/main/t4scene/proto/README.md#planning-trajectories)
(`t4scene.data.plan`). The devkit defines no planning-output type of its own.

`PlanningOutput.timestamp_ns` is the plan's origin: the Scene's anchor on the source clock,
not the inference completion. The Scene a plan was made from is named by its batch,
`PlanningOutputs.meta.scene_id` (a window's `scene_metadata.scene_id`, see [window
ids](scene-open-loop.md#window-ids)); the devkit looks a plan up by `(scene_id, timestamp_ns)`.
Scene calls reject a newly generated plan whose `timestamp_ns` is not its Scene's anchor.
Adapters for prepared batches must carry the key in their conversion context
(`data.window_id.plan_key(scene)`), outside float32 feature collation.
Such keys are conversion context and must be excluded from model inputs by `run`.

`PlanningOutput.poses` is `[K,N,3]` in the vehicle axes of the anchor's ego pose, with
pose `n` at `timestamp_ns + (n + 1) * interval_ns`. Candidate 0 is the plan to
execute or score; `resample_plan(plan, count, interval_ns)` puts it on another grid
and `data.t4.plan_files.batch_plans` builds a model's poses into `PlanningOutputs`, one per
window Scene. A cached plan keeps its original anchor and therefore its original coordinate origin.
A driver that reuses it must retain the original anchor transform;
reusing the latest ego pose would move the old trajectory.

Turn predictions use `turn_indicator`. Recordings preserve the optional
`longitudinal_velocity_mps`, `acceleration_mps2` and `front_wheel_angle_rad`
arrays with shape `[K,N]`.
[`ControlOutputs`](https://github.com/tier4/T4Scene/blob/main/t4scene/proto/README.md#control-targets)
stores controller commands at their own timestamps.
Model-private values such as logits and prior trajectories stay with the model integration.

## Optional policy sessions

```python
from e2e_devkit.drivers.contract import SessionDriver

driver = SessionDriver(planner, adapter)
session = driver.start_session("episode")
plan = driver.drive(scene, session_id="episode")
driver.close_session("episode")
```

`SessionDriver` extends `ModelDriver` and requires an explicit planning adapter.
A named session owns `state` and a completed-call `tick` counter.
The caller supplies assembled Scene windows; the Driver does not accumulate them.
Use one Driver per worker.

The Runner or serving bridge opens and closes sessions; SessionDriver owns the
corresponding policy state. It does not advance a simulator or record an entire
rollout. Hooks receive DriverSession, but no state is automatically injected into
the Planner or adapter. The inherited `predict_batch` is a session-free prepared
execution path: it does not call lifecycle hooks or advance ticks. Use `drive` or
`drive_batch` with session IDs when lifecycle handling is needed.

Evaluation-specific orchestration belongs under `evaluation/`, separate from policy state.

`validate_session_scene`, `finish` and `on_tick` receive the complete caller-supplied
Scene, including recorded future rows and opaque `model_data`. The driver supplies the
available data; model visibility belongs to the adapter's observation policy.
For example, an adapter may explicitly consume recorded future traffic
lights while selecting historical ego/object inputs. Hooks that build model inputs
must use that adapter policy rather than reading unrestricted Scene fields directly.
`finish` postprocesses the plan. The final plan's anchor is checked against the Scene tick even
for planning-only calls: an absent anchor is filled from the Scene and a future
anchor is rejected. A cached older plan keeps its original time and coordinates;
the strategy must retain and use its original anchor transform.
All final plans are checked before any `on_tick` runs. Update session
state only in non-failing `on_tick` hooks; arbitrary model/hook side effects are not
rolled back. Temporary sessions are all offered cleanup even if one cleanup fails.
An inference failure remains primary if cleanup also fails.

## PyTorch implementation helper

`Planner` and `TorchPlanner` live in `drivers/contract.py` with the rest of the driver contract. Torch is a core dependency.
Subclass `TorchPlanner` with `load_model()` and `run(model, batch)`; optionally override
`prepare_batch` for device placement or model-specific sampling noise. Loading is lazy,
and `run` executes under `torch.inference_mode`. Model weights and runtime cleanup
remain model/caller-owned. Closing a rollout session only invokes its lifecycle hook.

Batches may carry adapter-owned output-conversion context alongside features. `run`
must select the keys consumed by its model. For example, filter an adapter's exact
anchor timestamps before forwarding a feature mapping:

```python
def run(self, model, batch):
    features = {key: value for key, value in batch.items() if key != "planning_timestamp_ns"}
    return model(**features)
```

The adapter still receives the original batch in `convert_output`. Model-specific
planners may select a smaller set of feature keys, as required by their model.

## Store and replay plans

Because a planning output is a T4Scene `PlanningOutput`, any tool that writes them can be
scored here. T4Scene defines one `PlanningOutputs` batch per Scene, so a stored plan set is a
directory with one serialized batch per window Scene; the file names do not matter, and the
reader takes every `*.pb`. `e2e_devkit.data.t4.plan_files` writes it, and
`e2e_devkit.drivers.stored_plans` replays it:

- `write_ego_plans(directory, batches)` writes `<sha256 of the scene id>.pb` per batch into a
  new directory, refusing an existing one and a Scene named twice, and
  `read_ego_plans(directory)` reads them back. A batch's `meta` names the Scene and, as
  `OutputProducer(name, revision)`, the planner.
- `EgoPlansDriver` returns stored plans for the Scenes they were made from, so
  the open-loop tools score a planner without running it:

```yaml
driver:
  factory: e2e_devkit.drivers.stored_plans:EgoPlansDriver.from_directory
  kwargs:
    path: /path/to/plans
```

A planner in another tool writes the same layout with the T4Scene SDK alone:

```python
import hashlib
from pathlib import Path
from t4scene import OutputProducer, PlanningOutput, PlanningOutputMetadata, PlanningOutputs

batch = PlanningOutputs(
    PlanningOutputMetadata(scene_id, OutputProducer("my-planner", "1.0")),
    [PlanningOutput(timestamp_ns=anchor_ns, interval_ns=100_000_000, poses=poses)],
)  # scene_id and anchor_ns are the window Scene's scene_metadata.scene_id and anchor time
Path("plans").mkdir()
# Named as write_ego_plans names it; the reader ignores names, but distinct ids must not collide.
name = hashlib.sha256(scene_id.encode()).hexdigest() + ".pb"
Path("plans", name).write_bytes(batch.to_proto().SerializeToString())
```

A Scene without a stored plan is an error. See the
[examples](../tests/data/t4/test_plan_files.py).

## Measure latency

`t4e2e measure-latency latency.yaml --output latency.json` times a Driver over a fixed span, so two
planners' numbers can be compared
([annotated example](examples/latency.yaml)).

- Scenes are read and decoded before timing starts; file IO and decoding are
  not on the vehicle.
- A planning `ModelDriver` is timed per decision in three spans: `inputs`
  (`adapter.build_input_batch`), `model` (`planner.plan_batch`) and `outputs`
  (`adapter.convert_output`), plus `total`. Any other Driver is one span, `drive`.
- Batch size 1, after `warmup` untimed calls. On CUDA every span is bounded by a
  device synchronisation.

The report gives each span's p50, p90, p99, maximum and mean in milliseconds,
with the device, the driver's inference identity and the devkit revision.

## Open-loop entry points

A Driver is scored by the [Scene open-loop tool](scene-open-loop.md), which owns the job's
configuration, `SceneBatchOpenLoopRunner` and the input requirements it reads from
`Driver.requirements`. A raw `Planner` accepts prepared batches and is not a Scene-level strategy.
