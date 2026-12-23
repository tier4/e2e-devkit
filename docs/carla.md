# CARLA closed loop

Run a Devkit [Driver](driver.md) against an external `autoware_carla_scenario`
(ACS) suite. ACS executes the scenario and advances CARLA. The Devkit
serves the Driver and reports scenario outcomes. In trajectory mode, ACS
tracks the Driver's plan. A configured controller can supply vehicle targets
instead.

Install the Devkit `carla` extra into the policy environment. Install ACS and
CARLA in a separate environment using the
[ACS quick start](https://autowarefoundation.github.io/autoware_carla_scenario/latest/quickstart/).
Install the ACS `map` extra to export the policy's map resource.
Use [ACS with CARLA protocol support](https://github.com/autowarefoundation/autoware_carla_scenario/pull/3265).
The `carla` extra installs [`carla-driver-interface>=2.11.0,<3`](https://pypi.org/project/carla-driver-interface/2.11.0/).
Both modes use `CarlaVehicleService.drive_carla`.
ACS sends a live T4Scene and reads the requested
decisions in one reply. The processes share the job's output directory for
the map resource ACS exports there.

```yaml
# carla-smoke.yaml
scenario_command: [/absolute/path/to/acs-venv/bin/scenario]
driver:
  factory: e2e_devkit.drivers.constant_velocity:constant_velocity_driver
cases:
  - id: town10-cut-in
    tags: ["scenario:cut_in", "town:10"]
    overrides:
      - scenario=cut_in/left
      - map=town10hd_opt
      - ego.spawn_lanelet_id=324
      - scenario.npc_lanelet_id=446
      - seed=0
```

```bash
t4e2e evaluate-carla carla-smoke.yaml --output-dir /absolute/path/to/results --device cpu
```

Each case is a concrete set of Hydra overrides. Optional `key:value` tags
let you group results by scenario or suite, even when a case ends before
ACS exports a Scene. Keep the case list fixed to
compare Drivers. To use a model, replace `driver.factory` and `driver.kwargs`,
and name the weights under `driver.identity.artifacts` to record their digest.
Set the scenario's map, goal, route, and live history to meet the Driver's
declared requirements. The job supplies the policy connection and starts the
cases one at a time. The policy receives structured T4Scene observations.
Camera and LiDAR requests are currently unsupported.

## Evaluate a planner (trajectory mode)

Omit `driver.controller` and `control_step_s` as in the smoke job above.
The Driver sends a `PlanningOutput` to ACS. Its built-in `TrajectoryFollower`
tracks the plan using the scenario's settings. Keep those settings fixed
when comparing planners.

## Evaluate a Driver with its controller (control mode)

Set `driver.controller` to run the controller in the **policy environment**.
The controller owns any conversion from T4Scene to its native input representation.
Its package supplies native dependencies and parameter files. The driver factory
passes `controller_factory` to `SessionDriver`, which creates one controller per attempt.
ACS schedules decisions and requests planning every 100 ms. The policy forwards
the decision flags and the live Scene to the Driver. Each controller tracks a `ControlReference`
containing the last `PlanningOutput` and its world pose through
`control(scene, reference)`. The returned `ControlOutput` uses the live Scene's
timestamp. When both decisions are due, ACS receives them in one reply.
When a standalone ACS client omits `decisions`, the policy plans on every
request and runs the configured controller on that same tick. Use a request
period that matches the controller, or send explicit flags for separate clocks.
The Devkit uses [T4Scene v1.1.0](https://github.com/tier4/T4Scene/releases/tag/v1.1.0).
The ACS environment must support the same Protobuf messages for the live Scene,
`PlanningOutput` and `ControlOutput`.

```yaml
control_step_s: 0.03
driver:
  factory: e2e_devkit.drivers.constant_velocity:constant_velocity_driver
  controller:
    factory: e2e_devkit.drivers.controllers.pure_pursuit:pure_pursuit_controller
    kwargs:
      lookahead_s: 1.0
      speed_gain: 1.0
```

The reference controller uses signed segment speed and proportional feedback.
Its steering law is shared with batched replay. Within 0.5 m of the target live
control requests zero steering, while replay holds its last applied curvature.
For the reference pure pursuit controller, set each case's
`driver.t4_scene_wheel_base_m` to the simulated vehicle's actual wheelbase.
The job uses the controller’s `period_ns`, defaulting to 50 ms (20 Hz) for
a controller that sets it to `None`. An explicit `control_step_s` must agree
with a fixed controller period.

The optional Meta Lockstep controller runs the Autoware component behind the
same factory. ACS schedules control independently of planning. For example,
the node receives the 100 ms plan on its first control tick at 120 ms with
the original timestamp and pose. It holds that reference until a new plan
arrives. At a shared tick the new plan is available before control runs.
Missing or stale commands fail the case. The driver never reuses a previous
command to fill a missed tick. Devkit itself requires no ROS installation.

## Timing and results

In control mode, the job uses one schedule across cases. The example above
runs control at about 33.3 Hz with a 10 ms simulation tick. The rolling Scene
retains a 10 Hz history and is anchored at each policy request. The default
warm-up covers the Driver's history requirements, including any controller
it hosts. Use `driver.warmup_s` and `driver.t4_scene_history_s` to extend them.

For an A/B comparison at different control rates, add these optional settings
at the top level of both control jobs. They keep the physics grid and run-up
fixed even when one controller runs every 30 ms and the other every 50 ms.

```yaml
simulation_step_s: 0.01
warmup_s: 0.30
```

Choose a positive physics step in whole microseconds that divides both the
100 ms planning period and the controller period. Choose a warm-up covering
the required history plus one control period, in whole physics ticks. Increase
the example warm-up for longer histories. Set warm-up either here or using the
existing per-case `driver.warmup_s` override. Omit both job settings to derive
the schedule automatically. Trajectory jobs continue to use ACS timing.

`run.json` records the output mode, planning and control periods, simulation
tick for completed control cases and controller identity. Each completed
control case also reports its warm-up in seconds.

## Recorded decisions

CARLA execution and Devkit scoring are separate jobs. ACS returns a scenario verdict
during execution. For Devkit metrics, export the drive once and run `t4e2e evaluate`
with each desired evaluator configuration. The shared recording writer indexes the
files ACS already produced. It does not serialize the drive a second time.

Set `t4scene.enabled=true` in a case to export its executed Scene. The job
defaults to one row per physics tick so a planning call between two 10 Hz
rows remains addressable. A coarser `t4scene.step_s` reduces storage and can
omit decision anchors. ACS keeps the original decision timestamps either way.
The current synchronous RPC pauses the world, so `planner_latency_ns` in
`run.json` is zero regardless of inference wall time.

Each case lists the available files under `recording` in `run.json`. Resolve
paths from the directory containing that file. If an execution error occurs
after ACS exports a single identifiable result, the index retains its files
and any captured planning inputs for diagnosis. Replay counts the attempt in
simulation health and skips drive and planning scores. A completed scenario
with a failing verdict remains eligible for scoring.

| Key | T4Scene message | When to expect it |
| --- | --- | --- |
| `scene` | `T4Scene` | Executed world, with the latest observed route and goal at each row |
| `map` | `MapResource` | With map export |
| `planning_outputs` | `PlanningOutputs` | One entry per new plan, including optional motion targets |
| `control_outputs` | `ControlOutputs` | Only for a Driver returning control targets |

Check `meta.scene_id` against `scene.scene_metadata.scene_id` and join by
`timestamp_ns`. A target held from warm-up can predate the first recorded row.
Replay skips warm-up decisions and marks plans beyond the last sampled row
unavailable while keeping earlier scores. A missing stream or history window
also counts as unavailable evidence. Keep the ACS verdict independent.
No human demonstration is assumed for synthetic scenarios.

### Rescore without a running simulator

With `t4scene.enabled=true`, ACS writes the Scene and decision files. The CARLA job registers their paths with `EvaluationRunWriter`, which publishes the [run index](evaluation-runs.md)
for independent scoring. For example, from the Devkit checkout run

```sh
t4e2e evaluate --run output/run.json \
  --config docs/examples/evaluators/road_user_contact.yaml --output-dir scores
```

To diagnose individual plans, set `record_planning_inputs: true` at the top
level of the CARLA job and enable T4Scene export for every case. This writes
the exact reanchored observation before each planning call, with shared maps.
It costs additional disk IO. Control-only ticks do not duplicate observations.
Only the last attempt is indexed on a retry. If ACS returns a verdict but fails
to export the drive, you can still inspect these observations. The scorer matches plans by the
original simulation timestamp and excludes held decisions from before the drive.
Without snapshots, metrics requiring a planning observation report unavailable.

## Turn indicators

The Driver sends the planner's turn intent in `PlanningOutput.turn_indicator`.
An explicit CDI light command takes priority for its tick. With neither a
new intent nor an explicit command, ACS keeps the previous lights. Reusing a
plan for control does not replay its turn indication.

## Execution health

`run.json` distinguishes ACS scenario failures from incomplete or errored
executions. The command exits 0 when all cases pass, 1 when a scenario fails,
and 2 for an input or execution error. Each case retains `scenario.log`, the
original ACS outputs, and its normalized result.

The runner publishes `run.json` after all cases finish, before closing the Driver.
If a Driver's final export fails, the command exits 2 and the recorded cases
remain available for replay. Interrupting the suite before it finishes leaves
the completed case files on disk without publishing a partial run.

Each configured case contributes its final outcome once, including cases with
no Scene. Internal ACS retries do not add attempts to the denominator.
Score execution reliability independently of the scenario verdict.

```sh
t4e2e evaluate --run output/run.json \
  --config docs/examples/evaluators/simulation_health.yaml --output-dir health
```

Both `passed` and `failed` are completed executions. For `error`, see
`simulation_context.error_code` and `error_message`. The code distinguishes
the ACS process timeout (`timeout`), an ACS infrastructure verdict
(`infrastructure`) and other errors (the exception type). An ACS scenario
timeout with a valid driving verdict remains a completed scenario.

`timeout_s` bounds the external ACS process. Driver inference runs in the policy
process and shutdown waits for an in-flight call. If a model can hang, set a
separate wall-clock limit for the whole evaluation job.
