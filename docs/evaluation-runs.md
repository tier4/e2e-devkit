# Score a saved run

Run inference once and change metrics later. Open-loop jobs can score predictions in
memory and optionally export them. External simulators and log converters can publish
the same recording for a separate scoring job.

```mermaid
flowchart TB
  subgraph jobs["1 · Choose how to run"]
    Live["Open-loop job<br/>Read windows and run the Driver"]
    Batch["Batched closed-loop job"]
    Replay["t4e2e evaluate<br/>Read a saved run"]
    Python["Python API<br/>Supply EvaluationCase objects"]
    Compare["evaluate-executed-scenes<br/>Align several models to one reference"]
    External["External simulator"]
    Bags["store-executed-scenes<br/>Convert ROS bags once"]
  end
  subgraph scoring["2 · Score the evidence"]
    Runner["EvaluationRunner"]
    Single["Evaluator<br/>One planning decision"]
    Sequence["EpisodeEvaluator<br/>Related plans, drives or simulation attempts"]
    Runner --> Single
    Runner --> Sequence
  end
  Live -->|score_batch| Runner
  Batch -->|score_batch| Runner
  Batch -. optional export .-> Files
  Replay -->|evaluate| Runner
  Compare -->|score_batch| Runner
  Python -->|score or evaluate| Runner
  Live -. optional export .-> Files["run.json and case evidence"]
  External -->|export| Files
  Bags -->|evaluation/run.json| Files
  Bags -->|index.json per model| Compare
  Files --> Replay
  style jobs fill:#e3f2fd
  style scoring fill:#d4edda
  style Files fill:#fff2cc
```

## Choose how to consume scores

| EvaluationRunner method | Input | Result |
| --- | --- | --- |
| `score(cases)` | An iterable of `EvaluationCase`, including an `EvaluationRunReader` | An ordered stream of `EvaluationResult` with raw metrics, diagnostics and errors |
| `aggregate(results)` | The observations you choose to pool | One reduction per evaluator, using its own weights and denominator |
| `evaluate(cases)` | The same cases as `score` | A JSON-compatible `EvaluationReport` with `cases`, `summary` and `scoring_identity` |
| `score_batch(items)` | Prepared triples of case ID, metric names and an `EvaluatorInput` or `EpisodeEvaluatorInput` | One `EvaluationResult` per input in order |

Use `evaluate` for the default report. For a custom report, read `score` once and
choose which observations to group. For example, a job can compare simulator
completion rates with the same health evaluator.

```python
from collections import defaultdict
from pathlib import Path

from e2e_devkit.evaluation.recording import EvaluationRunReader
from e2e_devkit.evaluation.runner import EvaluationRunner

runner = EvaluationRunner({"health": {"type": "simulation_health"}})
reader = EvaluationRunReader(Path("run.json"))
by_simulator = defaultdict(list)
for result in runner.score(reader.attempts()):
    if "health" in result.evaluators:
        simulator = result.logs["simulation_context"]["simulator"]
        by_simulator[simulator].append(result)

rates = {name: runner.aggregate(rows)["health"] for name, rows in by_simulator.items()}
```

A case can yield a drive result, tagged judgements and multiple planning
decisions with the same `case_id`. Check `logs` for the case `status`, the
decision's `timestamp_ns` or judgement's `label`, and optional `case_tags`,
`scene_metadata` and `simulation_context`. Coverage-only rows identify missing evidence in
`unavailable` or intentional exclusions in `not_applicable`, keyed by evaluator.
Count unique cases when computing a case-level rate.

For a single group, `runner.aggregate(runner.score(reader))` avoids building
a report. Raw results retain diagnostic arrays. A streaming consumer can
release each row after use. The default report drops diagnostics unused by
the reducer after processing each observation. Custom reducers receive their
full evidence.

### Where reporting policy lives

Each job chooses groups, coverage counts and pass rules. The default report
uses `score` and `aggregate`. The optional `aggregate_groups` function in
`evaluation.evaluators.aggregation` applies the same reductions to groups
provided by a job. Pool observations across ranks before computing means.

Call `score_batch` when the job already owns the inference loop or has joined
several models to the same episode. Live batches validate predictions even
when recording with no metrics. Replay uses the same batch scorer and relies
on output validation by `EvaluationCase`.

Set `tag_groups: [vehicle, event]` in the open-loop or replay config to see the same per-tag
reductions and class-balanced means. In Python use
`runner.evaluate(reader, tag_groups=["vehicle", "event"])`. Replay returns `groups` (including `all`)
and `balanced` alongside `summary`.

The producer can set `EvaluationCase.tags` from the scenario or suite before execution.
The report combines these labels with tags from the reference Scene when present,
otherwise from the executed Scene. Each distinct label counts once per observation.
For example, a timeout tagged `scenario:cut_in` counts toward that scenario's
completion rate even if no Scene was recorded. A case with neither a Scene nor
case tags contributes only to `all`. The `vehicle` group uses the Scene's `vehicle_id`.
Case tags affect reporting only. Tagged judges still use the reference Scene.

Open-loop jobs and ROS bag conversion preserve known source tags on failed reads
or conversions. Successful recordings keep the source tags on the Scene.
Only metrics that use the standard arithmetic mean contribute to `balanced`.
[Open-loop report semantics](scene-open-loop.md) also apply to validation jobs.

### What crosses a batch boundary?

- One runner serves one live planning stream. Each sequence metric keeps a bounded
  history of validated Scenes and plans. For example, an EPDMS metric configured
  for 100 ms looks for the nearest predecessor 100 ms earlier within 20 ms in
  the same recording. A new or unknown recording clears that history.
- Each `score` or `evaluate` call has independent history. An intervening replay never
  changes the live stream. An executed drive cannot seed a later reference window.
- A prepared closed-loop episode already carries its execution context. The
  comparison job joins each model to the same reference and submits the models
  together. The order of those models has no temporal meaning.

Choose metrics that the recording can support.

- **Open-loop windows** can supply the recorded future for displacement error or
  EPDMS. A window alone cannot establish contacts during a simulated drive.
- **Executed drives** with original planner inputs and predictions can combine
  `departure` per decision with `road_user_contact` per drive. The executed
  future cannot supply ground truth for `prediction_error`.

The offline CLI writes partial results and exits with code 1 when a requested
metric is unavailable. The live open-loop job rejects drive metrics up front.

## Record and rescore a batched closed-loop job

The job sends one in-memory batch to `EvaluationRunner.score_batch`. The
`batched_replay` evaluator computes segment metrics. Pass rules, per-group pooling,
traces and the job manifest (`run.json`) stay with the job.

Choose a top-level `recording` mode in the [job config](examples/closed_loop.yaml).
Both recording modes write a self-contained `recording/run.json` across ranks.
Choose a fresh output directory.

| Mode | What can be evaluated later |
| --- | --- |
| `none` (default) | Live scoring only. No evaluation files are captured. |
| `facts` | Replay metrics, failed attempts and perception-mode groups. |
| `full` | Everything in `facts`, plus episode and planning metrics with compatible inputs. |

Full capture stores the original reference range, an executed Scene, the actual
observation windows at replan times and the original PlanningOutputs. It can
increase memory usage and storage substantially, especially with camera or
LiDAR inputs. A route ending at reset has no execution or plans.

The execution contains one row per observed simulation tick. The object positions
served at that tick are stamped on the simulation grid, even when replay repeats
or skips source frames. Planning snapshots preserve the measurement ages and
sensor perturbations seen by the driver. The terminal state after the last tick
has no observation and remains in the numeric facts. An acceleration across a
teleport is unknown. The source range stays on its original clock and cannot
supply a time-aligned open-loop future for every decision. With a configured controller, `simulator.control_mode: step` saves every issued
`ControlOutput` on the control clock during full capture. Fused replay omits the stream
because a simulation step may contain multiple controller ticks.

```sh
t4e2e evaluate-closed-loop closed_loop.yaml --output-dir execution
t4e2e evaluate --run execution/recording/run.json \
  --config docs/examples/evaluators/batched_replay.yaml --output-dir scores
```

The replay evaluator reports per-route scalars and their macro means. Its
`segment` diagnostics contain the nested job metrics. Enable `clearance_digests`
for the sketches used in weighted percentile pooling. A failed rollout has
no segment. Include `simulation_health` to count all attempts.

Version 1 of the `batched_replay` facts stores the simulation step in seconds
(`dt_s`), the per-route `perception_mode` (`replayer` or `reproducer`), the served route
and motion tensors, and precomputed event masks.
A contact count measures ticks with first contacts and includes obstacles.
These facts support rescoring and regrouping the recorded events. Use `full` for a fresh
geometry calculation, for example with `road_user_contact`. That evaluator counts
distinct road users and needs complete annotation coverage and a resolved map.

## Record and rescore an open-loop job

Set `recording` in a [Scene open-loop config](examples/scene_open_loop.yaml).
The default `none` keeps the in-memory workflow. Use `evaluators: {}` with recording
enabled to run inference only. Supplying evaluators scores the same windows immediately.

| Mode | What must still be available at replay |
| --- | --- |
| `reference` | The original `input.data_list` and its datasets. The reader verifies their snapshot and reloads the selected row. |
| `portable` | The recording directory. It includes the loaded reference windows, shared map resources and predictions. |

```sh
t4e2e evaluate-scene-open-loop model.yaml --output-dir execution
t4e2e evaluate --run execution/rank-0/recording/run.json \
  --config metrics.yaml --output-dir scores
```

Use a fresh output directory after recording, even when the next job disables
recording. This keeps each report with the predictions it describes. Each rank
writes its own run. The replay command scores one run.
A config for windows with a four-second recorded future might contain

```yaml
evaluators:
  displacement:
    type: prediction_error
    horizon_s: 4.0
  departure:
    type: departure
    horizon_s: 4.0
    device: cpu
```

### Reproduce the original coverage

When a case policy selects a subset of the configured planning metrics, the job
writes the other names in the case's optional `excluded_evaluators` list. For
example, a case that excludes `comfort` contributes no comfort score. The next
anchor can still use that case's plan as history. Replay marks that exclusion
as `not_applicable` and does not need the producer's policy code.

Keep evaluator names stable for an exact comparison. A new name is eligible
wherever the required evidence exists. Reusing an old name inherits its exclusions.
An inference-only job with `evaluators: {}` has no configured metrics to exclude.
Older files without the field cannot recover a past selection. An invalid list
disables planning scores for that case. Drive and simulator metrics remain available.

The optional `span_s` preserves the judgement horizon in positive, finite seconds.
Keep windows chronological within a recording for proposal scoring.
Use `scoring_batch_size` to bound the number of plans per call (default 128).

## Submit a drive from Python

```python
from e2e_devkit.evaluation.recording import (
    EvaluationCase,
    EvaluationRunReader,
    EvaluationRunWriter,
)
from e2e_devkit.evaluation.runner import EvaluationRunner

case = EvaluationCase(case_id="drive", executed_scene=scene)
runner = EvaluationRunner({"contacts": {"type": "road_user_contact", "device": "cpu"}})
scores = runner.evaluate([case])

writer = EvaluationRunWriter(directory)
writer.append(case)
index = writer.finish()
reader = EvaluationRunReader(index)
replayed = runner.evaluate(reader)
```

`EvaluationRunWriter.append` writes each case as it arrives. `finish()` publishes
`run.json` last and returns its path. Pass the same reader to another runner to
change metrics. Each traversal opens the case files again. A list of cases also
supports repeated scoring. A generator supplied by a caller is single-use.

The runner snapshots its evaluator settings at construction. An `EvaluationCase` validates and borrows its inputs. Keep Scenes
and output arrays read-only after constructing the case. An invalid stream is
reported in `case.errors` and excluded from scoring. A rejected `recording` leaves
independent simulator metadata available for health scoring. A rejected
`scene.map` excludes that map while preserving the executed trajectory.
Observation errors use the original indices, for example `observations[2].map`.
A malformed prediction in an open-loop job affects only its own window.

For CLI replay use [the contact config](examples/evaluators/road_user_contact.yaml).
The metric counts each tracked road user's first contact using box and cylinder
footprints. It excludes polygon annotations, so a zero count cannot rule out
contact with a road user represented only by a polygon. It also excludes untracked
objects, static walls and events between samples. The metric requires resolved
map geometry, ego motion and observed annotations throughout the execution.

## Evaluate simulator reliability

Submit one case per attempted scenario, including crashes before the first Scene.
The case status records the outcome. A simulator can complete a scenario with
a failing driving verdict. Use [simulation_health](examples/evaluators/simulation_health.yaml)
to measure execution reliability separately.

```python
from e2e_devkit.evaluation.base.episode_evaluator import SimulationContext

attempt = EvaluationCase(
    case_id="scenario-42",
    tags=("suite:nightly", "scenario:cut_in"),
    status="error",
    simulation_context=SimulationContext(
        simulator="carla", error_code="timeout", error_message="No response"
    ),
)
runner = EvaluationRunner({"health": {"type": "simulation_health"}})
report = runner.evaluate([attempt], tag_groups=["scenario"])
health = report["groups"]["scenario:cut_in"]["health"]
```

| Case status | Health verdict | Counts as completed |
| --- | --- | --- |
| `completed`, `passed`, `failed` | Pass | Yes |
| `error` | Fail | No |

For health-only reports without tag groups, `evaluate(reader)` automatically
reads only `run.json`. Grouping with `evaluate(reader, tag_groups=...)` loads
Scenes to include their tags. To group solely by producer labels without loading files,
use `evaluate(reader.attempts(), tag_groups=["scenario"])`. The same index-only
iterator works with `score` for custom reporting.

Only attempts with a simulation context and a valid status enter the denominator.
An optional `simulator` setting selects one producer. Attempts from a different
simulator count as `not_applicable`. Missing context or required facts count as
`unavailable`. Invalid statuses and contradictory error fields cause scoring
errors. `aggregate.completion_rate` is completed / attempted. `aggregate.errors`
counts execution failures, grouped by code in `error_codes` (`unspecified` when
absent). The outer `errors` count measures evaluator errors. A simulator error
alone does not make the scoring command fail. Metrics that need a missing drive
remain unavailable.

## Exchange format

The following example represents a drive with optional decisions. All paths are
relative to the directory containing `run.json` unless absolute. Use trusted inputs.

```json
{
  "format_version": 1,
  "cases": [
    {
      "id": "drive",
      "tags": ["suite:nightly", "scenario:cut_in"],
      "status": "failed",
      "simulation_context": {
        "simulator": "example",
        "termination_reason": "scenario_end",
        "facts_version": 1,
        "facts": {"repeat_steps": 2}
      },
      "recording": {
        "scene": "executed.pb",
        "map": "map.pb",
        "planning_outputs": "plans.pb",
        "control_outputs": "commands.pb",
        "observations": [{"scene": "input-1.pb", "map": "map.pb"}]
      }
    }
  ]
}
```

Each optional `cases[].tags` array holds `key:value` strings in T4Scene tag format.
External producers can pass the same field to `EvaluationRunWriter.append_recording`.
Invalid tags in an external index produce a case error and leave other evidence usable.

The optional per-case `simulation_context` contains a required `simulator` name,
optional `termination_reason`, `error_code` and `error_message`, and producer-defined
facts. Keep small JSON values in `facts`. For top-level numeric or boolean arrays,
the writer stores one NPZ file and puts its relative path in `simulation_context.arrays`.
Use identifier names for arrays, excluding `file` and `allow_pickle`. No pickle is used. Keys must be unique across JSON and NPZ. The simulator defines
each field's shape, units and time base under `facts_version` (default 1).
A simulator-specific EpisodeEvaluator declares its simulator, version and
`required_facts` through `SimulationContextRequirements`. In memory it borrows
the original arrays or tensors. Replayed arrays are NumPy arrays. The report
includes only context metadata, leaving the facts in the recording.

| Field inside `recording` | Meaning |
| --- | --- |
| `scene`, `map` | Executed T4Scene protobuf and the MapResource matching its digest. Omit the companion for an unresolved map reference or a Scene without a map. Metrics requiring geometry need the companion. |
| `reference` | A separate object with `scene` and optional `map`. Use a recorded reference window alone for open-loop scoring. With a drive, use a matching tagged reference for the existing episode joins. |
| `source_index` | Alternative to an embedded reference. The zero-based row in `source.data_list` (open-loop windows) or `source.scene_source` (ROS execution references), checked against `source.identity`. |
| `planning_outputs` | One SDK PlanningOutputs batch. Its Scene ID matches the execution when present, otherwise the reference window. |
| `control_outputs` | Optional SDK ControlOutputs on their own clock, with the same Scene identity. Validated and retained for command metrics. |
| `observations` | Original planning inputs matched by Scene ID and timestamp. Recording IDs must agree when both are present. Required for observation-dependent drive diagnostics. |

A case can use either `reference` or `source_index`. If both are present, the
reader discards both references and reports an error. If the source is missing
or its snapshot has changed, the reader reports `errors.source_index` only on
cases that use it. The CLI still writes `metrics.json` and exits with code 1.
Drive-only metrics can score the execution even on an affected case.

Case IDs are unique. Each output stream has strictly increasing nanosecond timestamps.
Keep a held plan from warmup for context. Only decisions within the execution are
scored. A plan after the last sampled row is marked unavailable individually. Never duplicate a plan to fill control ticks. An open-loop window holds one
prediction at its current timestamp. For an external producer, use the T4Scene SDK
to encode the messages or pass the SDK objects to the writer above.

## Choose metrics by evidence

| Evidence | Evaluators |
| --- | --- |
| Original observation and plan | `departure`, `yield_progress`, `simple_turn`, `lane_follow`, `stop_line` |
| Plan with a known signal and a configured expectation | `turn_indicator` |
| Reference window with future traffic participants | `object_avoidance` |
| Recorded ego future at the decision anchor | `arrival`, `stop_overshoot`, `lane_change`, `prediction_error`, `trajectory_hit`, `proposal_score` |
| Tagged reference and aligned drive | `margin`, `lane_goal` (with margin), `yield_crossing`, `lead_departure` |
| Executed drive alone | `road_user_contact` |

Each evaluator additionally validates its own required fields and coverage. A reference
for a closed-loop episode does not automatically provide a counterfactual future at
every replanning pose. The recorded driver's future is never inferred from a simulated
path. An execution sampled at physics ticks also cannot establish the observation
grid, coordinates or route visible to the planner. Keep the original inputs to run
planning diagnostics on such a drive. See [episode labels](closed-loop-scenes.md).

[`store-executed-scenes`](closed-loop-scenes.md) converts ROS bags once and
publishes both a Dataset index and `evaluation/run.json`. Pass that run to
`t4e2e evaluate` to score one execution set. Keep the original reference source
and the exported Dataset together with the run.

For multi-model comparisons, [`evaluate-executed-scenes`](closed-loop-scenes.md)
scores tagged episodes with `score_batch`. The comparison report keeps the
joint scene verdict, model names, track aliases and dropped observations. Pair `lane_goal` with `margin`. Use `t4e2e evaluate` to score a saved run
with plan or drive metrics such as `road_user_contact`.

## Read metrics.json

`cases` keeps the original status, evidence errors and results by configured name.
A failed drive can have valid scores. A false verdict is a score. An unavailable
metric or error is excluded from its aggregate. The summary counts scored results,
errors and unavailable entries per evaluator. They can be planning decisions, tagged
cases or drives. Missing evidence for a whole case produces one unavailable entry.
Tagged judges use the reference labels to determine applicability before checking
the execution. A vehicle yield needs only yield_crossing, while a lane change, an
avoidance or a pull-out (easy or normal) needs margin and a lane goal. A hard lane
change has no rule yet. Judges outside the selected set count as `not_applicable`,
even when the execution is missing.
A missing reference or a reference without labels leaves applicability unknown
and counts as `unavailable`. A missing lead departure time affects only the
lead departure judge. Other labels on the same Scene can still contribute scores.
Missing evidence or a scoring error still causes exit code 1. The CLI also exits
with 1 if the entire run produces zero scores. Unmeasured numeric components are
written as JSON `null`.
The report identifies the evaluator configuration and code, and hashes the run index.
The index digest alone does not authenticate the files it names.
