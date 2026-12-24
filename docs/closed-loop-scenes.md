# Closed-loop Scenes from a simulator

A simulator replays recorded drives with a model in the loop and writes one
rosbag2 recording per drive. Convert each model's recordings once, then score
one model or compare several on the same recorded Scenes.

```text
recorded Scenes + simulator runs ─► store-executed-scenes
    ├─ evaluation/run.json ─► evaluate ─► metrics.json
    └─ index.json per model ─► evaluate-executed-scenes ─► closed-loop-report
                                                          └─ report.json, summary.md
```

These commands read Scene indexes (`t4_scene_dataset.v6`). When comparing models,
process the baseline with the same writer and reader as the candidates: native object
conversion, including the cylinder dimensions used to build a footprint, can change
distances and verdicts.

## 1. Store the runs as executed Scenes

In a ROS 2 environment with the Autoware messages:

```bash
t4e2e store-executed-scenes --recorded recorded/index.json --runs runs.json \
  --output-dir executed-a/
```

`runs.json` maps each recorded Scene ID to its run:

```json
{"scene-1": {"bag": "runs/scene-1/scenario", "clock_offset_ns": 0,
             "junit": "runs/scene-1/result.junit.xml"}}
```

`clock_offset_ns` is the run's clock minus the recorded Scene's clock. Each
run keeps its recorded Scene's rows, identity, ego shape and map, and its JUnit
report's verdict as a `simulator_result` tag (`error` when the report does not
parse or does not hold one test case; the run's notes say why). Runs convert in
parallel worker processes; a run that cannot be stored (rosbag2 cannot open it,
its odometry starts after the first row or has a gap over `--max-gap-s`, default
0.5 s, it has no tracked objects, or any other error) is listed in
`report.json` with the reason, and the other runs are still stored. A worker
that dies (out of memory, for one) refuses every run not finished by then; lower
`--workers` and store those again. A run that ended before its recorded Scene's
last row is listed in `report.json` with `"truncated": true`. Its `rows` and
`recorded_rows` count the whole Scene, history context included, while every
row in the judges' results (ticks, `window_rows`, and the margin diagnostics'
`recorded_rows` and `executed_rows`) counts from the case's `start_row`
(step 2). The margin and lead-departure results record whether a run covers the window
(`executed_rows` and `window_rows`); for a yield Scene, a run covers it when its
`rows` minus `start_row` reach the scenario's `window_rows`.
The run's Scene is built by the [T4Scene ROS 2 generator](https://github.com/tier4/T4Scene/tree/main/ros2/t4scene_generation) over the
recording's Autoware topics (odometry for the ego pose, acceleration, steering,
turn indicators, tracked objects, traffic signals), on the rows of the recorded
Scene and with the simulator's clock shifted by `clock_offset_ns`; the command
runs in a ROS environment with `rosbag2_py` and `t4scene_generation`. Object and
signal batch times off their row become unknown.

## 2. Judge the runs

### Score one model

```bash
t4e2e evaluate --run executed-a/evaluation/run.json \
  --config docs/examples/executed_scenes.yaml --output-dir scores/
```

`evaluation/run.json` links to the executed Scenes and maps already written
under `executed-a/`. It identifies each reference by its position in
`--recorded` and checks the source snapshot when scoring. Keep the original
dataset and any selection file available and unchanged. Each requested Scene ID
must identify exactly one reference window.

Without a JUnit report, `completed` means the conversion succeeded. Only a
valid JUnit verdict supplies simulator status to `simulation_health`. It counts
conversion errors and missing or unreadable verdicts as unavailable. See
`executed-a/report.json` for conversion details and
[Score a saved run](evaluation-runs.md) for other evaluator configurations.

### Compare models

Use this command to compare several executions of the same tagged references.
Both paths share tag selection, reference preparation and batch scoring in
`EvaluationRunner`. The comparison job loads each model's Scene once per
reference, requests the fields needed by the selected judges and checks route
consistency. It combines the margin and lane-goal verdicts of every lane change, avoidance
and pull-out (in a normal case a lane goal the scene gives nothing to judge leaves margin's;
one whose run ended before its window counts).

```bash
t4e2e evaluate-executed-scenes --recorded recorded/index.json \
  --execution a=executed-a/index.json --execution b=executed-b/index.json \
  --evaluators evaluators.yaml --output-dir results/
```

`evaluators.yaml` is the usual `evaluators` mapping
([`docs/examples/executed_scenes.yaml`](examples/executed_scenes.yaml)) with at most
one `margin`, `yield_crossing`, `lead_departure` and `lane_goal` evaluator; an evaluator
that judges no episodes is refused. The recorded Scenes' case
tags choose each Scene's judges and cases: lane changes, avoidances and pull-outs go to
the margin evaluator and the lane goal,
pedestrian and vehicle yields to the yield evaluator, departures behind a lead vehicle to
the lead-departure evaluator; a Scene whose evaluator is not in
the file is left out, and a lane change, avoidance or pull-out is refused when the file has
`margin` but no `lane_goal`. The tags are `label:<kind>` (`lane_change`, `object_avoidance`, `pull_out`,
`pedestrian_yield`, `vehicle_yield`, `departure_with_lead_vehicle`), `difficulty:<kind>=<level>`,
`episode_start_ns:`, `episode_end_ns:`, `ignored_track_id:`, `trailing_vehicle:true` and
`lead_departure_ns:` (when the lead vehicle set off). A label is judged only with its difficulty level, easy or
normal (hard has no rule yet, so it is left unjudged). The job validates each
selected label separately. A missing departure time, for example, cannot discard
a valid lane-change verdict. An execution that lacks a Scene has no run of it.

A recorded Scene may start before its episode, with the history context a
model reads at its first decision (3.6 s of context is 36 rows at 0.1 s). Each case's
`start_row` is the Scene's row at the episode start (within one row interval after
it); the judges start the window there and skip the rows before it, in the recording
and in every run. A run therefore covers those rows too: a simulator that replays
the recorded ego before the model takes over records them. The window ends before the
first row at or after the episode end (`window_rows` counts the rows from `start_row`
up to it). A Scene the case policy or a join refuses (it has no row at its episode
start, its last row is more than one row interval before its episode end, an easy
avoidance is tagged with a trailing vehicle, a lane change, avoidance or pull-out has no
route on its first row or no `lane_goal` evaluator in the file, a departure behind a lead
vehicle has no
`lead_departure_ns` tag, no room around it or an `ignored_track_id` tag no other judged
case reads, a run does not match its recording) is
listed in `refused` with every reason (a list per Scene; its other cases are still judged), and the command exits 1 after writing the rest.

`results_<rank>.json` lists every judged case: its Scene, label, level, judge, the
recording's track aliases and, per model, `passed` (`true`, `false`, or `null` without
a verdict; for a lane change, an avoidance or a pull-out, its margin and lane goal together) with the evaluator's `result`.
`--rank` and `--world-size` split the recorded Scenes between processes, each writing
its own `results_<rank>.json`. Each file is a rank record
(`common.launch.write_rank_record`): its run is the recorded and executed datasets as the rank
opened them (`SceneSource.snapshot`; a dataset republished between ranks is another run,
and a Scene file changed while a rank judges stops that rank) and the judges' settings, it names the devkit that judged it, and it carries the judges'
`scoring_identity`. `--device` sets the torch device of every evaluator in the file that
takes one (default: each one's own, `auto`); lead_departure takes none and stays on the CPU.
Each case also carries the evaluator's own outputs: the
[margin](margin-scene-evaluation.md#stored-scene-invocation),
[yield](yield-scene-evaluation.md#stored-scene-invocation) and
[lead-departure](lead-departure-scene-evaluation.md#results) pages list them.

## 3. Report

```bash
t4e2e closed-loop-report --results-dir results/ \
  --execution a=executed-a/index.json --execution b=executed-b/index.json --output-dir report/
```

The report reads `results_<rank>.json` of every rank in `--results-dir`, as many as rank 0
says ran. A missing rank, or ranks of different runs or devkits, stop it. `report.json` states
the judges' `scoring_identity` beside every run.
The supplied model names and the presence of each judged Scene must agree with
the rank results. When the results include execution snapshots, the report also
checks the dataset index and Scene file metadata before using simulator verdicts.

A run passes when its judge passed it and the simulator did not fail it
(`failure` or `error`, an unreadable report included). A judged case without a
verdict (the model did not run the Scene, or the judge gave none: `null`, for one when
the run ended before the lane goal or the set-off was decided) is "not judged" and does
not pass. A normal case's lane goal that the scene gives nothing to judge (no blocking
vehicle, say) leaves margin's verdict.
`summary.md` counts runs per model, label and level. A results file of another shape
stops the command with its path.

`--margin-chart margins.png` also draws the margin cases: one row per case and one dot per model
at the run's smallest distance above the line of a road user that counted (the smallest
`distance_m - line_m` of margin's `road_users` records), against a rule at the line. A run its
judge failed is a diamond with a dark halo, a run without a verdict a square, and a run more than
5 m above its line a triangle at the right edge. A model that did not run the case, or whose run
had no road user that counted, is named beside the row. The chart tells up to four models apart.
