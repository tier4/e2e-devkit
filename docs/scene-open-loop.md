# Scene-based open-loop tools

The shared Scene open-loop tool consumes T4Scene and a Driver returning a PlanningOutput
per Scene for scoring.
It loads a batch, infers, persists predictions and scores the same in-memory Scenes.
Reports include cases, per-evaluator JSONL, label/tag summaries and optional PNGs.

The runner owns execution, configuration, resource lifetime, persistence and
visualization calls.
Reusable evaluators and ordinary numerical/plotting utilities remain independent
of model adapters and dataset-specific selection.

Open-loop samples use independent `Driver` calls. The runner does not open policy
sessions or pass session IDs. `SessionDriver` is available for integrations that
explicitly manage policy sessions; passing one here uses temporary sessions on
Scene calls, not persistent per-recording state. See [Driving strategies](driver.md).

## Integration prerequisites

A `driver:` factory, written as `module:callable`, receives `device` and configured
keyword arguments. It returns a `Driver` (`drivers/contract.py`), whose
`drive_batch(list[T4Scene]) -> list[PlanningOutput]` the job calls. Optional `close()` is called
at job completion. The runner validates declared input requirements and passes
the Scene to the Driver unchanged, including any requested model_data. A `ModelDriver` composes the adapter with the raw batch Planner; the adapter
owns observation selection, cache handling and validation.
Planning adapters own any explicit recorded-signal or prepared-input policy.
Drivers must not mutate borrowed Scenes or maps. A raw `Planner` consumes model
batches and cannot be supplied as the Scene-level integration.

The public Python entry points live in `e2e_devkit.evaluation.open_loop`:
`config.SceneOpenLoopConfig`, `runner.SceneBatchOpenLoopRunner`, `runner.OpenLoopCase` and
`policy.CaseOptions`; `job.run` and `job.merge` run a configured job.

Inference reads the union of `Driver.requirements.requested_fields`, selected evaluator fields,
and visualization fields. The Driver declaration
includes its adapter. Adapters that can use a prepared cache declare
`model_data` in their optional fields. Adapters that require a cache declare it in their
required fields. The adapter validates the cache before use. Every Driver declares
`requirements`; the job takes nothing else about its inputs from configuration.
Optional fields are read when available without causing a missing-field error;
fields explicitly required by a driver or evaluator remain mandatory.

The strategy and each evaluator validate their own coverage
on the same original Scene: raw-input checks therefore require the maximum
of their history/future counts. Adapter-owned validated-cache policies remain in the
adapter, so the workflow does not reject a usable cache merely because its raw public
inputs are absent. No window is padded, shortened or relabeled to satisfy a check.
A model that explicitly uses recorded future signals can request future rows; its
adapter controls which fields enter the model tensors.
Source config controls cadence, sensor channels, history sweeps and alignment;
a field name alone does not describe a sensor policy. Evaluator field requirements
are added for scoring. Insufficient/masked evidence is not converted to success.
The tools do not automatically interpolate or shorten configured scoring horizons.

`Driver.requirements` describes the Scene input of the configured strategy, not the
planner trajectory output sampling. See [Driving strategies](driver.md).
Score-only runs use `driver=None` and do not construct a model runtime.

## Sources and sample selection

Sources implement indexed `get_scene(index, fields=...)` and `close()`. Identity
and tags come from `Scene.scene_metadata`. Optional `sample_metadata(index)` returns
the same SceneMetadata without sensor IO, allowing field selection and error reports
before reading. Generic Sources without it work by loading the evaluator field union.

Select decisions with an [open-loop list](../e2e_devkit/data/t4/README.md#select-cases-independently-of-storage).
The standard input uses the same `input.data_list` setting as closed loop.
It checks case IDs, index digests and window bounds before inference.

```yaml
input:
  data_list: ./lists/open.json
```

An external Source implementation can instead use `source.factory` and
`source.kwargs`. Configure exactly one of `input` or `source`.
Both evaluation modes use `driver.factory` to construct the model Driver.

### Choose a stored window or a row in a range

Each dataset has one `metadata.json` profile. One list can combine precomputed
windows from a window dataset with anchors from a range dataset. Each case
supplies one T4Scene window to the driver.

```python
from e2e_devkit.data.t4.references import AnchorRef, WindowRef
from e2e_devkit.evaluation.open_loop.datalist import OpenLoopCase, write_data_list

write_data_list(
    "lists/open.json",
    {"windows": "open/index.json", "laps": "laps/index.json"},
    [
        OpenLoopCase("original", "windows", WindowRef("decision")),
        OpenLoopCase("sampled", "laps", AnchorRef("drive", 350)),
    ],
    history=31,
    future=80,
)
```

A stored window keeps its original length and current row. For a range, `anchor_row`
counts from zero in the stored Scene. The default `history=31` includes the current
row and `future=80` adds the following rows. The example reads rows 320 through 430
inclusive and sets row 30 of the window as current. The reader reanchors coordinates
to the current ego pose. The entire window must fit inside the range.

**Check how the recording was generated when comparing against online decisions.**
For example, an object measured at 9.98 s arrives at 10.05 s. At a decision cutoff
of 10.00 s the planner could not yet see it. A range generated with
`all_observations` may already include it in the history or current row.
Slicing uses the stored observations as aligned. It cannot reconstruct which
observations had arrived by the cutoff. For online comparisons, use windows
generated with `decision_snapshot` at the intended cutoff or verify that the
source already preserves equivalent visibility.

For training anchors and stored-plan scoring, `e2e_devkit.data.t4.source:SceneSource`
takes a Scene index or anchor list, with `history`, `future`, `sensors` and `scene_tags`.
Set `reanchor: false` under `source.kwargs` to keep anchor windows in the stored
coordinates. Use it only when both the driver and evaluators handle the Scene
registration and current ego pose themselves. Stored windows and explicit ranges
keep their existing coordinate behavior. Custom sources can use the same protocol. A ROS 2 bag is first converted with
[the export functions](getting-started.md#reading-ros-2-recordings).

## Example configurations

[`docs/examples/`](examples/) holds one example per command that reads a configuration
file, each showing every key the command accepts:
[`scene_open_loop.yaml`](examples/scene_open_loop.yaml),
[`closed_loop.yaml`](examples/closed_loop.yaml), [`latency.yaml`](examples/latency.yaml) and
[`executed_scenes.yaml`](examples/executed_scenes.yaml). Replace the factory placeholders
with your own; model and dataset configurations belong to the model repository.

Each evaluator type has one example in [`docs/examples/evaluators/`](examples/evaluators/README.md),
with every option at its default and what it measures. The closed-loop evaluators
(`yield_crossing`, `margin`, `lane_goal`, `lead_departure`) judge executed episodes, so the open-loop tools refuse
them; they run under [`evaluate-executed-scenes`](closed-loop-scenes.md).

Copy an entry under `evaluators` into the project run config and choose an instance
name. The name is used in
reports and label assignments; `type` selects the implementation. For example:

```yaml
evaluators:
  parking_position:
    type: arrival
    horizon_s: 8.0
    position_tolerance_m: 1.0
    heading_tolerance_deg: 5.0
```

This requires an 8-second recorded future and prediction at 0.1-second spacing.
Both terminal errors must satisfy their thresholds. Changing the horizon does
not extend the Source window. Refer to the arrival example for full parameter
semantics and to each other example for its own evidence requirements.

## Shared Scene workflow

Use the annotated [`scene_open_loop.yaml`](examples/scene_open_loop.yaml) example to
prepare a project configuration, then run with the model integration importable:

```bash
t4e2e evaluate-scene-open-loop /path/to/project/scene_open_loop.yaml --output-dir outputs/open_loop
```

The config says what runs; where and how it runs are options: `--output-dir`, `--device` and
`--launch-ranks` or `--rank`/`--world-size`. The command refuses `output`, `device`, `rank` and
`world_size` in the config, so one config runs unchanged on any machine and into any directory.

Configure additional input fields and
history/future coverage explicitly in the project YAML; the public defaults add
no fields and require zero history/future rows beyond evaluator and Driver needs.

The configured model owns feature construction and its prepared `model_data`
format; the devkit carries none of its own. Sharing the workflow does not make every prepared dataset compatible
with every model.

`--action all` is the default: infer and score, then merge the results into `report.json` and
print it. One rank of several (`--rank`/`--world-size`), or any rank whose launcher set
`WORLD_SIZE`, only writes its own results.
`--action merge` only aggregates existing rank results; it does not read Scenes or invoke the
model or evaluators for per-sample scoring. Use it after externally launched ranks
finish; `--launch-ranks` performs that merge automatically.

The command requests the union of model/evaluator fields once per case, performs batch
inference, then scores the retained Scenes. Set `recording: portable` or
`recording: reference` to [save a run for independent scoring](evaluation-runs.md).
The default skips recording. An existing [plan directory](#score-stored-plans)
can also supply predictions. A failed case remains an individual
scoring error; other cases can still be scored. The command then finishes the report, logs which
evaluators lost cases and exits with code 1. A rank started with `--rank`/`--world-size` leaves
that to the merge.

`case_policy` optionally delegates evaluator selection and output naming to the calling
application, `span_policy` the span each sample is judged over from its anchor time, and
`tag_groups` the report groups (below): one hook each. With no policy, every sample runs every
configured evaluator, uses its sample ID as the output prefix, and contributes
to the overall report. See [caller-owned sample policy](#caller-owned-sample-policy)
for the factory contract. For a single frame, use a data list containing one anchor.

Output under each `rank-N/`:

```text
config.json
cases.jsonl
details/<evaluator>/details.jsonl
summary.json
visualization/<case-name>__<anchor-ns>.png       # default: visualize: failures
```

By default, `visualize: failures` writes PNGs only for false verdicts with
available plans. Use `all` to include passed and unjudged cases, or `none`
to disable drawing. Each rank draws the scored Scene in one background thread,
including changes made by an augmented Source. It queues up to one batch of drawings.
Rendering errors are recorded in case results before the rank summary is written.
Merged detail records store `visualization_png` relative to the merged output
directory, so the report and its images can be moved together.

`tag_groups` (for example `[vehicle, lateral, longitudinal, event]`; `vehicle` is the Scene's own
`vehicle_id`, regardless of any `vehicle:*` tags) adds one report
group per Scene tag with those prefixes, so every evaluator's metrics are given
per tag value beside `all`: `lateral:turn_left`, `event:start_from_stop`, and so
on, with `<prefix>:none` for cases whose Scene has no such tag. The tags come from the devkit's
tag set files (JSON, `e2e_devkit.data.t4.tag_sets`): pass
`scene_tags=read_tag_sets("/path/to/tags")` to `SceneSource` (from a small source factory function). A recording's window
carries the tags of the sets whose `vehicle_id` is the recording's own
`SceneMetadata.vehicle_id`, from the intervals that hold its current row; a recording
that states no vehicle gets none. The keys and values are the tagger's own.
`<prefix>:none` means the
tagger gave no such tag, not that the Scene lacks the thing.

With `tag_groups` the report also states `balanced[<prefix>][<evaluator>][<metric>]`
= `{"mean", "groups"}`: the unweighted mean, over the prefix's groups, of each group's
mean, so every tag value counts once however many cases it has (`all` stays the
per-case mean). `<prefix>:none` is not a class and is left out. Only evaluators that
reduce with `macro_average` (prediction error, trajectory hit, turn indicator and the
behavior evaluators) take part; the others own their reduction.

### Score stored plans

A planner that writes a directory of T4Scene `PlanningOutputs` files (one batch per window Scene, see
[Store and replay plans](driver.md#store-and-replay-plans)) is scored without
being run: `EgoPlansDriver.from_directory` is a Driver factory, and a Scene without a stored plan is a
case error, never a default.

```yaml
source:
  factory: e2e_devkit.data.t4.source:SceneSource
  kwargs: {path: windows.json, history: 31, future: 80}
driver:
  factory: e2e_devkit.drivers.stored_plans:EgoPlansDriver.from_directory
  kwargs: {path: plans}
  identity: {artifacts: {plans: plans}}
```

Python callers use `stored_plans_config` from
`e2e_devkit.evaluation.open_loop.config` with `job.run` and `job.merge`.
`stored_plans_evaluators(interval_ns=..., steps=...)` builds the PDMS and
displacement settings for the validated plan grid. During validation,
`PlanScoreCallback` shares the grid that rank 0 checked while merging the
predictions. Each rank scores its assigned windows. Rank 0 merges the results
and publishes the metrics to the training logger.

[Saved runs](evaluation-runs.md#reproduce-the-original-coverage) preserve
per-window metric exclusions and spans. Use the same evaluator names and
`tag_groups` when comparing live and replay scores.

### Window ids

The Scene a data-list row is cut into has the `scene_id` `<recording>@<LiDAR frame>@<version>`
(`data/window_id.py`). `<version>` is the first 12 hex characters of the recording's
`content_digest`, the digest a data list records per scene and its source checks at startup, so
a plan made against an earlier build of a stored Scene does not join the windows of a rebuilt
one: the plan's batch names an id that no window carries any more, and the driver reports a Scene
without a stored plan. A closed-loop route id is the same string.

`cases.jsonl` holds one compact JSON object per line, the `t4.open-loop.result` records keyed by
`case_id`. A run appends each batch's lines in one write and `fsync`s it, after the batch is saved
and before the rank summary. Each case has one line. That of a drawn case is written when its
drawing has finished, so a run that stops while drawing lacks the lines of the scoring group it was
saving and those of up to `batch_size` earlier cases that waited for their picture.
Each rank's `summary.json` and the merged `report.json` carry a
`scoring_identity`: every evaluator's type and resolved settings (defaults
written out, without the device it ran on) and the devkit's commit, version and
dirty flag, with a fingerprint of all of it. Two reports with the same
fingerprint were scored by the same code under the same configuration. Merge refuses ranks of
another configuration or another devkit: every rank record carries the run fingerprint, which
covers the evaluators' settings, and names the devkit that wrote it
(`common.launch.read_rank_records`). For a rank of another configuration, the error names the
settings in which its `config.json` differs from that of the merge.

`results.case_records(rank_directory)` reads them and refuses records of another format version;
merge requires each rank's case records to cover exactly its summary's `case_ids`.

PNG names use the policy's `output_name` (or the sample ID) and anchor timestamp,
for example `departure_1__1787278249083429230.png`. The writer replaces unsafe
filename characters. When another drawn case already has the name, the case's `source_index` follows:
`departure_1__1787278249083429230__17.png`.

After merge, `report.json` retains completion/error counts, evaluator-owned
aggregates, caller-defined groups and coverage. For example, prediction-error
means are under `groups.all.<evaluator>.<metric>.mean`; each evaluator documents
its own aggregate fields.

Merged `details/<evaluator>/details.jsonl` rows retain `case_id`, `metadata`,
`logs` and the evaluator's `metrics`, `passed`, `events` and `diagnostics`.
Behavior details stay nested in diagnostics; source provenance such as a file path
and `frame_index` stays in metadata. Case IDs and source order identify rows.
Generated PNGs are copied once to `visualization/`, with
`logs.visualization_path` relative to the rank output directory in rank records,
and relative to the merged output directory after merging. Merge resolves rank
image paths against their rank directories, so ranks can be moved before merging
from another working directory. The output location is excluded from the merge
configuration fingerprint; Source, driver and evaluator settings must still match.
The merged report and images can also be moved together. Rank summaries remain
native aggregation records with explicit case filename mappings.

Case records are authoritative and contain failures as well as successes.
Detail files are successful evaluator outputs, not the denominator of the run.
Summaries expose expected/completed/error/pass/fail/unjudged counts, evaluator
aggregates and caller-defined groups. Group denominators
are independent because tags can overlap. `evaluator_counts` gives, for every configured
evaluator, how many of its cases it `scored`, failed on (`errors`) or got no Scene or valid plan
for (`unavailable`), as `summary` does in the report of `t4e2e evaluate`. An evaluator without any
scored case is named only there.

## Parallel execution

```bash
t4e2e evaluate-scene-open-loop <config.yaml> --output-dir <dir> --launch-ranks 2
```

Within each rank, one reader thread owns Source creation, reads and close. A
Driver can expose `prepare_batch(scenes)` to prepare CPU inputs on this thread;
its `drive_batch(scenes, model_batch=...)` consumes the prepared inputs.
This hook runs concurrently with the preceding model call: keep conversion
context in the returned batch and input-preprocessing caches on the reader thread.
The main thread executes the model, while one ordered worker performs CPU scoring
and writes the preceding batch. When a GPU proposal scorer is configured, scoring
and writes stay on the main thread: this preserves the caller's CUDA device and
keeps the scorer's temporary process-wide precision settings separate from model
inference. CPU input preparation still overlaps these GPU jobs.
Custom driver/session execution policies retain their full
`drive_batch` call on the main thread when they do not provide the preparation hook.

`map_workers` sets the maximum number of native map warmup threads in each rank.
The default is zero. For a Source with indexed map keys, the ordinary reader
loads ahead with `get_scene(index, fields={"map"})`. A supporting
Driver requests map fields and supplies `prepare_map(scene)` for native
preparation that releases the GIL. The reader starts up to four distinct maps
including the current map. Each component can use a lower positive
`map_prefetch_limit` to match its cache. The Source holds decoded geometry and the
driver holds native adapter contexts. Using the smaller limit keeps warmed maps in both caches.
An error reading an indexed map key fails the run. A failed native warmup warns once per map;
the normal read and preparation determine the case result.

Each rank draws and writes the case PNGs of `visualize` in four processes of its
own. Each process opens its own Source from the `source` factory and, for each
case to draw, reads that case's Scene again with the drawn fields the rank read,
then draws and writes the PNG. Neither the read nor the drawing holds the rank's
GIL while the reader, the model and scoring run. The `source` factory must
therefore build an equal Source in a new process; when a drawing process cannot,
or stops, the run stops. The processes start with the first drawing.

The optional structural protocols `IndexedMapSource` and `MapPrefetchLimit` in `data/contract.py` (the Source contract), and the driver's `PreparesMaps` in `drivers/contract.py`, define these hooks.

A driver that writes per-rank artifacts can implement `BindsRank.bind_rank(rank)` (`drivers/contract.py`). The job supplies its configured rank before the first prediction, including when ranks are started manually. This keeps rank handling optional for third-party factories that accept only their model settings and device.

A driver can accept an `OsmResourceSource`’s (`data/contract.py`) stored OSM loader through
`BindsMapResources.bind_map_resources(loader)` (`drivers/contract.py`). The loader takes a Scene ID and returns a stored
OSM resource when available. The driver can use the stored resource with or
without map warmup.

Scoring runs on groups of inferred batches: batches are collected until they
hold at least `scoring_batch_size` cases (128 by default), and the group's
predictions are written and its cases scored together, so each evaluator makes
one batched call per group instead of one per inference batch. A rank holds at
most one group being scored, one group being inferred and one batch read ahead,
so a slow writer applies backpressure rather than accumulating Scenes. A lower `scoring_batch_size` holds fewer Scenes in memory,
at the cost of smaller scoring calls. When an evaluator's batched call fails, the group is
split in halves and each half scored again, so a failing case keeps its own
error. Sources must return arrays and maps that remain valid
and read-only after subsequent reads. Model outputs are copied before handing
them to scoring, so reuse of a model's buffers cannot change a result. All writes and drawing finish
before a completion summary is published. Background failures propagate to the caller.

`--launch-ranks N` starts one process per GPU (on the CPU with `--device cpu` or without a GPU), each with its own Source, adapter/map
caches and model. `--device` is the driver's: with `--device cpu`, an evaluator with `device: auto` still uses a
visible GPU, so many ranks may share one. Give it `device: cpu`, or set `CUDA_VISIBLE_DEVICES=-1`, to keep the
whole run on the CPU. The shared `common.launch.shard` rule assigns complete recordings in contiguous shares,
ordered by map so that a rank's recordings share maps and a map is loaded on as few ranks as possible; a
recording larger than a share stays whole on one rank. Samples from one recording remain together in Source
order, retaining global indices and case IDs. Workers derive identical assignments from the same Source
metadata; the launching process merges the completed rank outputs, which must be the complete ranks of one
configuration (`common.launch.read_rank_records`). Parallel Sources supply
`sample_recording_id(index)` with a nonempty recording ID. A single-rank Source
without this method is read in its original order.
The Protobuf Source assigns ranks from the anchor list and recording headers. The recording writer
stores the map digest in `map.sha256`. A missing digest leaves the map key unknown.
Rank assignment only reads the index and groups those windows by recording. Sources can provide
`sample_map_key(index)` for map affinity; unavailable keys group by recording only.
A run with fewer recordings than workers leaves some workers without samples.

External launchers can pass `--rank N --world-size W` (or set `RANK` and `WORLD_SIZE`), then `--action merge`.

Re-running a rank evaluates all of its samples and replaces its records, but never a
recording: after recording a run, choose a fresh output directory even if the next job disables
recording. This keeps each `recording/run.json` with its original report. A run that failed before
it recorded a case leaves its directory free. Use `--action merge`
to rebuild a report from existing ranks. Merge checks the declared case indices and
rejects duplicates and mismatched configurations.

## Evaluator evidence and aggregation

Reusable evaluators live in the `behavior/`, `trajectory/` and `proposal_score/`
categories under `evaluation/evaluators/`. Each returns an
`EvaluatorResult` containing metrics, events, verdict and structured diagnostics.
Each concrete evaluator implements the public `Evaluator.aggregate(results)` contract:
behavior and displacement metrics use explicit case macro means with metric counts. Tools decide groups
and report formats, not metric arithmetic. Evaluator docstrings document metric
units and diagnostics. Behavior and trajectory aggregation returns per-metric
sum/count/mean, rejects nonfinite values and returns an empty mapping for empty
input. Proposal aggregation pools finite original anchor values per metric and
counts scored anchors, including anchors without EC. The report layer restores
complete evaluator results, including diagnostics, before calling aggregation.

The public `evaluate_batch()` entry point defaults to independent calls and permits
vectorized overrides. Behavior evaluators run independently per case. Proposal
scoring batches offline `EpisodeEvaluatorInput` sequences and retries invalid
batches per anchor to isolate failures, with job-owned predecessor context.

Behavior formulas live in `evaluation/evaluators/behavior/` and trajectory-error calculations in
`evaluation/evaluators/trajectory/`. Callers import these owners directly.
Evidence is built from public ego,
recorded future objects and native map geometry in anchor-local coordinates.
Lanes are the vector map's (`maps/lanes.py`, also the model inputs'): the lanelets of
subtype `road`, `highway` or `road_shoulder` that are not closed to vehicles. Each bound is
resampled to `LANE_POINTS` equally spaced points along its arc length and the centre line is
their mean, so a lane row is `[x, y, 1, 0, left - centre, right - centre]` of fixed length.
Route preferred lane IDs are used when available. Route-lane bound types (`lane_follow`) are
the bounds' Lanelet2 `type`, one-hot in the order of the evaluator's `LINE_TYPES`.
Road borders (`simple_turn`) are the map line strings of `type` `road_border` or `curbstone`
(`maps.native.BORDER_TYPES`, as EPDMS and the simulator read them);
`simple_turn` needs the map and the ego shape, not a route.
Map-dependent behavior evaluators take `map_range_m` (default 200 m; see the
[evaluator examples](examples/evaluators/README.md)); shared map-coordinate geometry is
prepared on demand and cached across evaluators and Scenes in each worker.
The box-clearance evaluator compares predictions at the actual object observation
timestamps (linear position/unwrapped-heading interpolation, no extrapolation),
with a configurable 0.2 s maximum row/observation skew, and judges the observations whose
times lie within the judged span or horizon (`object_times_s` in the metric's input).
Unknown component times retain the documented row convention. An observation whose clock falls
slightly before the anchor (within the tolerance) is judged, the prediction held at its origin there.
Boxes and cylinders are the objects to avoid; polygon annotations are left out, as in the other consumers.

Behavior diagnostics retain configured parameters and scalar calculation details,
such as stop-line distance, front-bumper clearance and stopping distance.
Evaluator docstrings document their units. Predictions are stored in
separate prediction records. PNG backgrounds come from the retained Scene;
stop-line diagnostics provide scalar decision evidence, not a selected-line overlay.
Rendering does not recompute judgments. Small records and numeric arrays are encoded
inline, preserving array dtype/shape. Unknown model extra objects or masked arrays
require an explicit encoding and fail instead of becoming strings. Nonfinite
diagnostic scalars become JSON null; invalid score metrics raise.

### PDMS/EPDMS alongside behavior metrics

The same YAML and `all`, `score`, and `merge` actions support proposal scoring:

```yaml
evaluators:
  arrival:
    type: arrival
    horizon_s: 4.0
  epdms:
    type: proposal_score
    version: v2
    metric_names: [score, extended_comfort, history_comfort]
    observation_interval_s: 0.1
    observation_max_age_s: 0.2
    device: auto
    require_extended_comfort: false
```

Copy these entries into the project run configuration described above; the
annotated [proposal-score example](examples/evaluators/proposal_score.yaml)
lists sampling and missing-context options. The CLI YAML integration tests run
this combination through inference, saved-prediction scoring, persistence and
merge on both CPU and CUDA. The scorer's `device` is independent of the
model's: `auto` (the default) means the rank's GPU (`cuda:N` on a rank on GPU N), also
with `--device cpu`, and the CPU only where no GPU is visible. An explicit device stays.

As in NAVSIM, every metric judges the simulated drive of a vehicle that follows the plan, not the
poses of the plan. Ego progress compares it with the simulated drive along the recorded path.

The job loads the union of model and evaluator evidence, including proposal
route/light requirements. With the default 4-second horizon at 0.1-second
sampling the scorer needs 40 future rows. The time-to-collision metric of `version: v1` needs 49: as in
NAVSIM v1.1 it projects from every pose of the plan, and the last projection step, `ttc_projection_steps`,
is 9 rows past the horizon. That of `version: v2` projects, as in NAVSIM v2, only from the poses whose
projection ends within the horizon, so it needs a horizon of at least 0.9 s. Sources must provide that window and
valid component timestamps; selecting an evaluator does not extend a Source's
window or make incompatible evidence valid. V2 history comfort consumes all
aligned history supplied by the Source, with no minimum. Keep the history
window fixed across compared runs; the saved-plans command separately fixes
31 rows including the anchor.

Object annotations and turn indicators can use previous-message observations.
The default `observation_max_age_s` is 0.2 s (`DEFAULT_OBSERVATION_MAX_AGE_S`); configure
it explicitly when using a different evaluation policy. Zero requires exact row times.
Within that age bound, the scorer also accepts object annotation stamps up to
`GRID_TOLERANCE_NS` (1 µs) after a row, the timestamp tolerance used when generating
object annotations. Turn-indicator stamps must be at or before the row. Known
timestamps outside these bounds raise an evaluator error.
Unknown or absent timestamps are associated by row. The scorer checks
only consumed rows and preserves the selected values and original timestamps;
it performs no interpolation or motion compensation. Ego kinematics keep their
existing grid-alignment checks. The policy is retained in proposal diagnostics
for persisted evaluation results; it is separate from the EC predecessor interval.

`observation_interval_s` is the interval between real model predictions. At
0.1 seconds, EC measures consistency between 10 Hz replans over their overlapping
future; it does not change trajectory point sampling or the history-comfort
window. Report this setting with the score: 0.1- and 0.5-second results measure
different temporal scales. No interpolation creates missing predecessor plans.

Within each recording, Source anchors must be strictly chronological. The job
keeps a bounded prediction/evidence lookback across batches and chooses the
nearest same-recording predecessor to `anchor_time - observation_interval_s`,
within `FRAME_MATCH_TOLERANCE_NS` (20 ms, inclusive). Each named instance uses its own
cadence. Recording boundaries clear context; batch boundaries do not. Rank
partitioning keeps whole recordings together. Scoring a subset requires loading
its preceding predictions as actual cases in that run; batch adjacency and
shared descriptive tags alone cannot establish continuity.

Every selected current anchor contributes one result. A predecessor is passed
only as context in `(previous, current)` and contributes no extra observation.
Without a predecessor, the singleton still scores its anchor: EC is omitted and
the combined score renormalizes over available weights. With
`require_extended_comfort: true`, the evaluator reports an error at that anchor;
other configured evaluators still run. `logs.proposal_context` records the actual
predecessor timestamp and token per named instance. Rank
summaries and merged `report.json` include grouped `proposal_context` paired and
missing counts, including strict-mode failures; Source/prediction failures are
counted separately in the normal error totals. Original anchor diagnostics are
retained for aggregation, with persisted null metrics treated as unavailable.

Open-loop rejects evaluators it cannot feed before opening
the Source or model. This path supports anchored evaluators and the offline
`ProposalScoreEvaluator`; execution-dependent episode evaluators need their
corresponding runner.

Case PNGs are drawn by the shared PIL renderer `viz.render` (the one that draws the
open-loop and closed-loop frames), from a payload that
`viz.render.scene.scene_payload` builds out of the retained Scene: lanes with their
traffic-light colour, route lanes, road borders, stop lines, intersection areas,
crosswalks, objects with a 3 s track history, the goal, the recorded ego future and
the plan, in the anchor ego's axes with a 60 m view in each direction. The verdict and
every evaluator's metrics are written over the map; nothing is recomputed. Only map
primitives intersecting the view are drawn; this display window does not restrict
scoring geometry. Drawing needs no optional extra.
Independent video replay requires retaining the Scene and sensor data separately.

### Differences from NAVSIM

`proposal_score` ports the metrics, weights and thresholds of
[NAVSIM](https://github.com/autonomousvision/navsim/blob/main/docs/metrics.md) to T4 Scenes:
`version: v1` follows the PDM score of NAVSIM v1.1, and `version: v2` the extended PDM score of
NAVSIM v2. The values are not comparable with NAVSIM's own results.

These differences are deliberate:

| Metric | NAVSIM | `proposal_score` | Reason |
|---|---|---|---|
| Drivable area | Fails when a corner of the ego box leaves the map's road, intersection and car-park polygons | Fails when the ego box touches a road border; 1.0 on a map without road borders | Lanelets do not cover the whole road surface: recorded drives of large vehicles would fail |
| Ego progress | Along the route centreline, relative to the further of the plan and the drive of a rule-based planner | Along the recorded drive, relative to the further of the plan and the recorded drive | The devkit has no such planner |
| Lane keeping (v2) | Distance to one route centreline; steps in intersections are skipped | Distance to the nearest route centreline; intersections, queues and lane changes with the turn indicator on are exempt, and restart the 2 s limit, which takes 21 steps, not 20 | Follows Autoware's [planning data analyzer](https://github.com/autowarefoundation/autoware_tools/blob/main/planning/autoware_planning_data_analyzer/docs/metrics/epdms_metrics.md) |
| Traffic lights (v2) | Fails when the ego box touches a lane whose light is red at that step | Fails when the front centre of the ego crosses the stop line of a light that is red at the anchor | Lanelet2 maps give a light its stop line |
| Collision and time to collision (v2) | In the two-stage evaluation vehicles follow a traffic model; other road users follow the recording | Every road user follows the recording | The devkit has no such model in open loop |
| History comfort (v2) | Reads 1.5 s of the past | Reads all the history that the Source supplies, so a hard brake 2 s before the plan can count | The Source sets the history |
| Human penalty filter (v2) | The recorded drive never fails history comfort, because it is scored without its past | The recorded drive is scored with its past, as the plan is | Both drives are judged by one rule |
| Second stage (v2) | Also scores synthetic scenes that follow the plan | Not ported | It needs those scenes |
| Metrics without evidence, such as lane keeping without a route | Every scene has a map and a route | Reported as unavailable, and 1.0 in `score`; extended comfort is left out of the weighted mean instead | Recorded maps, routes and lights can be incomplete |

These differences are not deliberate, and can change in a later release:

- With `version: v2`, driving direction also counts the steps in intersections, which NAVSIM v2 leaves
  out.
- Driving direction, lane keeping, ego progress and history comfort read the rear axle, where NAVSIM
  reads the centre of the ego box (for history comfort, since v2, and not for the magnitude jerk).
- Ego progress is relative to the full progress of the recorded drive. NAVSIM first multiplies each
  progress by the penalties of its drive, so a reference that fails one does not set the scale. v1.1
  also scores the plan by that product: a plan with a collision penalty of 0.5, everything else at 1.0
  and the progress of its reference gets 0.396 there, and 0.5 with `version: v1`.
- Collision and time to collision take the ego to be off the road outside the lanelets and
  intersection areas, where a side contact is its fault. NAVSIM's road also has car parks and other
  drivable areas. A side contact on road surface beside a lanelet can therefore count here only.

## Caller-owned sample policy

A policy translates application metadata into execution and reporting choices.
The devkit preserves Scene tags as provenance; their interpretation belongs to
the caller, alongside dataset category definitions and model configuration.
`CaseOptions` is the open-loop runner’s policy interface: its fields control
evaluator selection and per-sample output files.

Configure an importable factory, just as for the Source and Driver:

```yaml
evaluators:
  departure:
    type: departure
  arrival:
    type: arrival
case_policy:
  factory: my_project.evaluation:build_case_policy
```

The factory returns a callable receiving `SceneMetadata` and returning
`CaseOptions`. Put the following factory in `my_project/evaluation.py` and make
that package importable in every worker’s Python environment. This example uses
`test_kind:arrival` or `test_kind:departure`; an absent tag selects departure:

```python
from e2e_devkit.evaluation.open_loop.policy import CaseOptions


def build_case_policy():
    def choose(sample):
        tags = dict(tag.split(":", 1) for tag in sample.tags)
        kind = tags.get("test_kind", "departure")
        return CaseOptions(evaluators=(kind,), output_name=sample.scene_id)

    return choose
```

`evaluators` contains configured instance names, not evaluator types. `None`
selects all configured evaluators; an empty list or an unknown name is rejected.
`output_name` is a filename prefix, with the sample ID used when it is omitted.
Every record belongs to `all` and to the groups `tag_groups` gives it (above), counted once. The
span a sample is judged over (`span_policy`, below; seconds, positive) is the time after the anchor, such as
the span its case was selected for: every behavior evaluator then judges it over
that instead of its own horizon. The span, rounded to whole steps of the Scene's interval (the nearest, half to even), replaces the horizon before
anything is cut to it: the prediction must cover the span (not the horizon), and it and
the recorded future are taken over the span, and the runner checks that the Scene
records the future over the span (not the horizon). `object_avoidance` judges the
neighbours observed within the span by their own clocks (rows up to the timestamp
tolerance past it are read for that), and projects or checks nothing observed after it;
the clocks of those later rows are not checked against the tolerance either. It reports
the span as the time judged, however many rows were observed within it, and a span with
no row observed within it is unmeasured (`status_code` 2). An unmeasured case, with or without
a span, has no verdict: its `success_rate_percent` is null and it is left out of that mean.
Whether the Scene records any neighbour is asked of its whole recorded future, so a
neighbour seen only after the span leaves the span unmeasured (`status_code` 2)
whatever the horizon setting. It is recorded in the case metadata; `None` keeps each
evaluator's horizon. Group
aggregation uses each evaluator's normal reduction, so grouping frames does not
implicitly create an episode-level success rule.

Each rank constructs its policy on the reader thread. The callable runs once per
sample and must not mutate metadata. When Source supplies `sample_metadata`, the
policy runs before data loading: only the selected evaluators' required fields
are requested.
Without `sample_metadata`, the Source must first provide the union of all configured
evaluator fields; the policy then selects evaluators from the returned Scene's
metadata. When the callable raises, that is recorded as a preparation error for that
sample. Arguments that `CaseOptions` itself refuses, such as an empty list, raise in the
callable, so they fail the sample. A return value that is not `CaseOptions`, or that names
an unknown evaluator, stops the run.

Policy output names are persisted in the case metadata, so merging
uses the decisions made during evaluation. Merge does not instantiate or invoke
the policy. The factory specification and kwargs participate in the rank configuration
fingerprint. Policies should be deterministic for a given configuration and
sample metadata.

#### Span policy

A sample's span often depends on its anchor time, for example the time its case
was selected for, from the anchor to the end of a reviewed interval. The case
policy runs before the Scene is read, when the anchor time is not known yet, so
`span_policy` gives the span after it:

```yaml
span_policy:
  factory: my_project.evaluation:build_span_policy
  kwargs:
    registry: /path/to/reviewed_intervals.json
```

The factory returns a callable receiving the sample's `SceneMetadata` and its
anchor time on the recording clock (integer nanoseconds,
`timestamps_ns[current_index]`), and returning the span in seconds, or `None` to
keep each evaluator's horizon. A value that is not positive finite seconds, or a
failure of the callable, is recorded as a preparation error for that sample. The
span is persisted in the case metadata (`span_s`), so merging does not invoke the
policy. Like the case policy, it is constructed on the reader thread, and its
factory specification and kwargs participate in the rank configuration fingerprint
when it is set.

### Objects used in proposal scoring

PDMS/EPDMS keeps box objects and approximates cylinders with boxes using the
reported width, length and heading. When heading is unavailable, the box uses
the larger horizontal extent on both axes. When only one horizontal extent is
finite and positive, it supplies both axes. The scores exclude polygons from collision and
TTC metrics. Results record this policy as `polygon_policy: filter` in diagnostics.
The shared box conversion also supplies margins and simulation agent geometry.

Devkit’s `annotations_to_boxes()` accepts two polygon policies. `error` (default)
rejects nonempty polygons and `filter` omits them. PDMS/EPDMS uses `filter`.

Every public category maps to one kind, defined once in
`evaluation/object_kinds.py` and shared with the road-user
judges (see the [Frame/Scene contract](frame-scene-contract.md#object-categories)
for the categories): VEHICLE, CAR, TRUCK, BUS, MOTORCYCLE and TRAILER are
vehicles; BICYCLE is a bicycle; PEDESTRIAN is a pedestrian; every other
category (UNKNOWN, ANIMAL, HAZARD, OVER_DRIVABLE, UNDER_DRIVABLE) is a generic
object. Vehicles, bicycles and pedestrians are the agents; kinds are internal to
the evaluators. A box with a track ID is that track in every frame whatever its
category; only boxes without an ID are associated in time, and only within a
coarse class (vehicle; bicycle or pedestrian; other).

An at-fault collision with a generic obstacle scores 0.5; an agent collision
scores 0. TTC is binary for both. Over/under-drivable objects are included because
the BEV scorer does not evaluate vertical clearance. Absent or masked categories
cause an error; an explicit UNKNOWN category uses the generic-obstacle policy.
