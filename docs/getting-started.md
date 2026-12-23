# Getting started and integrating a model

This guide describes APIs in this checkout. Complete the
[installation steps](../README.md#installation) first. Commands below run from
the repository root; replace `/path/to/t4_dataset` with your dataset location.

For the storage layout, Dataset and DataList formats, and end-to-end creation and
reading examples, start with the [T4Scene dataset guide](datasets.md).

## 1. Prepare the data

This workflow uses converted T4 scenes. For ROS 2 bags, see
[Reading ROS 2 recordings](#reading-ros-2-recordings). The devkit does not download datasets or
convert arbitrary raw recordings. Obtain the data and its corresponding
conversion output through your dataset provider. A scene stores its recording
as a T4Scene protobuf in `t4scene/` (`scene.pb` and `manifest.json`, published by
`SceneDatasetWriter`); camera and LiDAR payloads stay in the scene's `data/`, and
each map's resource file in the map store, which the index names (`map.resource`) and the
Scene's map reference identifies by SHA-256. The Scene holds the frame times, ego motion, objects, traffic lights,
camera calibration and the map reference; its rows lie on one fixed integer-nanosecond grid.
[`StoredScene`](../e2e_devkit/data/t4/stored.py) reads a window of those rows. The
masks a data list is built with (route start per scene, green-light waits, post-goal
rows, camera rows) are computed from the stored Scene when the list is built, by the
gates in [`database/catalog/gates.py`](../e2e_devkit/database/catalog/gates.py); nothing of them is
stored. Required fields depend on the requested sensors and evaluation protocol.

The [stored Scene](../e2e_devkit/data/t4/stored.py) reader defines the supported
format. The [synthetic scene fixture](../tests/fixtures/scene.py) shows how tests
construct valid containers without access to a private dataset. It is a test
fixture, not a representative driving benchmark.

Use a clean committed checkout for durable catalog/list artifacts. During a
disposable experiment, prefix an artifact command with `T4E2E_ALLOW_DIRTY=1`;
the artifact still records that the source tree was dirty.

## 2. Select windows

Build a Parquet catalog once, then select from it. A scene is a directory holding
`t4scene/manifest.json`; `--glob` (root-relative, repeatable) and `--exclude` narrow what the
walk takes in.

```bash
uv run --no-sync t4e2e database catalog build --root /path/to/t4_dataset --output-dir ./catalog
uv run --no-sync t4e2e database catalog stats --catalog ./catalog
uv run --no-sync t4e2e database catalog sql --catalog ./catalog 'SELECT COUNT(*) FROM scene'
uv run --no-sync t4e2e datalist \
  --catalog ./catalog \
  --where "vehicle_id = 'vehicle-a'" \
  --camera-names none \
  --output ./windows.json
```

`--camera-names none` declares no camera requirement; it does not guarantee LiDAR or
scoring-label availability. For a camera model, name the channels in the order the model
reads them (each must be a channel of the catalog: `SELECT DISTINCT channel FROM
scene_camera`). Use `--require-camera-steps history` when the model reads every history
step; the default checks the center. `--hold-out LIST` (repeatable) leaves out every scene
a list names, and `--include-tag KEY:VALUE` / `--exclude-tag KEY:VALUE` select windows by
the tags of the tag set files the catalog was built with (`--tags DIR`). Pass `--store PATH`
to use authored verdicts in `--where`. See the [storage guide](architecture/database.md)
before rebuilding catalogs.

A data-list row identifies a root-relative scene and an anchor row of its Scene. Its
manifest records the selection rules and the identity (content digest) of every scene it
names; a list without scene identities is refused. Do not edit row indices
or replace source files to work around an identity mismatch; rebuild the list
against the intended data and preserve the old artifacts for reproducibility.

Python callers can build the same selection without parsing command arguments:

```python
from e2e_devkit.database.catalog.selection import DataListBuildConfig
from e2e_devkit.database.catalog.datalist import build_catalog_data_list

config = DataListBuildConfig(camera_names=["none"])
windows = build_catalog_data_list("./catalog", config)
windows.write("./windows.json")
```

The optional keyword arguments are `where`, `store`, `hold_out` and `workers`. Set
`temporal=TemporalSpec(...)` on the config to choose the window shape. The result is an
`AnchorDataList` with the CLI's row ordering, filters and manifest fields. Logging and
output-file handling remain the caller's choice.

### Training and validation

Hold out whole scenes, not individual rows: build the validation list first, then build
the training list with `--hold-out validation.json`. The training list records the
validation list's path and sha256, and every scene the validation list names is absent
from it. `--purpose` only records a list's role.

The proposal scorer's scoring window is **31 history rows (the anchor included) and 80
future rows** (`SCORING_WINDOW_HISTORY_FRAMES`, `SCORING_WINDOW_FUTURE_FRAMES`), independently of
how much history the model consumes. Keep an
evaluation list with that coverage; the explicit list-build settings are
`--history-seconds 3 --future-seconds 8 --hz 10` (30 past frames plus the
current frame). A shorter model-training
window is not automatically an eligible scoring window.

Each new catalog also publishes a v6 dataset index at `dataset/index.json`,
registering the existing Scene files and sensor manifests. Generated training
lists use `t4_anchor_list.v1` and fix this index by digest. Selection does not
copy recordings. Rebuild an older catalog to register its Dataset before creating lists.

## 3. Read scenes

[`SceneSource`](../e2e_devkit/data/t4/source.py) accepts a Scene index or
data-list path (or an `AnchorDataList`) and implements `get_scene(index)`. It keeps recordings
open and verifies scene identities by default. Close the source when finished. This
reads a first window without decoding sensors:

```python
from e2e_devkit.data.t4.source import SceneSource

with SceneSource("windows.json") as source:
    scene = source.get_scene(0)  # Requires a non-empty list.
    current = scene.current_frame  # A single-time view of the scene columns.
```

A window is rows of the stored Scene around the anchor; `history=` and `future=` change the
list's default. Pass `sensors=` a `SensorRequest` when your model needs images or sweeps (an
agent's `sensors` property is one); the default requests none. The window rules, sensor
requests, field selection and tags are in the [T4 README](../e2e_devkit/data/t4/recordings.md),
the column layouts in the [Scene contract](frame-scene-contract.md).

A [`T4Scene`](https://github.com/tier4/T4Scene/blob/main/t4scene/python/t4scene/data/scene.py)
window is recorded reference data; its [`observation`](../e2e_devkit/drivers/contract.py)
(the rows up to the current one) is what a planner may see. The whole window includes the
recorded future, so do not feed it into inference. Preserve camera
order, timestamps, units and coordinate conventions across training and inference.

## 4. Integrate a model

### Report validation plans from a Lightning module

A model that trains with its own `LightningModule` gets the devkit's open-loop score and
validation pictures by returning its plans from `validation_step` as T4Scene `PlanningOutputs`
batches, one per window Scene:

```python
from e2e_devkit.data.t4.plan_files import batch_plans


def validation_step(self, batch, batch_idx):
    poses = ...  # [B, T, 3|4], the selected candidate in each anchor's ego frame
    anchors = batch["anchors"]  # (scene_id, timestamp_ns) per window, from your own samples
    return {"loss": loss, "ego_plans": batch_plans(anchors, poses, interval_s=0.1)}
```

The anchor of a window is `scene.scene_metadata.scene_id` (`<recording>@<LiDAR frame>@<version>`,
see [window ids](scene-open-loop.md#window-ids)) and
`scene.timestamps_ns[scene.current_index]`; let the sample carry it, so the module needs
no data-list lookup. Two callbacks read `outputs["ego_plans"]` in
`on_validation_batch_end`, and nothing else is asked of the module:

- [`PlanScoreCallback`](../e2e_devkit/training/plan_score.py) merges the ranks' plans into
  one plan directory per validation, scores it with the open-loop job and logs the report's
  metrics under their full names, `devkit/*` (`log_prefix`); the job's per-case results stay
  beside the report, and `tag_groups` adds a report group per vehicle or Scene tag.
- [`PlanVizCallback`](../e2e_devkit/training/plan_viz.py) draws a spread of moving
  validation windows, across the whole validation set and every rank, from their Scene
  windows in the data list against the recorded future.

The loggers' image and step handling is in
[`training/loggers.py`](../e2e_devkit/training/loggers.py).

### Export predictions from an existing inference pipeline

This path lets a model keep its own trainer, dependencies and inference loop.
Build the plans with [`row_plans`](../e2e_devkit/data/t4/plan_files.py) and
write them with `write_ego_plans` into a new directory, one `PlanningOutputs` file per window:

| Argument | Contract |
|---|---|
| `data_list` | The loaded data list the plans are for |
| `rows` | The `(scene_dir, center)` pairs of the list rows the plans are for |
| `poses` | Finite `[rows, num_poses, 3]` values `(x, y, heading)`, or `[rows, num_poses, 4]` values `(x, y, cos, sin)`, in each row's decision-time local ego frame, meters and radians |
| `interval_s` | Positive sampling interval; pose zero is one interval into the future, not the current instant |
| `producer` | Optional `OutputProducer(name, revision)` naming the planner |

Each plan is keyed by its window's scene id (`<scene_dir>@<LiDAR frame>@<version>`) and its anchor
time, which `row_plans` reads from the stored Scene. Missing or extra plans, and a plan
whose anchor differs from its window's, are rejected. The scoring list must hold exactly the windows the plans are for.

The plans are scored by the one open-loop job, with the directory as its driver:

```yaml
source:
  factory: e2e_devkit.data.t4.source:SceneSource
  kwargs: {path: ./windows.json, history: 31, future: 80}
driver:
  factory: e2e_devkit.drivers.stored_plans:EgoPlansDriver.from_directory
  kwargs: {path: ./plans}
  identity: {artifacts: {plans: ./plans}}
evaluators:
  pdms: {type: proposal_score, version: v2}
  displacement: {type: prediction_error, horizon_s: 4.0}
visualize: none
```

```bash
uv run --no-sync t4e2e evaluate-scene-open-loop ./score-plans.yaml --output-dir ./scores --launch-ranks 1
```

This runs without importing the model. `scores/report.json` holds the aggregates, per metric
and per report group, and `scores/rank-*/cases.jsonl` the per-window results. The scoring window
(31 history rows, 80 future rows) is fixed because both change PDMS. The
scorer runs on the rank's GPU when CUDA is available, else on the CPU (`device: auto`). Keep the
plan directory, data list, model checkpoint identity and evaluator version together so a result can
be reproduced; the report records the plan directory's SHA-256 (over its files) in its inference identity.

Python callers build the same job with
`e2e_devkit.evaluation.open_loop.config.stored_plans_config` and run it with
`evaluation.open_loop.job.run` and `job.merge`. A planning record's predecessor, which extended
comfort needs, is the plan one observation interval earlier in the same recording (a run
over ranks keeps a recording on one rank). See the [Scene open-loop guide](scene-open-loop.md).

### Evaluate a prepared Scene

Compose a [`Planner`](../e2e_devkit/drivers/contract.py) and
[`PlannerDataAdapter`](../e2e_devkit/drivers/contract.py) with `ModelDriver`,
plan from a prepared Scene and measure the plan against the recorded ego future:

```python
from e2e_devkit.drivers.contract import ModelDriver
from e2e_devkit.evaluation.evaluators.trajectory.error import compute_open_loop_metrics

driver = ModelDriver(planner, adapter)
plan = driver.drive(scene).planning
metrics = compute_open_loop_metrics(plan, scene).values
```

The adapter selects `scene.slice_time(0, scene.current_index + 1, ...)` by default, using
`adapter.slice_model_data` to filter the opaque payload. The default
adapter drops the payload; an adapter that needs it must opt into a safe history
slice, as described in the [adapter input policy](driver.md#adapter-input-and-output-contracts).
These trajectory metrics measure agreement with recorded motion; they assign no
driving verdict. `TrajectoryErrorMetricConfig` selects the miss threshold or an
explicit comparison grid, which the recorded observations must fully cover; the
default uses the supported overlap. To run a Driver over a whole data list, with
scoring, reports and saved plans, use the [Scene open-loop tool](scene-open-loop.md).

For stored plans, `evaluate-scene-open-loop` with `EgoPlansDriver.from_directory` as the driver is the
supported model-free scoring entry point (see above).

## Reading ROS 2 recordings

For selected bags, call [`export_windows` or `export_ranges`](../e2e_devkit/data/t4/README.md#export-from-selected-recordings).
Each call returns the dataset index. Create the open-loop or closed-loop list
separately so repeated selections can share the same recorded observations.
The [SDK generator](https://github.com/tier4/T4Scene/tree/main/ros2/t4scene_generation)
handles ROS deserialization, observation visibility and sampling. Build it with
`t4scene_ros`, which it uses to decode odometry, steering and acceleration, and source
its ROS workspace before calling the export functions.

`box_expansion=LEGACY_VEHICLE_BOX_EXPANSION` widens legacy CAR, TRUCK and BUS boxes
to mirror-inclusive dimensions; leave it out for recordings whose
boxes already include the mirrors (the Perception configuration active during the run
tells which, the recording date does not).

The exporter attaches the supplied map, vehicle shape, tags and recording identity. Simulator
recordings become executed Scenes with
[`t4e2e store-executed-scenes`](closed-loop-scenes.md).
Model-specific sources and Scene-to-tensor adapters belong with the model
integration; they can implement the same public Source protocol.
