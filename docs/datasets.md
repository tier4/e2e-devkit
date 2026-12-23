# Create and use T4Scene datasets

The devkit stores aligned driving observations as T4Scene Protobuf files and
provides a common reader for training and evaluation. A dataset can store one
window per planning decision or longer continuous ranges. Consumers select the
Scenes and rows they need through data lists; changing a selection does not
require copying the observations.

This guide covers dataset creation, external sensor resources and downstream
use. Complete the [installation](../README.md#installation) first. For exact JSON
schemas and Python signatures, see the [dataset reference](../e2e_devkit/data/t4/README.md).

## Dataset, Scene manifest and DataList

These documents have different responsibilities:

| Document | Purpose | Owner |
| --- | --- | --- |
| Dataset `index.json` | Registers stored Scenes, paths, hashes, time coverage, anchors and shared map resources | Devkit dataset writer |
| Dataset `metadata.json` | Records one generation profile, including window/range mode and sampling grid | Devkit dataset writer |
| Scene `t4scene/manifest.json` | Locates a Scene payload and its external camera and LiDAR resources | Devkit recording writer, called by the dataset writer |
| Consumer DataList | Selects stored windows, anchors or ranges for a particular task | Training or evaluation list builder |
| Evaluation YAML | Selects the model, simulator, perception mode, metrics and reporting policy | Application running the evaluation |

The Dataset index describes available data. The Scene manifest describes the
resources associated with a recording. A DataList describes a selection, and an
evaluation config describes how to use that selection. Simulator settings such
as `perception_mode` do not belong in the Dataset index or Scene manifest. A
range list may name each span's `perception_mode` when the selection decides it
(a scenario made for one mode); otherwise the evaluation config sets it.

T4Scene owns the Scene schema, clocks, calibration, masks and map encodings.
Devkit owns the dataset organization, resource resolution and reference types.
Selector chooses recordings and intervals and calls the generation/list APIs.
Model repositories own preprocessing and inference. Training frameworks may
read external sensor files through their own optimized data loaders.

## Choose windows or ranges

Both storage modes contain the same SDK T4Scene type. The dataset's generation
profile determines how its observations were constructed.

| Intended use | Stored Scene | Typical selection |
| --- | --- | --- |
| Open loop | One precomputed window per decision | `WindowRef(scene_id)` |
| Scenario closed loop | A bounded continuous range including available history | `RangeRef(scene_id, start_row, num_rows)` |
| Lap closed loop | A long continuous recording shared by several episodes | Several `RangeRef` entries addressing the same Scene |
| Training | Continuous recordings with optional external sensor resources | `AnchorRef(scene_id, row)` plus a temporal window |

Each dataset uses one profile and grid. Use separate datasets when modes,
sampling intervals or observation policies differ. Multiple data lists can
select from the same dataset. An open-loop list can also bind several datasets.

Open loop always consumes a window. It may read a stored window directly or
slice a window around an anchor in a stored range. These can have different
observation visibility: an `all_observations` range can include late observations
that a `decision_snapshot` window excludes. See
[window selection and visibility](scene-open-loop.md#choose-a-stored-window-or-a-row-in-a-range)
before comparing their results. Closed loop consumes a continuous range.

## File layout

A sensor-free release can contain three datasets and several reusable lists:

```text
release/
├── open_loop/
│   ├── index.json
│   ├── metadata.json
│   ├── scenes/000001.pb
│   └── maps/<resource-sha256>.pb
├── scenarios/
│   ├── index.json
│   ├── metadata.json
│   ├── scenes/turn_A.pb
│   └── maps/<resource-sha256>.pb
├── laps/
│   ├── index.json
│   ├── metadata.json
│   ├── scenes/drive_A.pb
│   └── maps/<resource-sha256>.pb
└── lists/
    ├── open_loop.json
    ├── scenarios.json
    ├── lap_routes.json
    ├── lap_8s.json
    ├── lap_16s.json
    └── lap_32s.json
```

The writer produces `index.json`, `metadata.json`, Scene payloads and map
resources. List builders produce the files under `lists/`. Map resources are
content-addressed; the writer publishes a snapshot and its OSM companion.
The index identifies which encodings belong together.

With external sensors, a dataset can use recording directories:

```text
training/
├── index.json                         # Dataset writer
├── metadata.json                      # Dataset writer
├── maps/<resource-sha256>.pb           # Dataset writer
└── recording_A/
    ├── t4scene/
    │   ├── manifest.json              # Dataset writer's recording publication
    │   └── scene.pb                   # Dataset writer
    └── data/
        ├── LIDAR_CONCAT.pack          # LiDAR pack exporter
        └── CAM_FRONT/
            └── 00000.jpg             # Camera exporter; video also supported
```

The payload path is configurable: `scene.pb` may instead live under `scenes/`.
A sample's optional `scene_manifest` references its resource manifest relative
to the dataset storage root:

```json
{
  "path": "recording_A/t4scene/scene.pb",
  "scene_id": "recording_A",
  "scene_manifest": "recording_A/t4scene/manifest.json",
  "recording_digest": "<recording-digest>"
}
```

This is an excerpt from a sample, not a complete index entry. The full entry
also records row count, current index, timestamps, payload hash and map identity.
`storage_root` can locate shared assets outside the index directory, allowing
several indexes to reuse the same immutable files. A crop can reference its
parent recording's manifest rather than duplicate images or point clouds.

## Create a dataset

### Write existing SDK Scenes

`SceneDatasetWriter.write` is the common producer API for windows and ranges.
Pass an SDK T4Scene, then call `finish()` to publish the Dataset index. Run this
minimal example in a fresh directory:

```python
import numpy as np
from t4scene import SceneMetadata, T4Scene
from t4scene.data.ego import EgoSequence

from e2e_devkit.data.t4.writer import SceneDatasetWriter

scene = T4Scene(
    SceneMetadata("drive_A"),
    np.arange(200, dtype=np.int64) * 100_000_000,
    current_index=0,
    ego=EgoSequence(poses_3d=np.broadcast_to(np.eye(4), (200, 4, 4)).copy()),
)
writer = SceneDatasetWriter(
    "dataset",
    profile={"mode": "range", "grid": {"interval_ns": 100_000_000}},
)
writer.write(scene, name="drive_A")
writer.finish()
```

This structural example has timestamps and stationary ego poses. Real
training and evaluation require the fields declared by their consumers.
`current_index` is the Scene's anchor; it does not distinguish storage modes.
`metadata.json` records that distinction in `profile.mode`.

For new external resources, export the sensor files first, then pass
`SensorResources` as `sensor_resources` to `write`. The writer publishes
`t4scene/manifest.json` and registers it as `scene_manifest`. To reuse existing
resources, pass the `RecordingManifest` returned by `read_recording` instead.
See [external-resource writing](../e2e_devkit/data/t4/README.md#external-camera-and-lidar-resources)
for complete arguments and shared-root handling.

Scene time coverage is recorded in integer nanoseconds. `end_time_ns` is
exclusive: it equals the last stored timestamp plus one nanosecond. The grid's
`interval_ns` is the spacing between rows, not that exclusive-bound increment.

### Generate from selected ROS bags

Use `data.t4.generation.export_windows` for planning decisions and
`export_ranges` for scenario or lap ranges. Supply grouped `Recording` objects
with bag, map, projection, vehicle and ego-shape information, together with
`Decision` timestamps or `Range` bounds. Grouping requests by recording opens
each bag once. These functions use the SDK generator and publish through the
same dataset writer.

Generation requires a sourced ROS workspace containing `t4scene_generation`.
Reading the exported dataset does not reopen the bag. See the
[export example](../e2e_devkit/data/t4/README.md#export-from-selected-recordings).
Generation produces a Dataset index; create each consumer's DataList separately.

## Read Scenes and sensors

`SceneSource` resolves references and returns SDK T4Scene objects. Use a context
manager to release recording, camera and LiDAR handles:

```python
from e2e_devkit.data.t4.references import AnchorRef, RangeRef
from e2e_devkit.data.t4.source import SceneSource

with SceneSource("dataset/index.json", history=31, future=80) as source:
    window = source.read(AnchorRef("drive_A", 50))
    episode = source.read(RangeRef("drive_A", 50, 81))
```

`history` includes the anchor; `future` excludes it. The window above contains
111 rows and has `current_index=30`. Windows use the anchor ego axes. A range
retains its stored axes and includes up to 30 available history rows before
its selected start. At 10 Hz, 81 selected states span 8 seconds; 161 span 16
seconds and 321 span 32 seconds. History is additional context.

For a window dataset, use `source.read(WindowRef(scene_id))` or
`source.get_scene(i)`. For a range dataset, the same method reads the
whole stored range. Sources opened on anchor or range lists resolve that
list's selection. `StoredScene` is the lower-level reader used internally to
retain decoded recording metadata and lazy resource handles.

External images and point clouds are not loaded by default. Request them
explicitly when needed:

```python
from e2e_devkit.data.t4.source import SceneSource
from e2e_devkit.data.t4.stored import SensorRequest

request = SensorRequest(
    cameras={"CAM_FRONT": (0, -1)},
    image_size_hw=(256, 512),
    lidar=(0,),
)
with SceneSource("training_windows.json", sensors=request) as source:
    scene = source.get_scene(0)
```

Sensor steps are relative to the anchor: `0` is current and `-1` is previous.
The devkit resolves external assets and attaches requested arrays to the SDK
Scene. The SDK Scene retains capture times, calibration and availability.
Resource lookup uses `frame_indices[row] + lidar.frame_offset`, so crops retain
original frame indices. Missing observations remain missing. Training loaders
can resolve the same manifest and read files directly through their own pipeline.

## Select data for evaluation or training

All consumer lists use the shared `T4DataList` interface, with typed references.
They have distinct formats because the consuming tasks require different
information. Dataset indexes use `t4_scene_dataset.v6`; DataLists pin the index
path and SHA-256 so a changed dataset cannot silently alter a saved selection.

### Open loop

Create an ordered case list using stored windows or range anchors. Report case
IDs belong to this evaluation list, not the Dataset index:

```python
from e2e_devkit.data.t4.references import WindowRef
from e2e_devkit.evaluation.open_loop.datalist import OpenLoopCase, write_data_list

write_data_list(
    "lists/open_loop.json",
    {"open": "release/open_loop/index.json"},
    [OpenLoopCase("case-1", "open", WindowRef("decision_A"))],
)
```

The resulting `t4_open_loop.v1` list binds datasets and ordered cases. A range
anchor uses `AnchorRef` and a list-level history/future window. Supply the list
as `input.data_list` in the [open-loop config](examples/scene_open_loop.yaml),
set the application's Driver factory, and run:

```bash
t4e2e evaluate-scene-open-loop open_loop.yaml --output-dir outputs/open_loop --launch-ranks 4
```

`input.validate` defaults to `true` for semantic Scene and map-association checks.
Use `input: {data_list: lists/open_loop.json, validate: false}` for datasets already
validated at publication. Index identity, payload hashes and resource checks still
run. The Driver's model-input validation is configured independently.

### Scenario and lap closed loop

Both use the same range-list builder and batched closed-loop entry point:

```python
from e2e_devkit.data.t4.references import RangeRef
from e2e_devkit.evaluation.closed_loop.episodes import build_data_list

build_data_list(
    "release/laps/index.json",
    [RangeRef("drive_A", 30, 81), RangeRef("drive_A", 110, 81)],
).write("lists/lap_8s.json")
```

The `t4_range_list.v1` file selects start rows and row counts. Alternatively,
`EpisodeInterval(scene_id, start_ns, end_ns)` selects half-open timestamp bounds
on the Scene clock. Export sufficient history before the episode starts.
Use the same mechanism for scenario ranges, route intervals or whole laps.
No Scene payload is copied when constructing another list.

`RangeRef` and `EpisodeInterval` take an optional `perception_mode`
(`reproducer` or `replayer`), which the list stores on the span. Name it on
every span or on none.

Set `input.data_list` in the closed-loop YAML. Keep Driver, perception mode,
tracking and judging settings in that YAML; a list whose spans name their
perception mode takes no `simulator.perception_mode`. Explicit range lists already define
episode bounds; omit `simulator.episode_s` and `input.center_stride`.

```bash
t4e2e evaluate-closed-loop closed_loop.yaml --output-dir outputs/closed_loop --launch-ranks 4
```

See [closed-loop job configuration](driver.md#closed-loop-job) for the complete
configuration and termination rules.

### Training

For a range dataset, select anchors directly:

```python
from e2e_devkit.data.t4.datalists import AnchorDataList
from e2e_devkit.data.t4.references import AnchorRef

AnchorDataList.from_dataset(
    "training/index.json",
    [AnchorRef("recording_A", 50), AnchorRef("recording_A", 55)],
    manifest={"temporal": {"history_seconds": 3.0, "future_seconds": 8.0, "hz": 10}},
).write("training_windows.json")
```

The resulting `t4_anchor_list.v1` stores compact runs of anchors and the consumed
temporal window. It can be read by `SceneSource` or by the application's training
sampler and sensor pipeline.

For a recording-directory tree, build a catalog to query vehicles, tags, sensor
availability and holdouts before selecting anchors:

```bash
t4e2e database catalog build --root training --output-dir catalog
t4e2e datalist --catalog catalog --camera-names none --output training_windows.json
```

Catalog discovery scans recording directories containing `t4scene/manifest.json`;
it does not discover arbitrary flat `scenes/*.pb` collections. It registers
existing resources in `catalog/dataset/index.json` without rewriting them.
For flat range datasets, use the direct indexed selection above. See
[training selection](getting-started.md#training-and-validation) and
[catalog queries](architecture/database.md) for filtering and holdout rules.
