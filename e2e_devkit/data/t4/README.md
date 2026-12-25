# T4Scene dataset reference

For storage concepts and end-to-end creation, reading, training and evaluation
examples, start with the [dataset guide](../../../docs/datasets.md). This page
describes the Python APIs and file formats.

Each dataset has **one generation profile** in `metadata.json`. Its
`profile.mode` applies to every Scene in the dataset. Use separate datasets
for windows and ranges, or for different sampling grids or observation policies.
An open-loop list can select from several datasets.

Each `.pb` under `scenes/` contains an SDK T4Scene. Scenes can carry optional
model-owned input arrays in `model_data` and share Lanelet2 map resources.

```text
dataset/
  metadata.json
  index.json
  scenes/000001.pb
  maps/<resource-sha256>.pb
```

The devkit uses [T4Scene](https://github.com/tier4/T4Scene) for Scene records and Protobuf. The optional `start` field selects row-aligned route start poses. Ego records can also carry position covariance when supplied. Lanelet2 is
needed when reading map fields. Map resources use OSM or a simple-lanelet2
binary snapshot in local metre coordinates. The Source selects the decoder from
each resource. Each process restores a map on first use and retains up to ten
maps by default. Evaluation tools may independently cache derived geometry in memory.

## Choose the stored unit

The SDK exporters save the full generation profile. These excerpts show the
settings a reader uses to interpret each dataset.

| Dataset | `profile.mode` | `profile.grid` | `profile.observations.visibility` |
| --- | --- | --- | --- |
| Precomputed decisions | `window` | `{"interval_ns": 100000000, "history_steps": 36, "future_steps": 80}` | `decision_snapshot` |
| Continuous recordings | `range` | `{"interval_ns": 100000000, "reference_input": "odometry"}` | `all_observations` |

At 10 Hz the example window has 36 preceding rows, the current row and 80
following rows. Ranges may differ in length. The reader uses `interval_ns` and
each Scene's actual start time to locate rows without decoding the Protobuf.

| Consumer | Generator call | Stored unit | Reader |
| --- | --- | --- | --- |
| Open-loop inference | `build_recorded_window(anchor, scene_id)` | One window per decision | `source.get_scene(i)` |
| Scenario replay | `build_range(scene_id, start_ns=lo, end_ns=hi)` | One bounded range per scenario, including available history | `source.get_scene(i)` |
| Lap replay | `build_range(recording_id)` | One long range per drive, shared across routes | `source.get_scene(i)` |

An open-loop list can also select rows from existing scenario or lap ranges.
The reader slices the aligned observations stored by the generator. Late observations
may be visible in a range even when the vehicle had not received them at decision time.
See [window selection and visibility](../../../docs/scene-open-loop.md#choose-a-stored-window-or-a-row-in-a-range)
before comparing against online decisions.

## Export from selected recordings

Selector chooses the input bags, map files, vehicle parameters, decision times and
intervals. [Generation](generation.py) uses the installed SDK window and range
presets as they are; from SDK v1.1.0 on they keep each traffic-light group for up to
300 ms. Explicit profiles keep their own limits. To change the age limit of an
existing dataset, export it again from the recordings.

Re-exporting can change scores even for the same trajectory. Closed-loop
`red_light_violation` uses the lights in the frame served at the crossing.
EPDMS `traffic_light_compliance` uses the lights at the prediction anchor.
For example, a red report from 250 ms earlier can now count at a crossing
where the 200 ms profile left the signal unknown. Use the same export when
comparing planners.

Source the ROS workspace containing `t4scene_generation` before exporting.
Specify `profile=Path(...)` to use a matching map-frame profile. Pass
`box_expansion=LEGACY_VEHICLE_BOX_EXPANSION` from the SDK only for recordings
that require the historical mirror expansion.

```python
from pathlib import Path

from e2e_devkit.data.t4.generation import (
    Decision,
    Range,
    Recording,
    export_ranges,
    export_windows,
)
from e2e_devkit.evaluation.closed_loop.episodes import EpisodeInterval, build_data_list
from e2e_devkit.data.t4.references import RangeRef, WindowRef
from e2e_devkit.evaluation.open_loop.datalist import OpenLoopCase, write_data_list

# Supply an SDK EgoShape and measurement-clock timestamps from the selection.
recording = Recording(
    "drive", Path("bag"), Path("map.osm"), Path("map_projector_info.yaml"), vehicle_id, shape
)
windows = export_windows(
    [(recording, [Decision("decision", anchor_ns)])],
    Path("open"),
)
scenarios = export_ranges(
    [(recording, [Range("turn", context_start_ns, context_end_ns)])],
    Path("scenarios"),
)
laps = export_ranges([(recording, [Range("drive")])], Path("laps"))

write_data_list(
    "lists/open.json", {"open": windows}, [OpenLoopCase("case-1", "open", WindowRef("decision"))]
)
build_data_list(
    scenarios,
    [
        EpisodeInterval("turn", episode_start_ns, episode_end_ns),
    ],
).write("lists/scenarios.json")
build_data_list(
    laps,
    [
        RangeRef("drive", 30, 81),
        RangeRef("drive", 200, 81),
    ],
).write("lists/routes.json")
```

Group requests by recording so the generator opens each bag once. With
`workers` greater than one, call the exporter under a Python main guard.
Each worker writes its own files. The parent publishes the dataset in selection
order after checking the shared map resources. Use a new or empty output directory.
Keep the returned index paths to generate new lists without opening bags again.

## Select cases independently of storage

Each document has an explicit format. A dataset index uses
`t4_scene_dataset.v6`, a compact anchor list uses `t4_anchor_list.v1`, a range
list uses `t4_range_list.v1`, and an open-loop case list uses `t4_open_loop.v1`.
Readers dispatch on this marker. New selection files do not use the dataset format.

All lists extend `T4DataList`. Anchor and range lists bind their dataset index
by relative path and SHA-256. The open-loop list has a table of these bindings
so it can select across datasets.


- [Open loop](../../evaluation/open_loop/datalist.py) resolves each case ID to
  a dataset name, a stored Scene ID and, for a range, a zero-based `anchor_row`.
  Lists can combine datasets. The relative
  index paths and SHA-256 digests travel with the list. Use the list as the
  source in the [open-loop config](../../../docs/examples/scene_open_loop.yaml).
- [Closed loop](../../evaluation/closed_loop/episodes.py) selects half-open
  intervals by timestamp or row. The SDK starts a range on the first odometry
  stamp inside it. Time bounds select the first row at or after each bound on
  that actual grid. No payload is needed to construct this list. Include history
  in the exported context and select only the replay interval. Pass the list as
  `input.data_list`, leaving perception mode and judging rules in the simulator job.
- [Training](../../database/catalog/datalist.py) selects compact runs of anchors from a
  published catalog. See [converted recordings](recordings.md) for sensor packs,
  temporal windows, gates and sampling stride.

For existing SDK Scenes, set the profile once when creating the writer.
The following example assumes that the input Scene is a 10 Hz recording.

```python
from e2e_devkit.data.t4.writer import SceneDatasetWriter

writer = SceneDatasetWriter("laps", profile={"mode": "range", "grid": {"interval_ns": 100_000_000}})
writer.write(scene, path="day/drive.pb")
writer.finish()
```

For an empty export or a single-row window the profile's `interval_ns` can be unknown
(`null`). Supply the original profile to retain its sampling and visibility
settings. If a window profile declares fixed history or future steps, each
window must match them.

## Build a downstream selection

[References](references.py) address data within a dataset. `SceneSource.read(ref)`
returns an SDK T4Scene for each type. All row numbers start at zero.

| Reference | What the reader returns |
| --- | --- |
| `WindowRef("decision")` | The complete stored Scene with its original current row |
| `AnchorRef("drive", 350)` | A window around row 350, in the current ego frame, using the reader's history and future |
| `RangeRef("drive", start_row=350, num_rows=81)` | Rows 350 through 430 in the stored coordinate system, plus requested history before row 350 |

```python
from e2e_devkit.data.t4.references import AnchorRef, RangeRef, WindowRef
from e2e_devkit.data.t4.source import SceneSource

with SceneSource("laps/index.json", history=31, future=80) as source:
    window = source.read(AnchorRef("drive", 350))
    segment = source.read(RangeRef("drive", 350, 81))

with SceneSource("open/index.json") as source:
    original = source.read(WindowRef("decision"))
```

A downstream list subclasses `T4DataList[Item]`, supplies an ordered `rows`
sequence and implements `load(path)` and `write(path)`. The base provides
indexing, iteration and length. A consumer can use a reference directly or
wrap it in a case with its own metadata. For example, `OpenLoopCase` adds a
report ID and dataset name to a `WindowRef` or `AnchorRef`. `RangeDataList`
contains `RangeRef` items. `AnchorDataList` keeps training anchors in compact runs.

### Fixed and variable lengths

`RangeDataList.write` stores one shared `num_rows` when all spans have the same
length. The following list selects two 8-second intervals at 10 Hz. Each interval
contains 81 states and 80 transitions. They share one boundary state. With
`history=31`, the reader additionally returns up to 30 preceding rows as context.

```json
{
  "format": "t4_range_list.v1",
  "dataset_index": "../laps/index.json",
  "sha256": "<index-sha256>",
  "num_rows": 81,
  "spans": [
    {"scene_id": "drive", "start_row": 30},
    {"scene_id": "drive", "start_row": 110}
  ]
}
```

For variable lengths the writer places `num_rows` on each span and omits the
top-level value. The same start can appear with different lengths. Duplicate
spans are rejected. Changing the selection leaves the indexed Scenes untouched.

A span may also carry `"perception_mode": "reproducer"` or `"replayer"`, the
closed-loop perception mode the list selected it for (`RangeRef.perception_mode`).
It does not make a span distinct: the same span cannot appear under two modes.

## Read an exported dataset

Open `dataset/index.json` from an export, or run the writing example below to
create it. Read the first stored anchor without loading maps or sensor data.

```python
from e2e_devkit.data.t4.source import SceneSource

source = SceneSource("dataset/index.json")
try:
    if len(source):
        scene = source.get_scene(0, fields=())
        anchor_ns = int(scene.timestamps_ns[scene.current_index])
        print(scene.scene_metadata.scene_id, anchor_ns)
finally:
    source.close()
```

Request fields such as `{"ego", "map", "route"}` to load
those observations.

With the default `validate=True`, the SDK checks the returned Scene. When the
map and its observations are loaded together, Devkit also checks that route
lanes and traffic-light groups resolve in that map. Use `get_scene` without a field selection to
validate all stored rows. On an unchanged dataset
validated during generation, `validate=False` skips repeated semantic checks.
Wire-format and map-resource integrity checks still apply to the decoded fields.

`fields=None` restores all saved fields. Explicit field selection skips decoding
unrequested blocks, including map loading. Missing saved fields remain absent.
`sample_metadata(index)` reads only the index.

Native consumers can call `source.osm_resource(scene_id)` to read the stored
OSM companion for a window. A window without an indexed companion returns `None`. In a stored-window index, an unknown Scene ID raises
`KeyError`. Recording anchors have no indexed window OSM and return `None`.
`sample_map_resource_ids(index)` returns the primary resource ID and any indexed
companion ID. Two windows with a shared ID use the same published map encoding.
The OSM lookup does not open the window or restore
the Python map.

## Object categories

Protobuf Scene datasets store the public `PerceptionLabelV1` values directly.
Reading and writing preserves labels and their validity masks without a
source-specific category mapping. See the
[public category definitions](../../../docs/frame-scene-contract.md#object-categories).
Mappings from ROS or derived T4 labels happen when constructing the Scene before
serialization.

## Writing

The following minimal example writes a two-row Scene. Run it in a fresh directory. When
exporting a recording, pass the Scenes returned by its Source to the same writer.

```python
import numpy as np

from t4scene import SceneMetadata, T4Scene
from e2e_devkit.data.t4.writer import SceneDatasetWriter

scene = T4Scene(
    SceneMetadata("sample-1", tags=("category:example",)),
    np.array([0, 100_000_000], dtype=np.int64),
    current_index=0,
)
writer = SceneDatasetWriter(
    "dataset", profile={"mode": "window", "grid": {"interval_ns": 100_000_000}}
)
writer.write(scene, name="000001")
writer.finish(metadata={"source": {"type": "example"}})
```

Every writer requires an explicit dataset profile. Its mode describes the stored
Scenes, and its grid must match their timestamps; the writer never infers these
from the first Scene.

The writer validates Scenes and checks that stored route lane IDs and
traffic-light group IDs exist in the attached map. It writes a snapshot as each
Scene's primary resource and a corresponding OSM resource for native consumers.
The SDK encodes both from the same native map. Existing Scene filenames are rejected. Model-specific input preparation belongs to the model adapter.

Recording exporters can call `reference, snapshot, osm = writer.write_map(geometry)`
to publish the same two resources. Store the returned SDK reference on the Scene.
The two paths are relative to the dataset directory. The exporter publishes its
recording manifest after writing the recording.

Tensor Scenes can be passed directly to `write()`. The T4Scene SDK uses detached
CPU values when encoding. The original arrays and graphs remain available, and
serialized bytes remain independent of subsequent buffer updates.
The SDK documents tensor conversion and storage ownership.

## External camera and LiDAR resources

`SceneDatasetWriter.write` is the producer entry point for both sensor-free
Scenes and Scenes with external resources. Image/video exporters and
`write_lidar_pack` produce their files first. The dataset writer delegates
Scene serialization and per-recording manifest publication to one
`recording.write_recording` implementation.

Use `SensorResources` to describe a new recording. The manifest retains the
existing `t4e2e.t4scene.v1` schema at
`<recording_id>/t4scene/manifest.json`. Its Scene path can address a payload anywhere
in the dataset. External resource paths use the dataset storage root.

```python
from e2e_devkit.data.t4.recording import SensorResources
from e2e_devkit.data.t4.writer import SceneDatasetWriter

writer = SceneDatasetWriter("dataset", profile=range_profile)
writer.write(
    scene,
    path="drive/t4scene/scene.pb",
    sensor_resources=SensorResources(
        recording_id="drive",
        lidar_pack="drive/data/LIDAR_CONCAT.pack",
        frames=recorded_frame_count,
        camera_names=("CAM_FRONT_WIDE",),
    ),
)
writer.finish()
```

A cropped window or range can reuse an existing `RecordingManifest` returned by
`read_recording`. Pass it as `sensor_resources`. The writer records its path
without rewriting the manifest. It must belong to the same storage root.
Separate dataset indexes can share this storage root through the writer
constructor's `storage_root` argument.

Crops retain the original `frame_indices`. The storage frame is
`frame_indices[row] + lidar.frame_offset`. The manifest's frame count describes
the recording, not the number of rows in a crop. Missing observations retain
the SDK's empty records. The SDK Scene owns capture times, calibration and
availability. Camera exporters own JPEG/video layout and
`compression_manifest.json`.

`read_recording` parses the manifest for every consumer. `StoredScene` uses it
to resolve resources and retains lazy LiDAR-pack and per-camera/size decoder
caches. `SceneSource.close` releases those handles. Camera registers, catalog
scans and content digests use the same parser. Stored windows materialize only
the frames requested by `SensorRequest`, as range and training windows do.

For parallel export, start in a new staging directory. Give every writer the
same explicit profile and storage root, and give each worker disjoint Scene
filenames. Each worker returns the `(sample, snapshot, osm)` tuples from
`write()`. The coordinator adds these tuples in the intended dataset order with
`include_written_sample(*result)`, then calls `finish(metadata=...)`. Only the
coordinator publishes `metadata.json` and `index.json`; workers publish payloads
and shared map resources without separate indexes.

Before publishing the directory, call `validate_scene_dataset(path)` to check
that the Scene files exist and that each stored OSM matches its paired snapshot.
This verification reads each indexed map. Selector verifies once after all
workers finish, then renames the staging directory to publish the complete
dataset.

## Index format

All new exports use `t4_scene_dataset.v6`. The sample table records file
paths, row counts, timestamps, payload digests and Scene metadata. An optional
`first_frame` identifies consecutive frame numbers. `current_index` records the
actual current row, and `anchor_time_ns` is its timestamp. A zero current row
is valid in either mode.

The index pins the profile with `profile_sha256`. Readers reject missing or
changed profiles and timing inconsistent with the declared grid. The coordinator
publishes the declared profile in `metadata.json`. Earlier dataset indexes must be
re-exported with this writer.

A [range list](#fixed-and-variable-lengths) references the index by relative
path and SHA-256 digest. New training lists select anchors through a dataset index.

When `osm_companions` is present, it maps an indexed snapshot's resource SHA-256
to the OSM resource's SHA-256. The OSM file is `maps/<osm-sha256>.pb`. The
`maps` entry and the Scene's reference still name the snapshot.

To regenerate an earlier dataset, reopen the original [T4 recording](recordings.md)
or ROS 2 bag with the saved data list and sampling settings.
Write the returned Scenes to a fresh directory with `SceneDatasetWriter` and
call `finish()` to publish the index.

```json
{
  "format": "t4_scene_dataset.v6",
  "profile_sha256": "<profile-sha256>",
  "maps": {"<sha256>": "maps/<sha256>.pb"},
  "samples": [{
    "path": "scenes/000001.pb",
    "rows": 3,
    "current_index": 1,
    "sha256": "<scene-sha256>",
    "scene_id": "sample-1",
    "recording_id": "recording-1",
    "tags": ["category:example"],
    "vehicle_id": "vehicle-1",
    "object_annotation_source": "online",
    "anchor_time_ns": 100,
    "start_time_ns": 0,
    "end_time_ns": 201,
    "map_id": "<sha256>"
  }]
}
```

Scene and resource paths are relative to the dataset storage root, which defaults
to the index directory. `map_id` is null for a
Scene without a map, `vehicle_id` null for a Scene that does not name its
vehicle, `object_annotation_source` null for one that does not state who made its
object annotations. `start_time_ns` and exclusive `end_time_ns` describe stored
timestamp coverage; `anchor_time_ns` identifies the current row. Scene IDs are
unique within the dataset. Tags use the common `key:value` convention.
`maps` lists one resource file per map, in the writer's encoding; the SDK checks
its digest when it is read.

Training catalogs register their recordings in a v6 dataset without rewriting
the payloads. The published catalog contains `dataset/index.json` and
`dataset/metadata.json`. Its optional `storage_root` locates the existing
recording tree relative to the index. Each sample names its `.pb` and may name
a `scene_manifest` describing the Scene and its external camera and LiDAR files. A `recording_digest`
retains the recording's existing window identities, including sensor resources.
Map IDs and paths use the same sample and map tables as new exports.

Registration profiles record the known fixed grid and range mode. They do
not invent unknown historical generator settings. Recordings with different
grids require separate datasets. Registration reuses the catalog scan's
already-open Scene and leaves its bytes and sensor files untouched.

`t4e2e datalist` reads the catalog's dataset index and produces
`t4_anchor_list.v1`. Its `scenes` and `runs` select anchors, while the
dataset supplies file, map, sensor and content identities.

```json
{
  "format": "t4_anchor_list.v1",
  "dataset_index": "../catalog/dataset/index.json",
  "sha256": "<index-sha256>",
  "n_scenes": 1,
  "n_rows": 3,
  "temporal": {"history_seconds": 3.0, "future_seconds": 8.0, "hz": 10},
  "scenes": ["recording_A"],
  "runs": [[0, 30, 45, 5]]
}
```

The run selects rows 30, 35 and 40. Python callers with an indexed range dataset
can use `AnchorDataList.from_dataset(index, rows, manifest=...)`.
The `temporal` setting chooses the consumed window independently of the stored range.
Writing and loading a list refuse one with no rows, a repeated row or a centre outside its recording.

Training anchor lists bind a Dataset. Rebuild catalogs that predate Dataset
registration before generating new lists.

```python
from e2e_devkit.data.t4.source import SceneSource
from e2e_devkit.data.t4.stored import SensorRequest

with SceneSource("windows.json", sensors=SensorRequest(lidar=(0,))) as source:
    scene = source.get_scene(0)  # history and future from the list's manifest
```

Use `SceneSource` to read and validate individual Scene contents.
