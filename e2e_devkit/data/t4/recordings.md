# Read converted T4 recordings

A converted T4 recording directory holds its Scene in `t4scene/` (`manifest.json` and
`scene.pb`), with camera images and LiDAR sweeps in the files beside it (`data/`).
[`StoredScene`](stored.py) reads such a directory, or a dataset's Scene file, a
window of rows at a time. [`SceneSource`](README.md) is the one
source to open: it reads a Scene index or a data list and returns public `T4Scene`
windows or continuous ranges. The model owns tensor preparation. See
[dataset preparation](../../../docs/getting-started.md) for conversion, catalog
construction and data-list generation.

## Windows

A window is rows of the stored Scene, which lie on its fixed grid: `history` rows up
to and including the anchor's row, and `future` rows after it. Its geometry is
expressed in the axes of the current ego (`reanchor`), and the ego is read whatever
fields are requested. A data list names the anchor as a row of the Scene, and that
row is the current row. A window that does not fit the stored rows
raises `WindowError`.

## Open a data list

```python
from e2e_devkit.data.t4.source import SceneSource

with SceneSource("windows.json", history=31, future=80) as source:
    if len(source):
        scene = source.get_scene(0, fields=("ego", "annotations"))
        print(scene.scene_metadata.scene_id, scene.timestamps_ns.shape, scene.current_index)
```

`history` counts the current row: the example has 111 rows and `current_index=30`.
Both default to the anchor list's `temporal` window. A window's Scene ID is
`<recording>@<frame>@<version>` (`data/window_id.py`): the Dataset registers the
recording's Scene ID and original frame numbers. The version is the first 12 hex
characters of its registered content identity. For a plain Scene payload this is
its SHA-256; a recording with external sensors uses the manifest-and-pack identity.
The Dataset index, rather than a list root, locates the payload and sensor files.

A training data list (`t4_anchor_list.v1`) fixes a v6 dataset index and selects
(recording ID, Scene row) addresses as a recording table plus half-open runs.
The dataset registers the existing Scene, map and sensor files. The published
catalog writes this index during its scan. Lists carry temporal and selection
settings separately. Generate lists through the supported command:

```bash
t4e2e datalist --catalog ./catalog --camera-names none --output windows.json
```

Use `t4e2e datalist --help` for selection options and the
[getting-started guide](../../../docs/getting-started.md) for catalog-based selection.
`AnchorDataList.with_center_stride` thins a list on the Scene's row grid; it cannot invent missing anchors.
The list pins its Dataset index by SHA-256. By default, opening an anchor Source
also checks the selected recordings against their registered identities: payload
SHA-256 for plain Scene files, or manifest content and pack size for recordings
with external sensors. Rebuild a stale Dataset/list if these disagree.
`verify_scenes=False` skips this startup drift check; it does not disable the
Dataset-index pin or the payload SHA-256 check when `StoredScene` opens a Scene.
An unchanged index is not proof that its payload files are unchanged.

Gates in [`gates.py`](../../database/catalog/gates.py) decide which rows may be anchors when a list is built:
route start per scene, green-light waits, post-goal rows and camera rows.
`database.catalog.selection.candidate_rows` gives the rows a window of the requested size fits
around, and `database.catalog.selection.select_scene` applies the gates to one recording.

`fields=()` requests structure only; omitted fields request every supported public
block, subject to the sensor request and data availability.
Public traffic_lights come from the Scene's traffic-light column
([rules](../../../docs/traffic-lights.md)). Without it the block is unavailable.

A Scene stores an absent destination as `goal_poses_3d=None`; within a populated
goal column, a missing transform has all 16 entries masked. A partially masked
transform fails Scene validation. A reached goal at `(0, 0)` with a unit heading
remains present.

## Sensors, coordinates and lifetime

Sensors are not read by default. Pass a `SensorRequest` to the source to read the
images and sweeps of the rows it names; an agent declares what it needs as a
`SensorRequest` (its `sensors` property):

```python
from e2e_devkit.data.t4.source import SceneSource
from e2e_devkit.data.t4.stored import SensorRequest

request = SensorRequest(lidar=(0,))
with SceneSource("windows.json", sensors=request) as source:
    if len(source):
        scene = source.get_scene(0, fields=("ego", "lidar"))
```

`SensorRequest` camera keys are channel names of the Scene's cameras (`image_size_hw` sets the
images' size). Each camera and the LiDAR name their own steps relative to the current
row (`0`; `-1` is the row before), e.g. `tuple(range(1 - history, 1))` for every row
of a window. Requested sensors still require their backing resources: a row without
its own sweep or image carries none.

Window geometry uses the anchor ego reference frame. Source preserves observation
clocks and validity masks; a window of the expected length does not establish that
all model/evaluator inputs are valid. See the [frame and Scene contract](../../../docs/frame-scene-contract.md).

Use a context manager or close(). `scene_cache_size=4` keeps that many recordings
open by default (at least one). Recordings are process-local, excluded from pickled
state, and should not be shared across concurrent threads. Public arrays already read
remain usable after close; further reads/materialization require an open Source.

## T4 taxonomy and public sample tags

Pass tag sets to the source (`SceneSource(..., scene_tags=read_tag_sets(dir))`).
A window carries, as `SceneMetadata.tags` (`key:value`), the tags of the intervals that
hold its current row, from the sets whose `vehicle_id` is the recording's own
`SceneMetadata.vehicle_id`.

Duplicate exact labels are removed. Catalog/metadata fields keep their original bare
values; OSM map attributes are a separate concept.

Use T4 catalog and data-list selection tools to filter datasets before materializing
Scenes.
