# Frame and Scene API

A `T4Scene` contains observations for a time interval; a `T4Frame` is a view of
one row in that interval. Use scene columns for batch processing and frame views
when a consumer needs one timestamp. Obtain a scene from a
[T4 source](getting-started.md#3-read-scenes) or a Scene built from a [ROS 2 bag](getting-started.md#reading-ros-2-recordings)
before using the examples below. `source` is an open source and `index` is a valid
sample index.

The installed `t4scene` package provides the Scene, Frame and observation types. [T4Scene Python API](https://github.com/tier4/T4Scene/blob/main/t4scene/python/README.md)

## Read columns or a single-time view

T4Scene stores a bounded interval as arrays, not a prebuilt list of Frames.

```python
scene = source.get_scene(index)
current = scene.current_index
history_times = scene.timestamps_ns[: current + 1]
future_times = scene.timestamps_ns[current + 1 :]

if scene.ego is not None and scene.ego.poses is not None:
    poses = scene.ego.poses  # [T,3], x/y/yaw
    future_poses = poses[current + 1 :]

frame = scene.frame_at(current)  # lightweight view, no IO
objects = frame.annotations  # None, empty, or available object rows
```

EgoSequence stores optional motion columns and shared vehicle shape.
ObjectSequence packs Box, Cylinder and Polygon groups independently,
with per-group time offsets and shared batch availability. Each group owns its
object attributes; UUIDs associate identities across groups and time. Consumers with box-only
inputs project all three groups to boxes with `annotations_to_boxes()` in
[`data/annotations.py`](../e2e_devkit/data/annotations.py); the group types are in the
[SDK](https://github.com/tier4/T4Scene/blob/main/t4scene/python/t4scene/data/objects.py).
TrafficLightSequence packs raw signal groups and elements with group offsets
and observation availability. Maps/routes and sensors are aligned references.
The `goal_poses_3d` column stores a goal-to-Scene transform at each row.
Use `scene.goal_pose_3d` for the goal at the anchor.
The optional `start_poses_3d` column holds route start-to-Scene transforms.
Use `scene.start_pose_3d` for the start pose at the anchor.
An absent goal field is `None`; missing observations in a populated goal column
are masked. A goal at `(0, 0)` remains a present observation with a unit heading.

The Scene-to-world transform is `global_origin_3d` (4 × 4). MapData has its
own reference frame. `timestamps_ns` contains a fully known, strictly increasing,
equally spaced integer-nanosecond grid. The Source chooses its anchor `t0` and
positive integer interval `step_ns`, with
`timestamps_ns[i] = t0 + (i - current_index) * step_ns`. No global rate is imposed.
A reference topic can select the anchor. Future slices exclude current.
Component times describe the data represented by each
component and may differ from its row; see [Component timestamps](#component-timestamps).
See the [T4 reader guide](../e2e_devkit/data/t4/recordings.md) for converted recordings.

A Scene prediction starts at the Scene anchor time. Its `PlanningOutput`
must use the Scene interval (`interval_ns`); a model adapter explicitly resamples other output
rates. Prediction targets continue along the grid beyond the last stored row,
so inference does not require future GT. At least two Scene rows are needed to
infer the interval, even if both are history/current observations. Ego GT is
interpolated using ego reference times; prediction coordinates use the ego pose
at the Scene anchor, interpolated when necessary. Reading `future_poses` directly
only slices observations. Use `future_plan(scene, count, interval_ns)`
to obtain GT at the prediction's sampling times.
All Scene evaluation entry points, including NAVSIM and batched displacement,
use this contract. GT availability limits evaluation, not inference duration.

`scene.slice_time(start, stop)` returns the contiguous `[start, stop)` window.
Bounds are nonnegative integers and must include the current row; the returned
`current_index` is rebased. It slices columns directly, rebases packed object
and signal offsets, and shares the map and registration.
A nonempty `model_data` requires an explicit
`slice_model_data(payload, start, stop)` callback, even for the full interval.
The callback returns the new payload or `None` to discard it, without mutating
its input. Empty/absent payloads pass through without calling the callback.
The public slicer does not interpret model keys or guarantee leakage prevention.
Arrays are shared read-only by convention. Slicing does not validate or resample
the original window. For history-only inference, a model adapter can select
`scene.slice_time(scene.current_index - history_steps, scene.current_index + 1,
slice_model_data=lambda data, start, stop: None)`
and validate only that view, leaving the original future GT available to evaluators.

Use `scene.reanchor(origin)` to express dynamic geometry around a planar
`[x, y, yaw]` origin in the current Scene axes. The default origin is the
current ego pose. The closed-loop simulator supplies the simulated ego pose.
For Scenes with model data, the callback receives the payload and the
old-to-new 4×4 transform. The model owner can update or discard the payload.
[T4Scene coordinate transforms](https://github.com/tier4/T4Scene/blob/main/t4scene/python/README.md)

## Component timestamps

A component timestamp is the time the accompanying data represents, not its row's time;
the rules are in the [SDK](https://github.com/tier4/T4Scene/blob/main/t4scene/proto/README.md#numeric-data-presence-and-time).
Never fill an unknown component time from the Scene row. When every ego time is absent,
evaluation treats the Scene times as the poses' times.

## Select work explicitly

```python
scene = source.get_scene(index, fields=("model_data",))
# A compatible model adapter can use prepared tensors directly.
```

Selection keys are ego, annotations, map, route, traffic_lights, cameras, lidar,
goal, start and model_data. Time, identity and coordinate registration are structural.
Default selection requests supported blocks; sensor configuration still controls
decoding. None after requesting a block means unavailable. Empty collections mean
an observed empty result; masks preserve partially missing values.

## Constructing data

Sources should construct aligned columns directly. Small producers can use `T4Scene.from_frames(metadata, history, future_frames=...)`.
History must include current and future excludes it. The helper packs dynamic
arrays and requires shared coordinates and strictly increasing, equally spaced
Frame reference times; it does not resample them and is not the high-throughput source path.
The frames/future_frames properties create Frame views on access. Prefer columns for bulk calculations.

Views share arrays and are read-only by convention. Simulator output uses new
arrays for changed state and clears stale model_data. Source-owned model payloads
are interpreted only by compatible adapters or explicitly specialized evaluators;
public data classes contain no model conversion methods. Integer semantic labels
use `t4scene.taxonomy.PerceptionLabelV1` and `t4scene.data.ego.TurnIndicator`.

A driver's observation (`drivers.contract.observation`) is the window's rows through
the current one, with the EgoSequence columns sliced to match. Single-time consumers can request an EgoStatus view.

## Object categories

`Objects` stores the public `PerceptionLabelV1` values (`t4scene.taxonomy`) on each
geometry group's `labels` column; the
[SDK](https://github.com/tier4/T4Scene/blob/main/t4scene/proto/README.md#object-labels-and-perception-output)
defines the vocabulary. An explicit `UNKNOWN` is an observed classification; a missing or
masked label means classification is unavailable. Protobuf datasets store the values
directly ([Protobuf datasets](../e2e_devkit/data/t4/README.md#object-categories)).
The scorers' mapping of categories to kinds is in
[Scene open loop](scene-open-loop.md#objects-used-in-proposal-scoring).

## Model-owned data and missing public observations

`model_data` is an optional dictionary a model's own source or adapter fills; the SDK defines
the container and its Protobuf transport. The devkit defines no key layout, builds no
`model_data`, and its driver observations (`drivers.contract.observation`) carry none.
`SceneSource` returns a stored window's dictionary as it was stored; a model adapter
that reads it opts in through `slice_model_data`, see
[adapter input and output contracts](driver.md#adapter-input-and-output-contracts), and
[track preprocessing](scene-track-preprocessing.md) refuses a Scene that holds one.
Generic evaluators consume public fields, never opaque prepared tensors.

There is no way to fill a Scene afterwards: get it again with the fields.
T4 signal observations come only from the Scene's recorded traffic-light column.

## Shared maps

Devkit dataset readers return one `MapData` for the interval when a map is
available. Every `scene.frame_at(i).map` shares it. The `lanelet_map` holds native
Lanelet2 geometry. Routes and signals refer to IDs in that map. Consumers
must not mutate shared geometry. `T4Scene.from_frames` requires the same map
instance on all Frames (or all `None`); Sources load one map before
Scene construction. `scope="local"` describes a supplied subset; it does not
guarantee complete topology or signal associations.

Original signal groups have explicit regulatory-element IDs in `TrafficLights`.
They are not aligned by model tensor row position. Lane interpretation is a
shared consumer calculation and is not stored in the public Scene. See
[Loading maps](#loading-maps) and the [signal contract](traffic-lights.md).

The dataset stores map geometry separately from each Scene. The T4Scene codec
can decode a standalone Scene to a `MapReference` when the corresponding resource
is unavailable. [T4Scene map exchange](https://github.com/tier4/T4Scene/blob/main/t4scene/python/maps.md)

## Loading maps

A Scene carries a `MapReference`; the resource it names sits in the dataset's map store and is
read with the SDK's `MapResourceStore` (a caller-owned bounded cache; processes do not share
native objects). Converting an original Autoware map (OSM and `map_projector_info.yaml`) into a
resource is the SDK's `t4scene.autoware.load_autoware_map` plus `MapResourceStore.export_map`.
The devkit registers Autoware's regulatory elements (`t4scene.autoware.register_regulatory_elements()`) before it decodes a stored Scene's map resource.

Feature-tensor crops
never become public maps. `MapData` pickles for worker processes using simple-lanelet2's
format, so both ends need compatible versions. Planar scoring reuses geometry per map; see
[maps](../e2e_devkit/maps/README.md).
