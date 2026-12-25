# Traffic-light observations and lane interpretation

Public `TrafficLights` stores original signal groups and elements. Group IDs
identify traffic-light regulatory elements in the supplied Lanelet2 map. Elements
retain color, shape, status, confidence and observation time; they have no
independent stable bulb ID. A Frame can contain several groups, each with several
simultaneous elements. Missing observations differ from observed empty batches.

Public Scenes do not store lane-effective colors or model lane/route tensors.
Those are interpretations of the observations. A signal message is a
partial update (several recognizers can publish the topic, each with its own
groups), so a Scene row holds what its writer stored per group, each element with its own
message time, separate from the Scene grid. Which of those observations counts as a group's
state at a row is the consumer's rule; the devkit's is below.

## Which observation counts

`maps.signals.recognised_lights(scene, row)` (and `lights_at`, which packs the result as one
`TrafficLights` frame) gives each group its state at a row: the latest observation of that group
with a recognised colour (any element whose colour is not UNKNOWN), stamped at or before the
row's time and at most `LIGHT_MAX_AGE_NS` (500 ms) before it. An observation is the elements of
one group that share a stamp; on a stamp tie the later entry wins; an element without a stamp
takes its row's time. A group with no such observation has no state at the row. Rows before the
window's first are not seen. This is the rule of the deployed node's
`ContextInputProvider::select_traffic_signals_at` (same 500 ms bound, the latest recognised
message per group at the frame stamp, ties to the later-received message).

This rule applies only to the data-list green-wait gate (`database/catalog/gates.py`). The closed-loop
red-light judge (`closed_loop/judging.py`), the renderer and the proposal scorer read the Scene's
stored lights as they are.

## Shared interpretation

```python
from e2e_devkit.maps.signals import interpret_lane_signals

signals = interpret_lane_signals(frame.map, frame.traffic_lights)
signal = signals[lane_id]
print(signal.state, signal.is_arrow)
```

`interpret_lane_signal(lane, lights)` handles one native lanelet. The batch
function indexes groups once and reuses selection for shared group/direction
pairs. Pass the union of map and route lane IDs, then gather results in each
feature's row order; repeated route rows use the same lane result.

`LaneSignal` contains lane ID, selected group ID, color, arrow flag and the
selected element's original status. Raw evidence remains in `TrafficLights`.
The per-lane selection is the rule of the deployed node's
`identify_current_light_status` (priority and ties below); the arrow flag and the masked-value
rules are the devkit's own:

- Use the first traffic-light regulatory element in map order (the node does too).
- No mapped group yields `NO_SIGNAL`. A mapped group with no state at the row, or
  with no known colors, yields `UNKNOWN`.
- Ignore UNKNOWN colors. A single remaining element is selected directly,
  regardless of its direction or status.
- With multiple elements, prefer arrows matching the lane direction, then
  circles, then all remaining elements (the node's order). Up-left and up-right are
  single diagonal arrows, not combinations of straight and turn permissions: they do not
  match the straight/left/right priority (the node matches only the exact shape) and do not
  set the arrow flag, while the other arrow shapes, down-left and down-right included, do.
  Raw observed shapes remain unchanged.
- Within that priority, choose the highest confidence at ROS float32 precision;
  ties keep source order (the node's `max_element` takes the first of equals).
  A lane without a turn direction matches UNKNOWN shape, as in the node.
- OFF/ON/FLASHING do not change color selection. The original selected status
  remains available for scoring and display.

ROS elements have concrete values. For public masked arrays, missing colors,
shapes needed for priority, or confidences needed for ranking yield `state=None`
instead of fabricated values. A single candidate does not require confidence;
its missing shape produces `is_arrow=None`, and missing status stays `None`.
Duplicate observed group IDs use the last row, as in a group-ID keyed map.

The interpreter does not encode model tensors or infer legal permission.
The devkit uses its own Python implementation without a ROS runtime
dependency.
Model-specific adapters encode the selected color and arrow flag into tensors.
A model whose tensors have no channel for every state may share one between WHITE and no mapped
signal without merging those meanings in the public contract. Evaluation counts a selected element as a steady light when its
status is ON or UNKNOWN: recorded Autoware recognition leaves every element's
status UNKNOWN, so requiring ON would never find a red-light crossing on recorded
data. OFF and FLASHING are not ordinary red-light crossings, and a missing status
is unresolved. Visualization marks flashing observations with dashed lane lines.

## T4 public assets

A T4 window carries the public `MapData` of the Lanelet2 map its stored
Scene references, preserving original IDs, regulatory elements, lane-to-group
associations and available stop-line geometry. The map resource comes from the
dataset index, or from the recording's header when the index lists none.

The Scene stores no lane or route tensors and no encoded light tensors. A model
that wants lane arrays builds them from the public map with
`maps.lanes.lane_geometry(native, lane_points)`, which gives a loaded map's lanes (centre
lines and bounds, resampled to the caller's point count), and `maps.lanes.lane_bound_types`
for a lane's bound line types. They do not reconstruct or alter public map geometry, route IDs or
signal groups.

Public T4 traffic lights come from the recording's `traffic_lights` column
(`t4scene/scene.pb`). The Scene writer fills it from the signal messages of the recording: each
Scene row holds the groups of messages stamped at or before its time and not too old, each group
from its latest such message, and each element keeps its own message's time. A row without such
a message is unavailable. Without the column the block is unavailable.

## Simulated traffic lights

A closed-loop job with `traffic_lights: {name: cycles, params: {seed: 0}}` puts fixed-time signals in place of the recorded ones. They
run on the simulation's clock whichever recorded frame the ego is served, so a red light turns green for an ego that waits at it. The
Driver and the red-light judge see the same lights, and `t4e2e visualize --rollout` draws them from the trace. Stop lines up to 60 m
apart, directly or through others between them, form a junction. Its lights whose lanes run along one axis are green together, the axes
one after the other, with yellow and all-red times between them. One seed gives one timing per map. The Scene needs its map. A light
without a stop line has no signal then, whatever the recording says. `mining.label` needs the recorded lights and refuses these.

The recorded agents went by the recorded lights and do not answer the simulated ones: they may drive through a red light or wait at a
green one, so a collision with one of them needs a look before it counts against the planner.

`e2e_devkit.sim.traffic_lights.SignalCycles` gives the same signals without a recording, for a simulation of its own:

```python
import numpy as np

from e2e_devkit.maps.signal_approaches import signal_approaches
from e2e_devkit.sim.traffic_lights import SignalCycles

cycles = SignalCycles(signal_approaches(map_data), worlds=4, rng=np.random.default_rng(0))
colours = cycles.states(
    np.array([0, 100_000_000])
)  # [world, time, light] of SignalState, lights as in cycles.group_ids
```

To add another kind of control, write a function of its parameters that returns a `LightSource`, as `cycles` does, and list it in
`TRAFFIC_LIGHTS`. A rollout asks it for a map's lights once per episode, then for their states every tick.
