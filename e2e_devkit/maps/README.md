# Maps

`e2e_devkit.maps` is the one place that reads a Lanelet2 map. Only these modules touch Lanelet2
native objects (layers, lanelets, line strings, attributes); the rest of the package gets numpy
arrays, IDs and shapely geometry (`tests/test_import_boundaries.py` enforces it). Code outside
passes a Scene's `MapData` (or its frame, for the frame-window readers) into a `maps` function and
never dereferences `data.lanelet_map` itself. Map resources (encoding, storage, decoding) belong to
T4Scene.

A function belongs here when it reads the map, or knows how the map is registered to a Scene.
Pure math on arrays belongs in [`geometry/`](../geometry/README.md); thresholds and rules stay
beside their callers.

## Conventions

- **Points are map-frame `(P, 3)` arrays** (x, y, z, float64, metres), as `native.points` returns
  them. A caller that needs the plane takes `[:, :2]`. A missing lanelet gives an empty `(0, 3)` line.
- **Readers take `data: MapData`.** The per-map caches (below) key on `data.lanelet_map`, so every
  registration of one native map shares them.
- **Cached results are read-only by convention.** Do not mutate a published map or a shared result.
- **Frame-window readers** (`frame_lines.py`) take the frame, the `EvaluationMapGeometry` of its map
  and the transform from map axes to the anchor's planar axes, and return points in those axes.

## Two lane representations

| Representation | Where | Used by | Why |
| --- | --- | --- | --- |
| Native outlines, bounds and centrelines, as the map draws them | `lanes.lane_outlines`, `route.route_centerlines`, `route.route_bounds`, `queries.MapQueries.lane_polygons`, `lane_queries.lane_edges` | EPDMS map scoring, side-contact lanes, route labels and gates | exact geometry: areas, containment and lengths must not move |
| Lanes resampled to `LANE_POINTS` points per bound and centreline | `lane_index.EvaluationMapGeometry.lanes`, `lanes.lane_geometry` | behavior evidence, the renderer, vector-map model inputs | one fixed shape per lane, so lanes stack into arrays and tensors |

They are not interchangeable: on real maps the resampled bounds stay within 35 mm
(99th percentile) and 0.33 m (worst) of the native ones (see `LANE_POINTS`). A consumer reads
its representation through the one entry above and does not convert between them.

## Per-map caches

`native.per_map` keeps the last `MAP_CACHE_SIZE` (10) results per function and arguments, keyed on
the native map, so a short Scene and a long recording on the same map share them and advancing the
current row or changing the Scene origin rebuilds nothing. Workers do not share caches across
processes. Caching trades retained memory and first-use preparation for lower repeated-evaluation
cost; it does not reduce native map loading time. Route membership and signal observations are
selected from each Scene and are never cached with the map.

Cached per map: `queries.map_queries` (shapely geometry), `lane_queries.lane_edges`, `lanes.lane_successors`,
`lanes.lane_neighbors`, `borders.border_lines`, `lane_index.evaluation_map_geometry` (also per
elevation policy), `proposal_score.map_geometry.static_map_geometry` and the uploaded scoring tensors
(also per device and dtype), and `yield_crossing.targets.map_crosswalks`. `signals.traffic_light_group_ids`
caches per native map for as long as the map lives.

Planar scoring uses a fixed coordinate system of the shared map: the centre of the drivable bounds is
subtracted once in float64 before the scoring tensors (float64 on every device) are prepared;
each evaluation moves the predicted poses and Scene annotations into those axes. Tilted
registrations, reflected XY registrations and maps without drivable geometry use an
elevation-aware projection into the evaluation plane instead: a tilt is not a planar rigid change
of coordinates. Unknown annotation elevation stays unknown and does not affect observed XY collision
evidence. A long Scene's map must hold the geometry its consumers need throughout the recording.

## Modules

| Module | Functions |
| --- | --- |
| `native.py` | `points` (a native polyline as `(P, 3)`); `attribute`; the type vocabularies `BORDER_TYPES`, `AREA_SUBTYPES`, `CROSSWALK_SUBTYPE`, `TRAFFIC_LIGHT_SUBTYPE`; `per_map`, `MAP_CACHE_SIZE`. Only `maps` imports `points` and `attribute` |
| `frames.py` | how a map sits in a Scene: `origin_matrix` and `map_to_frame` (registration matrices), `require_planar` (refuse a tilt without observed elevation), `project_points` (native XYZ to frame XY), `ego_transform` (the current ego pose as a matrix) |
| `route.py` | `route_centerlines` and `route_bounds` (native lines by lanelet ID, in route order; empty for a missing lanelet); `route_ahead` (the road ahead of a pose along ordered polylines); `route_lane_ids`; `route_segments` (a route's segments as plain lanelet and preferred-lanelet IDs) |
| `lanes.py` | what a lane is and its geometry: `is_lane` (the one definition of a lane) and `native_lanes` (the map's lanes by it, which every lane reader takes), `lane_geometry` (resampled bounds and centre lines), `lane_bound_types` (bound codes in `LINE_TYPES`), `resample`; and their membership and topology: `missing_lane_ids` (IDs absent from the map), `lane_successors` (lanes whose bounds start where one's end), `lane_neighbors` (same-direction lanes sharing a bound), `lane_outlines` (native lane polygons) |
| `lane_queries.py` | `lane_edges` / `LaneEdges` (the lanes packed as polygon edges and centreline segments, once per map); on them `lanes_containing` (every point–lane pair with the lane's heading there, `LaneHits`), `lanes_near` (lanes within a distance of a ring: candidates from `lane_index.EvaluationMapGeometry.near_lanes`, exact distances here), `lane_centres_beside` (how close each lane's centreline comes to a box's axis, and its heading there), `lanes_union_outline` (the outline of the union of some lanes). A module apart from `lanes.py`, which the data layer imports without torch or shapely |
| `lines.py` | `crosswalk_rings` (crosswalk outlines); `area_rings` (outer and hole rings of the drivable areas) |
| `borders.py` | `border_lines` (road-border and curbstone lines, one native read per map); `border_segments` (their two-point segments in the Scene's world frame); `border_heights` (the height of the middle of each of those segments) |
| `batch_borders.py` | `BatchBorders` (each row's road-border segments near its route, on its road level with `levels`; `near`, the nearest of them around poses and the points they are judged along, in each pose's frame, all of them or with `within_reach` only as many as can meet a footprint); `SAME_LEVEL_M`, `SAME_LEVEL_GRADE` (the road-level thresholds of the closed-loop judge, label repair and the ego shift) |
| `signals.py` | `traffic_light_group_ids` (the map's traffic-light regulatory IDs); `interpret_lane_signal(s)` (a lane's light by Autoware's selection rules); `select_element`; `recognised_lights`, `lights_at` (the lights a Scene row observed); `LaneSignal` |
| `signal_approaches.py` | `signal_approaches` (where the lights stop traffic, and its heading there); `SignalApproaches` |
| `queries.py` | `MapQueries` / `map_queries` (shapely lane, area and border geometry; drivable-area cover of many footprints in one call, border-clearance and red-light-crossing queries); `exterior_rings` / `ring_parts` (a polygon as hole-free rings, repaired and moved by an offset: the shapely repair the scoring map is built from, once per map for a static registration and on every call for a tilted or reflected one); `frame_footprints`; `drivable_compliance`, `traffic_light_compliance` |
| `lane_index.py` | `EvaluationMapGeometry` / `evaluation_map_geometry` (the lazily resampled lanes with spatial queries: `near_lanes`, `lane_rows`, `bound_types`, `nearby`); `within_window` (which lines meet the window); `LANE_POINTS` |
| `frame_lines.py` | the map's lines near an anchor in its planar axes: `road_borders`, `road_border_parts`, `stop_lines`, `route_stop_lines`, `intersection_areas`, `crosswalk_outlines`; `pack` (ragged lines as one padded array) |
| `resources.py` | `read_map_resource` (a map resource file, checked against its SHA-256) |

`tests/test_import_boundaries.py` lists any native read outside this package.
