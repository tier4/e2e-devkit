# Geometry

`e2e_devkit.geometry` is the one home of the devkit's geometry: planar poses, boxes,
segments, polylines and polygons, and the 3D rigid transforms of sensor and object
poses (`matrix_points`, `box_corners_3d`). Every
operation has exactly one implementation here. It is written in torch, batched over
any leading shape and safe to run on the GPU. Simulation, evaluation,
scoring and visualisation call these functions; they do not carry their own copies.

## What belongs here

A function belongs here when it is pure math on positions, headings, shapes or
lines and does not need to know where the numbers came from:

- angles: wrapping, yaw ↔ `[cos, sin]` heading, quaternion yaw;
- frame transforms: rotating vectors, moving points and poses between a frame and
  the frame of an origin pose, 4×4 planar matrices;
- oriented boxes: corners, box overlap, box-to-box clearance, point-to-box signed
  distance, box-to-polyline (road border) distance, lateral room to segments;
- polygons: ray crossings and point-in-polygon over edge lists, segments against rings,
  ring areas and self-intersection;
- segments: point-to-segment projections and distances, the nearest segment, offsets
  from it, segment intersection and crossing parameters;
- polylines: arc lengths, thinning, projecting points onto a chain of segments,
  interpolating values at arc lengths.

A function does **not** belong here when it reads a scene, a frame, a
T4 box row, a config or a threshold. Keep that layout or policy code beside its
caller and let it call this package. Examples that stay outside:

- `sim/batched/poses.recenter` (walks the model-input batch keys), `recorded_path_deviation`
  (recorded-path policy);
- vehicle models and controllers (kinematic bicycle, LQR): they move a car, they use
  geometry but are not geometry;
- the open-loop metrics, which decide what a clearance or offset means.

One exception: the ego box. Poses are at base_link, the rear axle projected on the ground
(x forward, y left, z up), and the box reaches `base_link_to_front` ahead of the pose.
`boxes.ego_shape_row` and `boxes.ego_box_params` read an SDK `EgoShape` for it, and
`boxes.ego_box` the same row as a tensor (the `ego_shape` `[base_link_to_front, length,
width]`): the single place of that convention. A shape must state `base_link_to_rear_axle` as 0: an unstated one is unknown, another value is refused.

Two thresholds are named once, in `segments.py`: `MIN_SEGMENT_M` (a segment this short has no
direction; two points this close are one) and `PADDING_NORM` (a coordinate row this small is
padding).

The package imports only `torch`, `math` and, in `arrays.py` and `transforms.py`, `numpy`, never
another devkit package, so every layer can depend on it without import cycles.

## Modules

| Module | Functions |
| --- | --- |
| `angles.py` | `wrap_angle` → `[-pi, pi)`; `yaw_to_cos_sin`, `cos_sin_to_yaw`; `turn` (signed angle between two headings); `unwrapped_yaws` (continuous yaws for vehicle models); `unwrap_yaws` (`numpy.unwrap` of a yaw sequence); `quaternion_to_yaw` (`[x, y, z, w]`); `matrix_to_quaternion` (3D rotation matrices to unit quaternions); `yaw_to_quaternion` (planar rotations about +Z to unit quaternions); `xy_yaw_to_xy_cos_sin` / `xy_cos_sin_to_xy_yaw`, only for data formats that store `[x, y, yaw]` |
| `transforms.py` | `unit` / `unit_poses` (unit headings, a zero heading faces +x); `rotate` (optionally inverse; also composes headings); `to_local` / `to_world` for points; `pose_to_local` / `pose_to_world` for poses; `columns_to_local` (rows whose given column pairs are points and direction vectors, such as model-input lanes and poses, moved into frames; other columns kept); `planar_matrix` (4×4 transform of a pose: planar, or at given heights standing on the ground of given up axes, the forward axis on that ground along the heading seen from above) and its inverse reading `matrix_to_pose`; `on_ground` (a planar vector as the 3D vector on the ground of an up axis with the same components seen from above); `is_planar` (whether 4×4 registrations keep height out of the plane); `frame_square_bounds` (the map-axes box that bounds a square around each frame) |
| `arrays.py` | `float64` (numpy, read-only arrays included, to a float64 tensor), the conversion a numpy caller makes at its data boundary |
| `boxes.py` | `enclosing_boxes_at_yaw` (tight boxes of packed polygon footprints at their measured headings); `box_corners`; `box_corners_3d` (the footprint at the bottom and top faces); `ego_shape_row` and `ego_box_params` (an `EgoShape` as `[base_link_to_front, length, width]` and as the centre offset, length and width of its box); `ego_box` (the same box of that row as a tensor, the `ego_shape` row); `ego_box_centres` (the poses of that box's centre at base_link poses, and back); `boxes_intersect` (overlap or touch, by separating axes: the cheap contact test) and `box_clearance` (the same axes, plus the gap when apart: negative by the penetration depth when overlapping, exactly 0 when touching); `grouped_box_clearance` (the smallest `box_clearance` of each group over a list of box pairs, in chunks of `PAIR_CHUNK`: the agent checks of joined futures in `data.augmentation.ego_shift` and closed-loop label repair); `boxes_near` (whether two boxes' circumscribed circles come within a distance: the cheap pre-test that drops far pairs before `box_clearance`, never missing a close one); `box_point_distance` (signed, negative inside); `box_border_distance` (to border polylines, signed as `box_clearance`: negative by the separating-axis penetration depth when a border crosses or enters the box, whether or not a border point is inside it; each segment's gaps on the box's two sides and on its own normal in closed form in the box's frame); `box_lateral_room` (how far a box can slide along its own lateral axis before touching segments alongside it, in closed form) |
| `polygons.py` | `ray_crossings` (whether the +x ray from a point crosses each edge) and `points_in_polygons` (their even-odd parity over polygons given as edge lists; holes and padding edges collapsed to a point are fine); `polygons_containing` (every point–polygon pair where the polygon contains the point, ray cast only inside bounding boxes); `polygons_distance` (the distance from points to a union of polygons given as edge lists, zero inside any: the polygons that can hold the nearest edge are found by bounding box, the edges are measured only for points inside none, all in chunks to bound memory; a self-crossing ring reads as the loops it makes, so no repair step is needed); `segments_intersect_rings` (segments crossing or inside closed rings such as box corners); `convex_areas_inside` (the area of convex rings such as boxes inside polygons given by oriented edges); `union_outline` (the outline of the union of polygons given as edge lists, in chunks to bound memory); `signed_area`, `self_intersects` (padded rings and polylines) |
| `segments.py` | `segment_projection` (each point's foot parameter and distance on each segment, the core of everything "nearest segment"; take `[1]` for the distances); `nearest_segment` (index, foot parameter and distance of each point's nearest segment); `nearest_segment_offsets` (signed lateral, positive left, and distance past the ends, chunked to bound memory); `orientation` (which side of a line a point lies on); `segments_intersect` (touching counts, or proper crossings only); `crossing_parameters` (where segments cross, broadcast; optionally counting a crossing just beyond the ends); `parts_between` (the part of each segment within a range along an axis: the clip to a box's length); `same_level` (whether heights are on the road level of reference heights at a distance: within a height plus a grade times the distance) |
| `polylines.py` | `thinning_mask` (which points of polylines to keep: the first, each at least a spacing from the previous kept one, and the last unless it is within `end_spacing` of the last kept one; a loop over the points, batched over the polylines); `compact_rows` (the kept entries of each polyline moved to the front of its axis in order, with their count); `point_headings` (unit tangent at each point of packed polylines, respecting endpoints and repeated points); `segment_lengths`; `arc_lengths`; `polylines_meet_square` (whether each polyline laid end to end has its bounding box meet a square around the origin); `project_onto_segments` (arc length of the nearest projection, optionally measured past the chain's ends); `arc_at_projection` (the arc length of each point's foot on a given segment of its chain, the foot held within the segment); `interpolate_between` (values on the lines between two knots, the first where the knots coincide); `interpolate_at_arc` (values at arc lengths, held past the ends or continued along the last interval; the last of repeated knots); `interpolate_at_frames` (values given per frame read at fractional frames, each row with its own number of frames; an exact frame reads it alone, so an unknown neighbour does not spread); `interpolate_poses` (planar `[x, y, yaw]` poses at times, on unwrapped yaws, through `interpolate_at_arc`); `poses_at_times` (plans on a uniform grid after a current pose of zeros, at times, held or extrapolated past the last pose); `chord_breaks` (the points of polylines to keep so every chord between kept points stays within a tolerance of the points it skips and spans at most a length of arc: sparse on straights, dense in bends) |

## Conventions

- **Yaw and heading.** A yaw is an angle in radians. A heading is the same direction as
  the vector `[cos, sin]`. The conversion names spell the layouts: `yaw_to_cos_sin` and
  `cos_sin_to_yaw` for directions, `xy_yaw_to_xy_cos_sin` and `xy_cos_sin_to_xy_yaw` for
  poses.
- **One pose layout: `[x, y, cos, sin]`.** Every function takes and returns poses as
  `[x, y, cos, sin]` (the model layout), in the world and in any local frame.
  The batched simulator keeps its state, history and plans that way. Headings compose by
  rotation, so no math wraps angles. Only data formats that store `[x, y, yaw]` (the T4 Scene ego
  pose, `PlanningOutput` poses, T4 box rows and annotation headings, written traces) convert at
  their boundary with `xy_yaw_to_xy_cos_sin` / `xy_cos_sin_to_xy_yaw`; vehicle models
  that integrate yaw (bicycle, LQR) read it with `cos_sin_to_yaw`.
  Pose headings should be unit length (`unit_poses` for model outputs); origin headings
  are normalised inside the transforms.
- **Boxes.** A box is a pose, a centre offset along its heading from the pose to
  the box centre, a length and a width. Corners come in the order front-left,
  rear-left, rear-right, front-right.
- **Names.** Functions are named after what they return (`box_clearance`,
  `nearest_segment`); box functions start with `box_` / `boxes_`. Batched tensor
  arguments are plural (`poses`, `starts`, `ends`, `lengths`); segments are always
  `starts` / `ends`, two segment sets `first_*` / `second_*`.
- **Shapes.** Inputs broadcast like torch operations; the docstrings give the
  trailing shapes. Batch everything into one call instead of looping in Python.
  Exceptions with a fixed layout: `box_point_distance` and `box_border_distance` take
  `(B, T, ...)`, `project_onto_segments` and `nearest_segment_offsets` one chain of
  points `(P, 2)` and segments `(S, 2)`, `interpolate_at_arc` rows `(C, T)`, and
  `signed_area` / `self_intersects` padded rings `(N, P, 2)`.
- **Precision.** Functions keep the input dtype. Global (map-frame) coordinates
  need float64.
- **No state.** Every function is pure: no caches, no module state, no flags that
  depend on earlier calls.
- **One implementation.** Geometry the devkit computes anywhere (data lists, maps,
  evaluators, sim) is computed here; numpy callers convert at their data boundary (`arrays.float64`).
- **Exact zeros, guarded divisions.** Distances are not floored: touching boxes
  have clearance exactly 0 and a point on a segment is exactly 0 away, so `<= 0`
  contact checks hold. Projections onto segments and offsets from them divide by the
  exact length and treat only a zero-length segment as a point, so short segments
  are measured exactly and zero-length ones never produce NaN.

## Adding or changing a function

1. Look here first. If an operation is close, extend it (a parameter, broadcasting,
   an optional extra output) instead of writing a second one.
2. Write it in torch, batched, with the shapes in the docstring.
3. Test it in `tests/geometry/` on hand-computed cases and, for ports, against the
   reference. Tests elsewhere may use these functions to build inputs but do not
   re-test the math.
4. When it replaces a copy elsewhere, delete the copy and point every caller here;
   no re-export shims.

## Outside on purpose

The Lanelet2 map geometry stays on shapely on purpose (`maps/queries` and its users:
`contacts/contact`, `lane_layout` and `margin/lanes`): it needs polygon unions, repair
and splitting, which this package does not implement.

The navsim scoring (`evaluation/evaluators/proposal_score/kernels` and the PDM simulators in `sim/proposals`) calls this package for angle wraps and
unwraps, frame changes, ego and agent box corners, the agent relative angle, box
contact, point-in-polygon and the reference path. Its scores match the former ported
code to rounding (≤ 3e-14). What stays outside on purpose: the `Registration.to_scoring` users
(`_map_states`), which apply a possibly tilted 3D transform's 2×2 block
rather than a planar pose, and the scoring map's rings, which `maps.queries.exterior_rings` cuts from the repaired lane
polygons: once per map for a static registration, on every call for a tilted or reflected one.

## Tensors in, tensors out

Every function takes and returns tensors; numpy is not converted. Most functions raise on it;
the plain-arithmetic ones (`matrix_points`, `segments_intersect(..., touching=False)`) compute
in the array's own dtype, so float32 data loses the float64 the bridge used to give. A caller
holding numpy data converts at its boundary with `arrays.float64` (or `torch.as_tensor(x,
device=device)` for data that goes to a device) and calls `.numpy()` on a result it needs as an
array.
