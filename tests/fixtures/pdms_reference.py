"""Test oracle: NumPy/shapely port of the NAVSIM PDMS/EPDMS formulas.

The torch scorer is checked against it.

Source citations and deviations are documented beside each implementation.
The proposal-score capability owns simulator integration, native map evidence,
lane keeping and version-specific aggregation; this module supplies the formulas
that those adapters call. GPU equivalents live in proposal_score/kernels/.

Plan poses use [x, y, cos_yaw, sin_yaw] in metres in the ego frame. T4 boxes use
[x, y, z, width, length, height, yaw, vx, vy].
"""

from __future__ import annotations

from enum import IntEnum
from types import SimpleNamespace
from typing import Any

import numpy as np
import numpy.typing as npt
import shapely
import torch
from scipy.signal import savgol_filter
from shapely.affinity import translate

from e2e_devkit.evaluation.contacts.collisions import ttc_projection_steps
from e2e_devkit.evaluation.evaluators.proposal_score.constants import (
    EC_MAX_ACCEL_RMS,
    EC_MAX_JERK_RMS,
    EC_MAX_YAW_ACCEL_RMS,
    EC_MAX_YAW_RATE_RMS,
    MAX_ABS_LAT_ACCEL,
    MAX_ABS_LON_JERK,
    MAX_ABS_MAG_JERK,
    MAX_ABS_YAW_ACCEL,
    MAX_ABS_YAW_RATE,
    MAX_LON_ACCEL,
    MIN_LON_ACCEL,
    PROGRESS_DISTANCE_THRESHOLD,
)
from e2e_devkit.evaluation.evaluators.proposal_score.map_geometry import (
    map_layers,
    move_poses,
    registration,
    static_map_geometry,
)
from e2e_devkit.geometry.arrays import float64
from e2e_devkit.maps.native import per_map
from e2e_devkit.maps.queries import map_queries

# ---------------------------------------------------------------------------
# State layout (navsim StateIndex, pdm_enums.py:StateIndex). We only fill the
# fields the comfort metric reads; the rest stay zero. size()==11 so the
# ego_is_comfortable assert (n_states == StateIndex.size()) holds 1:1.
# ---------------------------------------------------------------------------
STATE_X = 0
STATE_Y = 1
STATE_HEADING = 2
STATE_VEL_X = 3
STATE_VEL_Y = 4
STATE_ACC_X = 5
STATE_ACC_Y = 6
STATE_SIZE = 11  # StateIndex.size(): X,Y,HEADING,VEL_X/Y,ACC_X/Y,STEER,STEER_RATE,ANG_VEL,ANG_ACC


# ---------------------------------------------------------------------------
# Scorer config — VERBATIM from pdm_scorer.py::PDMScorerConfig (lines 56-98).
# ---------------------------------------------------------------------------
STOPPED_SPEED_THRESHOLD = 5e-03  # [m/s] (ttc) -- note: collision classify uses 5e-2

# nuplan get_collision_type / is_track_stopped default (collision_utils + idm/utils.py)
COLLISION_STOPPED_SPEED_THRESHOLD = 5e-02  # [m/s]


class CollisionType(IntEnum):
    """nuplan ``metrics/utils/collision_utils.py::CollisionType`` (verbatim)."""

    STOPPED_EGO_COLLISION = 0
    STOPPED_TRACK_COLLISION = 1
    ACTIVE_FRONT_COLLISION = 2
    ACTIVE_REAR_COLLISION = 3
    ACTIVE_LATERAL_COLLISION = 4


def scoring_poses(frame, poses):
    """Copy XY plus yaw (3 columns) or heading cosine/sine (4 columns) into scoring coordinates."""
    return move_poses(float64(poses), float64(registration(frame).to_scoring)).numpy()


def scoring_states(frame, states):
    """Transform state poses; velocity/acceleration remain in vehicle axes."""
    out = np.array(states, copy=True)
    out[..., :3] = scoring_poses(frame, out[..., :3])
    return out


# ===========================================================================
# Comfort -- port of pdm_comfort_metrics.py (phase unwrap by geometry.angles.unwrap_yaws)
# ===========================================================================


def _approximate_derivatives(
    y: npt.NDArray[np.float64],
    x: npt.NDArray[np.float64],
    window_length: int = 5,
    poly_order: int = 2,
    deriv_order: int = 1,
    axis: int = -1,
) -> npt.NDArray[np.float64]:
    """pdm_comfort_metrics.py::_approximate_derivatives (verbatim)."""
    window_length = min(window_length, len(x))
    if not (poly_order < window_length):
        raise ValueError(f"{poly_order} < {window_length} does not hold!")
    dx = np.diff(x, axis=-1)
    if not (dx > 0).all():
        raise RuntimeError("dx is not monotonically increasing!")
    dx = dx.mean()
    out = savgol_filter(
        y, polyorder=poly_order, window_length=window_length, deriv=deriv_order, delta=dx, axis=axis
    )
    return np.asarray(out, dtype=np.float64)


def _within_bound(metric, min_bound=None, max_bound=None) -> npt.NDArray[np.bool_]:
    """pdm_comfort_metrics.py::_within_bound (verbatim, incl. the truthiness quirk)."""
    min_bound = min_bound if min_bound else float(-np.inf)
    max_bound = max_bound if max_bound else float(np.inf)
    metric_values = np.array(metric)
    metric_within_bound = (metric_values > min_bound) & (metric_values < max_bound)
    return np.all(metric_within_bound, axis=-1)


def _extract_ego_acceleration(
    states: npt.NDArray[np.float64],
    acceleration_coordinate: str,
    decimals: int = 8,
    poly_order: int = 2,
    window_length: int = 8,
) -> npt.NDArray[np.float64]:
    """pdm_comfort_metrics.py::_extract_ego_acceleration.

    DEVIATION (#1): navsim does ``state_array_to_center_state_array`` (rear-axle
    -> center via pacifica params) before reading ACCELERATION_X/Y. We read the
    body-frame accel we filled directly (see ``states_from_poses``); the savgol
    smoothing + rounding are identical.
    """
    n_batch, n_time, n_states = states.shape
    if acceleration_coordinate in ("x", "y"):
        idx = STATE_ACC_X if acceleration_coordinate == "x" else STATE_ACC_Y
        acceleration = states[..., idx]
    elif acceleration_coordinate == "magnitude":
        acceleration = np.hypot(states[..., STATE_ACC_X], states[..., STATE_ACC_Y])
    else:
        raise ValueError(
            f"acceleration_coordinate option: {acceleration_coordinate} not available."
        )
    acceleration = savgol_filter(
        acceleration, polyorder=poly_order, window_length=min(window_length, n_time), axis=-1
    )
    return np.round(acceleration, decimals=decimals)


def _extract_ego_jerk(
    states: npt.NDArray[np.float64],
    acceleration_coordinate: str,
    time_steps_s: npt.NDArray[np.float64],
    decimals: int = 8,
    deriv_order: int = 1,
    poly_order: int = 2,
    window_length: int = 15,
) -> npt.NDArray[np.float64]:
    """pdm_comfort_metrics.py::_extract_ego_jerk (verbatim formula)."""
    n_batch, n_time, n_states = states.shape
    ego_acceleration = _extract_ego_acceleration(
        states, acceleration_coordinate=acceleration_coordinate
    )
    jerk = _approximate_derivatives(
        ego_acceleration,
        time_steps_s,
        deriv_order=deriv_order,
        poly_order=poly_order,
        window_length=min(window_length, n_time),
    )
    return np.round(jerk, decimals=decimals)


def _extract_ego_yaw_rate(
    states: npt.NDArray[np.float64],
    time_steps_s: npt.NDArray[np.float64],
    deriv_order: int = 1,
    poly_order: int = 2,
    decimals: int = 8,
    window_length: int = 15,
) -> npt.NDArray[np.float64]:
    """pdm_comfort_metrics.py::_extract_ego_yaw_rate, its phase unwrap by ``geometry.angles.unwrap_yaws``."""
    from e2e_devkit.geometry.angles import unwrap_yaws

    ego_headings = states[..., STATE_HEADING]
    ego_yaw_rate = _approximate_derivatives(
        unwrap_yaws(float64(ego_headings)).numpy(),
        time_steps_s,
        deriv_order=deriv_order,
        poly_order=poly_order,
    )
    return np.round(ego_yaw_rate, decimals=decimals)


def ego_is_comfortable(
    states: npt.NDArray[np.float64], time_point_s: npt.NDArray[np.float64]
) -> npt.NDArray[np.bool_]:
    """pdm_comfort_metrics.py::ego_is_comfortable (verbatim; vehicle params dropped).

    ``states`` is ``[n_batch, n_time, STATE_SIZE]``; returns ``[n_batch, 6]``.

    Every ``_compute_*`` in the upstream file passes ``window_length=n_time``.
    The four accel/jerk metrics act on it: without it they would use the
    ``_extract_*`` defaults (8 for the accel smoother, 15 for the derivative)
    instead of the full window, which changes the lon_accel and lon_jerk results.
    ``_extract_ego_yaw_rate`` never forwards it, so yaw runs at the
    ``_approximate_derivatives`` default of 5 either way; it is passed here only
    to keep the six call sites verbatim.
    """
    n_batch, n_time, n_states = states.shape
    assert n_time == len(time_point_s)
    assert n_states == STATE_SIZE
    metric_functions = [
        lambda s, t: _within_bound(
            _extract_ego_acceleration(s, "x", window_length=n_time),
            min_bound=MIN_LON_ACCEL,
            max_bound=MAX_LON_ACCEL,
        ),
        lambda s, t: _within_bound(
            _extract_ego_acceleration(s, "y", window_length=n_time),
            min_bound=-MAX_ABS_LAT_ACCEL,
            max_bound=MAX_ABS_LAT_ACCEL,
        ),
        lambda s, t: _within_bound(
            _extract_ego_jerk(s, "magnitude", t, window_length=n_time),
            min_bound=-MAX_ABS_MAG_JERK,
            max_bound=MAX_ABS_MAG_JERK,
        ),
        lambda s, t: _within_bound(
            _extract_ego_jerk(s, "x", t, window_length=n_time),
            min_bound=-MAX_ABS_LON_JERK,
            max_bound=MAX_ABS_LON_JERK,
        ),
        lambda s, t: _within_bound(
            _extract_ego_yaw_rate(s, t, deriv_order=2, poly_order=3, window_length=n_time),
            min_bound=-MAX_ABS_YAW_ACCEL,
            max_bound=MAX_ABS_YAW_ACCEL,
        ),
        lambda s, t: _within_bound(
            _extract_ego_yaw_rate(s, t, window_length=n_time),
            min_bound=-MAX_ABS_YAW_RATE,
            max_bound=MAX_ABS_YAW_RATE,
        ),
    ]
    results = np.zeros((n_batch, len(metric_functions)), dtype=np.bool_)
    for idx, fn in enumerate(metric_functions):
        results[:, idx] = fn(states, time_point_s)
    return results


def states_from_poses(poses: npt.NDArray[np.float64], dt: float) -> npt.NDArray[np.float64]:
    """Build a navsim-layout state array ``[B, T, STATE_SIZE]`` from poses.

    DEVIATION (#1): kinematics are DERIVED from the pose path (not navsim's
    bicycle-model sim). World velocity/acceleration via central differences,
    then accel decomposed into the ego BODY frame (lon=x, lat=y) so the comfort
    lon/lat bounds apply to the correct components. ``poses`` is ``[..., T, 4]``
    = (x, y, cos, sin); returns ``[..., T, STATE_SIZE]``.
    """
    from e2e_devkit.geometry.angles import cos_sin_to_yaw
    from e2e_devkit.geometry.transforms import rotate, unit

    poses = np.asarray(poses, dtype=np.float64)
    lead = poses.shape[:-2]
    T = poses.shape[-2]
    x = poses[..., 0]
    y = poses[..., 1]
    heading = poses[..., 2:4]

    # World-frame velocity / acceleration via numpy.gradient (central diff,
    # one-sided at the ends) -- a stable, symmetric finite difference.
    vx = np.gradient(x, dt, axis=-1)
    vy = np.gradient(y, dt, axis=-1)
    ax = np.gradient(vx, dt, axis=-1)
    ay = np.gradient(vy, dt, axis=-1)

    # World velocity and acceleration in the ego body frame (lon along heading, lat left).
    body = unit(float64(heading))
    velocity = rotate(float64(np.stack((vx, vy), axis=-1)), body, inverse=True).numpy()
    acceleration = rotate(float64(np.stack((ax, ay), axis=-1)), body, inverse=True).numpy()

    states = np.zeros(lead + (T, STATE_SIZE), dtype=np.float64)
    states[..., STATE_X] = x
    states[..., STATE_Y] = y
    states[..., STATE_HEADING] = cos_sin_to_yaw(float64(heading)).numpy()
    states[..., STATE_VEL_X : STATE_VEL_Y + 1] = velocity
    states[..., STATE_ACC_X : STATE_ACC_Y + 1] = acceleration
    return states


# ===========================================================================
# Geometry helpers (shapely) + nuplan collision helpers
# ===========================================================================
def box_corners(box: npt.NDArray[np.float64]) -> npt.NDArray[np.float64]:
    """Agent box corners from a ``[9] = (x,y,z,w,l,h,yaw,vx,vy)`` record.

    The T4 box layout is ``(x,y,z,w,l,h,yaw,vx,vy)``: column 3 = ``w`` (WIDTH, lateral),
    column 4 = ``l`` (LENGTH, longitudinal), ``yaw`` the heading. The LENGTH (col4) lies
    ALONG ``yaw`` and the WIDTH (col3) perpendicular. (NB: some detection training box
    layouts put the yaw-aligned dimension in col3; do not conflate the two.)
    Velocity caveat: cols (7,8) are tracker-smoothed and unreliable in
    MAGNITUDE for MOVING agents; only the ~0 static signal is trustworthy.
    Returns the corners ``[..., 4, 2]`` of ``[..., 9]`` records, for shapely polygons.
    """
    from e2e_devkit.geometry.angles import xy_yaw_to_xy_cos_sin
    from e2e_devkit.geometry.boxes import box_corners as _box_corners

    box = np.asarray(box, dtype=np.float64)
    # col3 = w (lateral), col4 = l (longitudinal)
    poses = xy_yaw_to_xy_cos_sin(float64(box[..., [0, 1, 6]]))
    zeros = float64(np.zeros(box.shape[:-1]))
    return _box_corners(poses, zeros, float64(box[..., 4]), float64(box[..., 3])).numpy()


def _polygon(corners: npt.NDArray[np.float64]):
    from shapely.geometry import Polygon

    return Polygon([tuple(p) for p in corners])


def get_agent_relative_angle(ego_xyh, agent_xyh) -> float:
    """nuplan idm/utils.py::get_agent_relative_angle, as the unsigned turn from the heading.

    Angle in [0, pi] between ego heading and the ego->agent vector.
    ``*_xyh`` = (x, y, heading).
    """
    from e2e_devkit.geometry.angles import turn, yaw_to_cos_sin
    from e2e_devkit.geometry.arrays import float64

    offset = np.array([agent_xyh[0] - ego_xyh[0], agent_xyh[1] - ego_xyh[1]], dtype=float)
    if np.linalg.norm(offset) < 1e-9:
        # agent centroid coincides with ego (overlapping) -> treat as directly
        # ahead (relative angle 0). nuplan would divide-by-zero here; this is the
        # only addition to its logic and only triggers on full overlap.
        return 0.0
    return float(turn(yaw_to_cos_sin(float64(ego_xyh[2])), float64(offset)).abs())


def is_agent_ahead(ego_xyh, agent_xyh, angle_tolerance: float = 30.0) -> bool:
    """nuplan idm/utils.py::is_agent_ahead (verbatim; tol 30 deg)."""
    return bool(get_agent_relative_angle(ego_xyh, agent_xyh) < np.deg2rad(angle_tolerance))


def is_agent_behind(ego_xyh, agent_xyh, angle_tolerance: float = 150.0) -> bool:
    """nuplan idm/utils.py::is_agent_behind (verbatim; tol 150 deg)."""
    return bool(get_agent_relative_angle(ego_xyh, agent_xyh) > np.deg2rad(angle_tolerance))


def is_track_stopped(
    box: npt.NDArray[np.float64], stopped_speed_threshold: float = COLLISION_STOPPED_SPEED_THRESHOLD
) -> bool:
    """nuplan idm/utils.py::is_track_stopped (verbatim): speed magnitude <= thresh.

    Agent speed = hypot(vx, vy) from the box's velocity columns (7,8).
    NB: T4 GT velocity magnitudes are tracker-smoothed and unreliable for
    MOVING agents; only the ~0 static signal consumed here is load-bearing.
    """
    speed = float(np.hypot(box[7], box[8]))
    return speed <= stopped_speed_threshold


def get_collision_type(
    ego_xyh,
    ego_speed: float,
    ego_poly,
    agent_box: npt.NDArray[np.float64],
    agent_poly,
    snapshot_box: "npt.NDArray[np.float64] | None" = None,
) -> CollisionType:
    """pdm_scorer_utils.py::get_collision_type (verbatim logic).

    ``ego_xyh`` = (x, y, heading) at ego rear-axle/reference; ``ego_speed`` the
    ego speed magnitude; ``ego_poly``/``agent_poly`` shapely polygons.

    Upstream splits the track between two sources: the position comes from the
    polygon at THIS timestep, while the heading and the stopped test come from
    ``unique_objects[token]`` -- the box at the track's first appearance. Pass
    that box as ``snapshot_box``; without it both read the current box, which
    reclassifies a track that changes heading or starts/stops mid-window.
    """
    from shapely.geometry import LineString

    snapshot = agent_box if snapshot_box is None else snapshot_box
    is_ego_stopped = float(ego_speed) <= COLLISION_STOPPED_SPEED_THRESHOLD
    centroid = agent_poly.centroid
    agent_xyh = (centroid.x, centroid.y, float(snapshot[6]))

    if is_ego_stopped:
        return CollisionType.STOPPED_EGO_COLLISION
    if is_track_stopped(snapshot):
        return CollisionType.STOPPED_TRACK_COLLISION
    if is_agent_behind(ego_xyh, agent_xyh):
        return CollisionType.ACTIVE_REAR_COLLISION
    # front bumper edge = exterior coords[0]->coords[3] (FL->FR)
    coords = list(ego_poly.exterior.coords)
    if LineString([coords[0], coords[3]]).intersects(agent_poly):
        return CollisionType.ACTIVE_FRONT_COLLISION
    return CollisionType.ACTIVE_LATERAL_COLLISION


# ===========================================================================
# NC -- no at-fault collision (pdm_scorer.py::_calculate_no_at_fault_collision)
# ===========================================================================
def no_at_fault_collision(
    ego_states: npt.NDArray[np.float64],
    agent_boxes_per_t: list,
    ego_length: float,
    ego_width: float,
    agent_labels_per_t: list | None = None,
    static_labels: set | None = None,
    center_offset: float = 0.0,
    area_flags: "npt.NDArray[np.bool_] | None" = None,
    tokens_per_t: list | None = None,
    area_known: "npt.NDArray[np.bool_] | None" = None,
) -> float:
    """1:1 port of NC. Returns 1.0 (no at-fault collision), 0.5 (static object)
    or 0.0 (dynamic agent), the min over the horizon.

    ``ego_states`` ``[T, STATE_SIZE]`` (from ``states_from_poses``);
    ``agent_boxes_per_t[t]`` an ``[N_t, 9]`` array of agent boxes in the ego
    frame at timestep ``t``. ``agent_labels_per_t[t]`` (optional) the per-box
    int class ids; a box whose label is in ``static_labels`` scores 0.5 (navsim
    "not in AGENT_TYPES"), all others 0.0. Default ``static_labels=None`` =>
    every agent is dynamic (0.0), the conservative default for T4 GT which is
    dominated by vehicles/pedestrians/bicycles (all in nuplan AGENT_TYPES).

    ``area_known[T]`` optionally marks observed map coverage. Unknown lateral
    contacts neither establish fault nor retire a track; front/stopped-track
    collisions remain decidable without map coverage. Unknown observations are
    omitted; only an entirely undecidable window returns NaN.

    ``tokens_per_t[t][j]`` identifies box ``j`` across frames, which is what
    upstream's ``proposal_collided_track_ids`` needs: a track whose FIRST
    contact is not at fault is excluded from every later frame, so a contact
    that would be at fault later never scores. Treating each frame
    independently would over-count.

    DEVIATIONS #2 (GT-future agents), #3 (lateral case needs maps => navsim's
    no-penalty else-branch). The front/stopped-track at-fault cases — the
    dominant ones — are map-INDEPENDENT and fully faithful.
    """
    T = ego_states.shape[0]
    score = 1.0
    has_known = area_known is None
    # navsim starts this empty for a detections-tracks observation
    # (pdm_observation.py::update_detections_tracks) and fills it as it goes.
    collided: set = set()
    snapshots = _track_snapshots(agent_boxes_per_t, tokens_per_t)
    # Footprint CENTER = trajectory point + center_offset along heading
    # (the trajectory reference is the rear-ish point; navsim's
    # rear-axle->OrientedBox-center conversion shifts by wheel_base/2 too).
    # The ahead/behind classification below keeps the RAW pose (navsim
    # rear-axle semantics).
    headings = ego_states[:, STATE_HEADING]
    centers_x, centers_y = ego_centers(
        ego_states[:, STATE_X], ego_states[:, STATE_Y], headings, center_offset
    )
    footprints = ego_corners(centers_x, centers_y, headings, ego_length, ego_width)
    for t in range(T):
        boxes = np.asarray(agent_boxes_per_t[t], dtype=np.float64).reshape(-1, 9)
        if boxes.shape[0] == 0:
            has_known = True
            continue
        tokens = tokens_per_t[t] if tokens_per_t is not None else None
        x, y, h = ego_states[t, STATE_X], ego_states[t, STATE_Y], ego_states[t, STATE_HEADING]
        ego_speed = float(np.hypot(ego_states[t, STATE_VEL_X], ego_states[t, STATE_VEL_Y]))
        cxs, cys = centers_x[t], centers_y[t]
        # Disjointness prefilter (pure numpy, exact-safe): centers farther apart
        # than the two half-diagonals cannot intersect — skip without building
        # shapely polygons, which is almost all of the polygon work.
        ego_rad = 0.5 * float(np.hypot(ego_length, ego_width))
        d = np.hypot(boxes[:, 0] - cxs, boxes[:, 1] - cys)
        cand = np.where(d <= ego_rad + 0.5 * np.hypot(boxes[:, 3], boxes[:, 4]))[0]
        if cand.size == 0:
            has_known = True
            continue
        ego_poly = _polygon(footprints[t])
        agent_corners = box_corners(boxes)
        labels = agent_labels_per_t[t] if agent_labels_per_t is not None else None
        unknown_contact = False
        for j in cand:
            token = None if tokens is None else tokens[int(j)]
            if token is not None and token in collided:
                continue
            agent_poly = _polygon(agent_corners[j])
            if not ego_poly.intersects(agent_poly):
                continue
            ctype = get_collision_type(
                (x, y, h),
                ego_speed,
                ego_poly,
                boxes[j],
                agent_poly,
                snapshot_box=None if token is None else snapshots[token],
            )
            at_fault = ctype in (
                CollisionType.ACTIVE_FRONT_COLLISION,
                CollisionType.STOPPED_TRACK_COLLISION,
            )
            if (
                ctype == CollisionType.ACTIVE_LATERAL_COLLISION
                and area_known is not None
                and not area_known[t]
            ):
                # Unknown fault is not a non-fault contact: do not retire this track.
                unknown_contact = True
                continue
            has_known = True
            # navsim's lateral at-fault branch: ACTIVE_LATERAL while ego is in
            # multiple lanes or a non-drivable area (ego_area_flags from the
            # T4 scene's lane/intersection polygons); callers without flags use
            # the lenient else branch.
            if (
                not at_fault
                and area_flags is not None
                and ctype == CollisionType.ACTIVE_LATERAL_COLLISION
                and bool(area_flags[t, 0] or area_flags[t, 1])
            ):
                at_fault = True
            if not at_fault:
                # navsim's else-branch: this track is settled, and a later
                # frame cannot reopen it.
                if token is not None:
                    collided.add(token)
                continue
            is_static = (
                static_labels is not None and labels is not None and int(labels[j]) in static_labels
            )
            this_score = 0.5 if is_static else 0.0
            score = min(score, this_score)
        # No contact is observed safety, even outside map coverage.
        has_known |= not unknown_contact
    return score if has_known or score < 1.0 else float("nan")


def _track_snapshots(agent_boxes_per_t: list, tokens_per_t: list | None) -> dict:
    """Each token's box at its first appearance: navsim's ``unique_objects``.

    The heading and the stopped test read this rather than the current frame,
    so a track that turns or stops mid-window keeps the class it was first
    seen with.
    """

    if tokens_per_t is None:
        return {}
    snapshots: dict = {}
    for boxes, tokens in zip(agent_boxes_per_t, tokens_per_t, strict=True):
        rows = np.asarray(boxes, dtype=np.float64).reshape(-1, 9)
        for index, token in enumerate(tokens):
            if token not in snapshots:
                snapshots[token] = rows[index]
    return snapshots


# ===========================================================================
# TTC -- time to collision (pdm_scorer.py::_calculate_ttc)
# ===========================================================================
def time_to_collision(
    ego_states: npt.NDArray[np.float64],
    agent_boxes_per_t: list,
    ego_length: float,
    ego_width: float,
    dt: float,
    center_offset: float = 0.0,
    area_flags: "npt.NDArray[np.bool_] | None" = None,
    tokens_per_t: list | None = None,
    area_known: "npt.NDArray[np.bool_] | None" = None,
) -> float:
    """1:1 port of TTC. Returns 1.0 (ok) or 0.0 (infraction).

    Projects the ego box forward at constant velocity over a one-second
    lookahead, sampling approximately every 0.3 seconds on the configured grid.
    At dt=0.1 this is [0,3,6,9], corresponding to 0/0.3/0.6/0.9 seconds.
    Each projection checks agents at the matching observation row. An
    infraction is the agent being AHEAD (deviation #3: navsim's
    intersection/multi-lane branch needs maps). Skips when ego speed <
    ``STOPPED_SPEED_THRESHOLD``.

    ``area_known[T]`` optionally marks map coverage at each projection origin.
    Unknown lateral contacts cannot retire a track; ahead contacts still count.
    No-contact projections are safe; only entirely undecidable projections return NaN.

    Every given ego state is evaluated. v1.1 judges all of them, so the
    observation extends beyond the proposal by the maximum projection offset:
    at dt=0.1 it needs len(ego_states)+9 rows. v2 judges only the states whose
    projection ends within the proposal; its caller leaves out the others.
    """
    from e2e_devkit.geometry.angles import yaw_to_cos_sin

    T = ego_states.shape[0]
    future_time_idcs = ttc_projection_steps(dt)
    observed = len(agent_boxes_per_t)
    speeds = np.hypot(ego_states[:, STATE_VEL_X], ego_states[:, STATE_VEL_Y])
    headings = ego_states[:, STATE_HEADING]
    # per-step world velocity for the constant-velocity projection
    dxy_per_s = yaw_to_cos_sin(float64(headings)).numpy() * speeds[:, None]

    score = 1.0
    has_known = area_known is None
    collided: set = set()
    snapshots = _track_snapshots(agent_boxes_per_t, tokens_per_t)
    for t in range(T):
        if speeds[t] < STOPPED_SPEED_THRESHOLD:
            has_known = True
            continue
        x0, y0, h = ego_states[t, STATE_X], ego_states[t, STATE_Y], headings[t]
        for fidx in future_time_idcs:
            ct = t + int(fidx)
            if ct >= observed:
                continue
            boxes = np.asarray(agent_boxes_per_t[ct], dtype=np.float64).reshape(-1, 9)
            if boxes.shape[0] == 0:
                has_known = True
                continue
            delta_t = float(fidx) * dt
            dx, dy = dxy_per_s[t] * delta_t
            # Footprint centre = projected pose + center_offset along heading
            # (see no_at_fault_collision); ahead-test keeps the raw pose.
            pcx, pcy = (float(v) for v in ego_centers(x0 + dx, y0 + dy, h, center_offset))
            # Disjointness prefilter (see no_at_fault_collision) on the
            # PROJECTED ego centre — exact-safe, skips polygon construction.
            ego_rad = 0.5 * float(np.hypot(ego_length, ego_width))
            dcent = np.hypot(boxes[:, 0] - pcx, boxes[:, 1] - pcy)
            cand = np.where(dcent <= ego_rad + 0.5 * np.hypot(boxes[:, 3], boxes[:, 4]))[0]
            if cand.size == 0:
                has_known = True
                continue
            # Projected polygon for the INTERSECTION test, but the ahead/behind
            # test uses the CURRENT (unshifted) ego pose at time_idx — matching
            # navsim (pdm_scorer.py::_calculate_ttc uses self._states[..,time_idx]
            # for is_agent_ahead). Using the projected pose would miss cases where
            # the ego reaches/passes a stopped agent within the window (the agent
            # ends up behind the projected centre though the boxes intersect).
            ego_poly = _polygon(ego_corners(pcx, pcy, h, ego_length, ego_width))
            ego_xyh_current = (x0, y0, h)
            tokens = tokens_per_t[ct] if tokens_per_t is not None else None
            unknown_contact = False
            for j in cand:
                token = None if tokens is None else tokens[int(j)]
                if token is not None and token in collided:
                    continue
                agent_poly = _polygon(box_corners(boxes[j]))
                if not ego_poly.intersects(agent_poly):
                    continue
                centroid = agent_poly.centroid
                heading = boxes[j] if token is None else snapshots[token]
                agent_xyh = (centroid.x, centroid.y, float(heading[6]))
                # navsim widens the infraction when ego is in multiple lanes /
                # non-drivable / an intersection: any projected collision with
                # an agent NOT BEHIND counts (lateral included). Flags read at
                # the CURRENT time_idx t, matching navsim.
                known = area_known is None or area_known[t]
                map_widened = (
                    known
                    and area_flags is not None
                    and bool(area_flags[t, 0] or area_flags[t, 1] or area_flags[t, 2])
                )
                if is_agent_ahead(ego_xyh_current, agent_xyh) or (
                    map_widened and not is_agent_behind(ego_xyh_current, agent_xyh)
                ):
                    has_known = True
                    score = min(score, 0.0)
                elif known or is_agent_behind(ego_xyh_current, agent_xyh):
                    has_known = True
                    # navsim's else-branch. The speed gate above skips a frame
                    # WITHOUT settling the track, so only a real not-at-fault
                    # contact retires it.
                    if token is not None:
                        collided.add(token)
                else:
                    unknown_contact = True
            has_known |= not unknown_contact
    return score if has_known or score < 1.0 else float("nan")


# ===========================================================================
# EP -- ego progress (pdm_scorer.py::_calculate_progress + _aggregate_pdm_scores)
# ===========================================================================
def ego_progress_with_gate(
    pred_poses: npt.NDArray[np.float64],
    reference_path: npt.NDArray[np.float64],
    multiplicative: float = 1.0,
) -> tuple[float, bool]:
    """1:1 port of EP, plus the GATE flag.

    Project the predicted start/end onto a reference path (shapely ``LineString.project``),
    ``raw = clip(end - start, 0, None)``, then normalise by the reference's own progress
    (navsim's proposal-relative ``raw / max_raw_progress`` with the 5 m threshold gate).

    Returns ``(score, gated)``: ``gated=True`` means the navsim threshold branch
    fired (``max_raw <= 5 m`` — typically a stationary/slow expert, e.g. a red
    light), where the score is 1.0 REGARDLESS of the prediction. Such frames are
    uninformative for ranking; report their fraction alongside the EP mean so a
    high EP cannot silently come from gated frames.

    DEVIATION: navsim normalises by the max over the proposal SET (the PDM-closed
    reference proposal). Open-loop we have ONE trajectory, so the EXPERT future
    plays the reference-proposal role: ``reference_path`` should be the expert GT
    polyline (its centerline-projected extent is the denominator). When the
    reference progress <= 5 m navsim returns 1.0 (or 0.0 if the multiplicative
    metrics zeroed the proposal) — replicated here.

    ``pred_poses``/``reference_path`` are ``[T, >=2]`` (x, y, ...).
    """
    from shapely.geometry import LineString, Point

    ref_xy = np.asarray(reference_path, dtype=np.float64)[:, :2]
    if len(ref_xy) < 2:
        return 1.0, True  # degenerate reference: same uninformative branch
    line = LineString([tuple(p) for p in ref_xy])
    pred = np.asarray(pred_poses, dtype=np.float64)
    start = line.project(Point(pred[0, 0], pred[0, 1]))
    end = line.project(Point(pred[-1, 0], pred[-1, 1]))
    raw_progress = max(end - start, 0.0)

    # reference's own raw progress along itself = its arclength extent
    ref_start = line.project(Point(ref_xy[0, 0], ref_xy[0, 1]))
    ref_end = line.project(Point(ref_xy[-1, 0], ref_xy[-1, 1]))
    ref_progress = max(ref_end - ref_start, 0.0)

    raw = raw_progress * multiplicative
    max_raw = max(ref_progress * multiplicative, raw)  # proposal-set max incl. self
    if max_raw > PROGRESS_DISTANCE_THRESHOLD:
        return float(np.clip(raw / max_raw, 0.0, 1.0)), False
    # navsim: <= threshold => 1.0, or 0.0 if multiplicative zeroed this proposal
    return (0.0 if multiplicative == 0.0 else 1.0), True


# ===========================================================================
# DDC — driving-direction compliance from route-lane polygons
# ===========================================================================
DRIVING_DIRECTION_HORIZON = 1.0  # [s] (pdm_scorer.py config, nuplan)
DRIVING_DIRECTION_COMPLIANCE_THRESHOLD = 2.0  # [m]
DRIVING_DIRECTION_VIOLATION_THRESHOLD = 6.0  # [m]


def ddc_from_route_lanes(
    poses: npt.NDArray[np.float64],
    route_polygons: list,
    dt: float,
    route_known: "npt.NDArray[np.bool_] | None" = None,
    initial_position: "npt.NDArray[np.float64] | None" = None,
) -> float:
    """Driving-direction compliance, navsim's re-implementation 1:1
    (``pdm_scorer.py::_calculate_driving_direction_compliance`` +
    ``_calculate_ego_area``'s ONCOMING_TRAFFIC):

    - a pose is "in oncoming traffic" iff the ego CENTER is not inside ANY
      on-route lane polygon;
    - per-step displacement is accumulated ONLY over oncoming poses;
    - the max over a sliding ``driving_direction_horizon`` (1 s) window is
      thresholded: < 2 m -> 1.0, < 6 m -> 0.5, else 0.0.

    Proxy vs navsim: their on-route polygons come from nuPlan's map API; ours
    are built from the T4 scene's ROUTE tensor (centerline ± boundary-offset
    channels), same center frame as the predictions, windowed to the 25
    nearest route segments — report ``ddc_route_frac`` alongside. The
    trajectory is prepended with the origin (the ego's center-frame position)
    to mirror navsim's initial-state-inclusive indexing.

    ``initial_position`` supplies the current position when coordinates are not
    ego-centered; the default preserves the standalone local-tensor protocol.

    ``poses``: ``[T, >=2]`` future positions; ``route_polygons``: list of
    ``[P, 2]`` polygon rings.
    """
    import shapely
    from shapely.geometry import Polygon

    polys = []
    for ring in route_polygons:
        ring = np.asarray(ring, dtype=np.float64)
        if ring.shape[0] >= 3:
            p = Polygon(ring)
            if p.is_valid and not p.is_empty:
                polys.append(p)
    initial = (
        np.zeros((1, 2)) if initial_position is None else np.asarray(initial_position).reshape(1, 2)
    )
    pts_xy = np.concatenate([initial, np.asarray(poses, dtype=np.float64)[:, :2]])
    if not polys:
        # no route coverage -> no oncoming evidence (navsim semantics would
        # flag EVERYTHING oncoming; with a windowed tensor that would punish
        # coverage gaps, so absence scores 1.0 and is reported via route_frac)
        return 1.0

    points = shapely.points(pts_xy)
    inside = shapely.contains(shapely.union_all(polys), points)
    oncoming = ~inside  # [T+1]
    known = np.ones(len(points), dtype=bool)
    if route_known is not None:
        known = inside | np.concatenate([route_known[:1], route_known])
        if not known.any():
            return float("nan")

    disp = np.zeros(len(points), dtype=np.float64)
    disp[1:] = np.linalg.norm(pts_xy[1:] - pts_xy[:-1], axis=-1)
    disp[~oncoming] = 0.0
    # Unknown steps contribute no distance; never bridge across an unknown gap.
    disp[1:][~(known[1:] & known[:-1])] = 0.0

    horizon = int(DRIVING_DIRECTION_HORIZON / dt)
    worst = 0.0
    for t in range(len(disp)):
        worst = max(worst, float(disp[max(0, t - horizon) : t + 1].sum()))
    if worst < DRIVING_DIRECTION_COMPLIANCE_THRESHOLD:
        return 1.0
    if worst < DRIVING_DIRECTION_VIOLATION_THRESHOLD:
        return 0.5
    return 0.0


# ===========================================================================
# Extended comfort -- navsim's two-frame implementation
# ===========================================================================
# It compares two CONSECUTIVE plans on their OVERLAPPING horizon, using the same
# ``ego_simulated_states`` it scores comfort on, and thresholds the RMS of the
# per-feature differences (EC_MAX_* in proposal_score/constants.py). The features
# come from simulated state FIELDS, not from differentiating raw waypoints.


def _ec_features(
    states: npt.NDArray[np.float64], time_point_s: npt.NDArray[np.float64], wheel_base: float
) -> dict:
    """pdm_comfort_metrics.py::extract_features on simulated states."""
    # our ported helpers take no vehicle_parameters (they read the state
    # fields directly, which is all navsim's magnitude mode uses)
    del wheel_base
    return {
        "acceleration": _extract_ego_acceleration(states, "magnitude"),
        "jerk": _extract_ego_jerk(states, "magnitude", time_point_s),
        "yaw_rate": _extract_ego_yaw_rate(states, time_point_s),
        "yaw_accel": _extract_ego_yaw_rate(states, time_point_s, deriv_order=2),
    }


def extended_comfort_navsim(
    prev_poses: npt.NDArray[np.float64],
    curr_poses: npt.NDArray[np.float64],
    dt: float,
    observation_interval: float = 0.5,
    initial_velocity: "tuple[float, float] | None" = None,
    wheel_base: float = 2.79,
) -> float:
    """navsim two-frame extended comfort for a pair of consecutive plans.

    Both plans are SIMULATED first (LQR + bicycle model), then compared on the
    overlap: ``prev[k:]`` vs ``curr[:-k]`` with ``k = observation_interval/dt``.
    Score is 1 iff the RMS of every feature
    difference is within threshold.
    """
    from e2e_devkit.geometry.angles import xy_cos_sin_to_xy_yaw

    k = round(observation_interval / dt)
    if k <= 0 or k >= prev_poses.shape[0]:
        return float("nan")

    def sim(poses4, v0):
        xyh = xy_cos_sin_to_xy_yaw(float64(poses4)).numpy()[None]
        if v0 is None:
            v0 = float(np.linalg.norm(xyh[0, 1, :2] - xyh[0, 0, :2]) / dt)
        return simulate_poses(xyh, np.array([v0]), wheel_base, dt)[0]

    v_prev, v_curr = initial_velocity or (None, None)
    s_prev, s_curr = (
        sim(np.asarray(prev_poses, float), v_prev),
        sim(np.asarray(curr_poses, float), v_curr),
    )
    a, b = s_prev[k:], s_curr[:-k]
    t = np.arange(a.shape[0]).astype(np.float64) * dt
    fa, fb = _ec_features(a[None], t, wheel_base), _ec_features(b[None], t, wheel_base)
    ok = True
    for key, thr in (
        ("acceleration", EC_MAX_ACCEL_RMS),
        ("jerk", EC_MAX_JERK_RMS),
        ("yaw_rate", EC_MAX_YAW_RATE_RMS),
        ("yaw_accel", EC_MAX_YAW_ACCEL_RMS),
    ):
        rms = float(np.sqrt(np.mean((fa[key] - fb[key]) ** 2)))
        ok = ok and rms <= thr
    return float(ok)


# ===========================================================================
# Ego-area flags — pdm_scorer.py::_calculate_ego_area (map gate for NC/TTC)
# ===========================================================================
def ego_corners(x, y, heading, length, width) -> np.ndarray:
    """Ego box corners ``[..., 4, 2]`` in navsim BBCoordsIndex order [FL, RL, RR, FR].

    nuplan ``OrientedBox`` corner order (pdm_enums.py::BBCoordsIndex): FRONT_LEFT=0,
    REAR_LEFT=1, REAR_RIGHT=2, FRONT_RIGHT=3, the order of ``geometry.boxes.box_corners``.
    The front bumper edge used by ``get_collision_type`` (ACTIVE_FRONT) is
    coords[0]->coords[3] = FL->FR. ``x``, ``y`` (the box centre) and ``heading``
    broadcast; ``length`` is the full longitudinal extent, ``width`` the full lateral one.
    """
    from e2e_devkit.geometry.angles import xy_yaw_to_xy_cos_sin
    from e2e_devkit.geometry.boxes import box_corners as _box_corners

    poses = xy_yaw_to_xy_cos_sin(float64(np.stack(np.broadcast_arrays(x, y, heading), axis=-1)))
    zeros = torch.zeros(poses.shape[:-1], dtype=torch.float64)
    return _box_corners(poses, zeros, zeros + float64(length), zeros + float64(width)).numpy()


def ego_centers(x, y, heading, center_offset: float) -> tuple[np.ndarray, np.ndarray]:
    """The footprint centres ``(cx, cy)``, ``center_offset`` ahead of the rear-axle poses.

    ``x``, ``y`` and ``heading`` broadcast. The shift is made by ``geometry.transforms.to_world``.
    """
    from e2e_devkit.geometry.angles import xy_yaw_to_xy_cos_sin
    from e2e_devkit.geometry.transforms import to_world

    pose = xy_yaw_to_xy_cos_sin(float64(np.stack(np.broadcast_arrays(x, y, heading), axis=-1)))
    ahead = float64([float(center_offset), 0.0]).expand(*pose.shape[:-1], 2)
    centre = to_world(ahead, pose[..., :2], pose[..., 2:4]).numpy()
    return centre[..., 0], centre[..., 1]


def ego_area_flags(
    ego_states: np.ndarray,
    lane_rings: list,
    intersection_rings: list,
    ego_length: float,
    ego_width: float,
    center_offset: float = 0.0,
    *,
    lane_ids: list[int] | None = None,
) -> np.ndarray:
    """Per-step (multiple_lanes, non_drivable, in_intersection) flags, navsim's
    ``_calculate_ego_area`` semantics:

    - multiple_lanes: >1 LANE polygon contains at least one footprint corner
      AND no single lane polygon contains all 4 corners;
    - non_drivable: at least one corner outside EVERY drivable polygon
      (drivable = lanes + intersections here — the T4 bundle carries no carpark
      polygons, a documented deviation that can only fire inside carparks);
    - in_intersection: the RAW pose point (navsim: rear axle) inside any
      intersection polygon.

    ``ego_states`` are the NC/TTC state rows (x, y, heading at STATE_*);
    rings are ``[P, 2]`` polygon rings in the same center frame.
    Pieces sharing a parent ``lane_ids`` value form one lane. Without IDs,
    each ring is a separate lane.
    """
    import shapely
    from shapely.geometry import Polygon

    T = ego_states.shape[0]
    out = np.zeros((T, 3), dtype=bool)

    def _polys(rings):
        ps = []
        for ring in rings:
            ring = np.asarray(ring, dtype=np.float64)
            if ring.shape[0] >= 3:
                p = Polygon(ring)
                if p.is_valid and not p.is_empty:
                    ps.append(p)
        return ps

    if lane_ids is None:
        lanes = _polys(lane_rings)
    else:
        grouped: dict[Any, list] = {}
        for identity, ring in zip(lane_ids, lane_rings, strict=True):
            grouped.setdefault(identity, []).extend(_polys([ring]))
        lanes = [
            parts[0] if len(parts) == 1 else shapely.union_all(parts)
            for parts in grouped.values()
            if parts
        ]
    inters = _polys(intersection_rings)
    if not lanes and not inters:
        return out

    xs, ys, hs = (
        ego_states[:, STATE_X],
        ego_states[:, STATE_Y],
        ego_states[:, STATE_HEADING],
    )
    cxs, cys = ego_centers(xs, ys, hs, center_offset)
    corners = ego_corners(cxs, cys, hs, ego_length, ego_width)  # [T, 4, 2]
    corner_pts = shapely.points(corners.reshape(-1, 2)).reshape(T, 4)
    pose_pts = shapely.points(np.stack([xs, ys], axis=-1))

    # corner-in-polygon counts per lane polygon: [n_lanes, T]
    if lanes:
        lane_counts = np.stack(
            [shapely.contains(p, corner_pts).sum(axis=-1) for p in lanes]
        )  # corners per lane poly per t
        n_hit = (lane_counts > 0).sum(axis=0)  # lanes touched per t
        full = (lane_counts == 4).any(axis=0)  # some lane holds all corners
        out[:, 0] = (n_hit > 1) & ~full
    # drivable coverage per corner: corner in ANY (lane | intersection) poly
    drivable = lanes + inters
    if drivable:
        # Native areas with holes arrive as pieces; their internal seams are not road edges.
        covered = shapely.contains(shapely.union_all(drivable), corner_pts)
        out[:, 1] = ~covered.all(axis=-1)
    if inters:
        out[:, 2] = shapely.contains(shapely.union_all(inters), pose_pts)
    return out


@per_map
def _reference_areas(data):
    """The map's lanes and intersections and their unions, as shapely polygons.

    They are in the static scoring axes.
    """
    queries = map_queries(data)
    offset = static_map_geometry(data).offset
    lanes = [translate(p, xoff=-offset[0], yoff=-offset[1]) for p in queries.lane_polygons]
    intersections = [translate(p, xoff=-offset[0], yoff=-offset[1]) for p in queries.intersections]
    drivable = shapely.union_all(lanes + intersections)
    shapely.prepare(drivable)
    return SimpleNamespace(
        lanes=lanes,
        intersections=intersections,
        lane_index=shapely.STRtree(lanes),
        drivable=drivable,
        intersection=shapely.union_all(intersections),
    )


def map_area_flags(frame, states, length, width, center_offset):
    """Native parent-lane containment without rebuilding polygons per Scene."""
    registered = registration(frame)
    if not registered.static:
        lanes, _, _, intersections, ids, _ = map_layers(frame, registered)
        return ego_area_flags(
            states, lanes, intersections, length, width, center_offset, lane_ids=ids
        )
    geometry = _reference_areas(frame.map)
    states = scoring_states(frame, states)
    x, y, yaw = states[:, 0], states[:, 1], states[:, 2]
    corners = ego_corners(*ego_centers(x, y, yaw, center_offset), yaw, length, width)
    out = np.zeros((len(states), 3), dtype=bool)
    if not geometry.lanes and not geometry.intersections:
        return out
    pts = shapely.points(corners)
    box = shapely.box(*np.min(corners, axis=(0, 1)), *np.max(corners, axis=(0, 1)))
    nearby = geometry.lane_index.query(box)
    if len(nearby):
        counts = np.stack([shapely.contains(geometry.lanes[i], pts).sum(axis=-1) for i in nearby])
        out[:, 0] = ((counts > 0).sum(axis=0) > 1) & ~(counts == 4).any(axis=0)
    out[:, 1] = ~shapely.contains(geometry.drivable, pts).all(axis=-1)
    out[:, 2] = shapely.contains(geometry.intersection, shapely.points(states[:, :2]))
    return out


def simulate_poses(
    poses: np.ndarray,  # [B, T, 3] x, y, heading
    initial_velocity: np.ndarray,  # [B]
    wheel_base: float,
    dt: float,
) -> np.ndarray:  # [B, T, 11]
    """The PDM rollout on the CPU in float64; state 0 is the plan's first pose."""
    import torch

    from e2e_devkit.sim.proposals.enums import StateIndex
    from e2e_devkit.sim.proposals.torch_simulate import (
        TorchSimulatorConfig,
        simulate_proposals_torch,
    )

    plan = torch.as_tensor(poses, dtype=torch.float64)
    states = torch.zeros((*plan.shape[:2], 11), dtype=torch.float64)
    states[..., :3] = plan
    initial = states[:, 0].clone()
    initial[:, StateIndex.VELOCITY_X] = torch.as_tensor(initial_velocity, dtype=torch.float64)
    config = TorchSimulatorConfig(wheel_base=float(wheel_base), dt=dt)
    return simulate_proposals_torch(states, initial, config).numpy()
