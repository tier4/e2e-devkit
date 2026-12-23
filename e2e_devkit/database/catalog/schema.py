"""Arrow schemas for the catalog's Parquet tables.

The schemas are explicit, not inferred.  Inference across many scenes decides
a column's type from whichever scene it reads first, so one all-``None`` column
in scene one makes every later value a conversion error -- and a column that is
``int64`` in one file and ``double`` in the next fails the whole scan at query
time rather than at write time.

Widths are chosen per column: ``turn`` is three values, ``valid`` is a flag, and a
box's geometry is measured in float32 by the converter, so 64-bit columns would
double the bytes and overstate the precision.
"""

from __future__ import annotations

import pyarrow as pa

SCHEMA_VERSION = 12

__all__ = [
    "AGENT_BOX",
    "CALIBRATION",
    "FRAME",
    "ROUTE_PRIMITIVE",
    "SCENE",
    "SCENE_CAMERA",
    "SCENE_TAG",
    "TABLES",
    "TAG_INTERVAL",
    "TAG_VALUE",
    "TRACK",
]


SCENE = pa.schema(
    [
        ("scene_id", pa.int64()),
        ("scene_dir", pa.string()),
        # What the Scene states about itself: SceneMetadata.vehicle_id,
        # MapReference.sha256, SceneMetadata.object_annotation_source. NULL where it states nothing.
        ("vehicle_id", pa.string()),
        ("map_sha256", pa.string()),
        ("annotation_source", pa.string()),
        ("n_frames", pa.int64()),
        ("lidar_first_frame", pa.int64()),
        ("lidar_frames", pa.int64()),
        ("frame_offset", pa.int64()),
        ("content_digest", pa.string()),
        ("format_version", pa.int64()),
        ("has_lidar_pack", pa.bool_()),
        ("goal_x", pa.float32()),
        ("goal_y", pa.float32()),
        ("goal_heading", pa.float32()),
        ("wheel_base", pa.float32()),
        ("ego_length", pa.float32()),
        ("ego_width", pa.float32()),
        ("t_start_us", pa.int64()),
        ("t_end_us", pa.int64()),
        ("speed_mean", pa.float32()),
        ("speed_max", pa.float32()),
        ("frac_stopped", pa.float32()),
        ("accel_min", pa.float32()),
        ("accel_max", pa.float32()),
        ("yaw_rate_absmax", pa.float32()),
        ("path_length_m", pa.float32()),
        ("min_x", pa.float32()),
        ("max_x", pa.float32()),
        ("min_y", pa.float32()),
        ("max_y", pa.float32()),
        ("readable", pa.bool_()),
        ("error", pa.string()),
    ]
)


FRAME = pa.schema(
    [
        ("scene_id", pa.int64()),
        ("frame_index", pa.int32()),
        ("timestamp_us", pa.int64()),
        ("x", pa.float32()),
        ("y", pa.float32()),
        ("heading", pa.float32()),
        ("vx", pa.float32()),
        ("vy", pa.float32()),
        ("ax", pa.float32()),
        ("ay", pa.float32()),
        ("speed", pa.float32()),
        ("yaw_rate", pa.float32()),
        ("steering", pa.float32()),
        ("turn", pa.int8()),
        ("cam_bits", pa.int64()),
        # Objects the frame's row labels.
        ("n_agents", pa.int64()),
        # The signal of the nearest signalised route lanelet ahead, as a t4scene
        # SignalState (0 UNKNOWN, 1 RED, 2 YELLOW, 3 GREEN, 4 WHITE); NULL without one.
        ("tl_route", pa.int8()),
        # Localisation quality: the EKF's own uncertainty in this pose (the x and y
        # variances of the Scene's ``ego.position_covariances_3d``). Every other
        # column here treats x/y/heading as exact; these say when they are not.
        # NULL where the recording has no covariance.
        ("cov_xx", pa.float32()),
        ("cov_yy", pa.float32()),
    ]
)


TRACK = pa.schema(
    [
        ("track_id", pa.int64()),
        ("scene_id", pa.int64()),
        # The Scene's own track id.
        ("track_key", pa.string()),
        # The public PerceptionLabelV1, and the source's class name beside it.
        ("label", pa.int16()),
        ("class_name", pa.string()),
        ("first_frame", pa.int64()),
        ("last_frame", pa.int64()),
        ("n_boxes", pa.int64()),
        # The largest speed any of the track's boxes states (m/s).
        ("max_speed", pa.float32()),
        ("min_distance_m", pa.float32()),
    ]
)


AGENT_BOX = pa.schema(
    [
        ("scene_id", pa.int64()),
        ("frame_index", pa.int32()),
        ("box_index", pa.int32()),
        ("x", pa.float32()),
        ("y", pa.float32()),
        ("z", pa.float32()),
        ("width", pa.float32()),
        ("length", pa.float32()),
        ("height", pa.float32()),
        ("yaw", pa.float32()),
        ("vx", pa.float32()),
        ("vy", pa.float32()),
        ("label", pa.int16()),
        ("track_id", pa.int64()),
        # The partition key: the scene's annotation source (``unknown`` when it states none).
        ("source", pa.string()),
    ]
)


SCENE_CAMERA = pa.schema(
    [
        ("scene_id", pa.int64()),
        ("channel", pa.string()),
        ("ordinal", pa.int16()),
        ("storage", pa.string()),
        ("present_frames", pa.int64()),
        ("calibration_id", pa.int64()),
        ("sync_mean_ms", pa.float32()),
        ("sync_std_ms", pa.float32()),
        ("sync_min_ms", pa.float32()),
        ("sync_max_ms", pa.float32()),
        ("sync_usable", pa.bool_()),
        ("sync_reason", pa.string()),
    ]
)


ROUTE_PRIMITIVE = pa.schema(
    [
        ("scene_id", pa.int64()),
        ("segment_index", pa.int32()),
        ("primitive_index", pa.int32()),
        ("primitive_id", pa.int64()),
        ("preferred", pa.bool_()),
    ]
)

SCENE_TAG = pa.schema(
    [
        ("scene_id", pa.int64()),
        ("tag_id", pa.int64()),
        # The scene's LiDAR frames the interval covers, ``[first_frame, last_frame)``.
        ("first_frame", pa.int32()),
        ("last_frame", pa.int32()),
    ]
)


#: One interval of a tag product's tag sets (``--tags``), on the recording clock.
TAG_INTERVAL = pa.schema(
    [
        ("tag_id", pa.int64()),
        ("source", pa.string()),
        ("taxonomy_version", pa.string()),
        ("vehicle_id", pa.string()),
        ("start_us", pa.int64()),
        ("end_us", pa.int64()),
        ("key_us", pa.int64()),
    ]
)

#: Every ``key:value`` tag of a ``tag_interval``, one row each.
TAG_VALUE = pa.schema(
    [
        ("tag_id", pa.int64()),
        ("key", pa.string()),
        ("value", pa.string()),
    ]
)


CALIBRATION = pa.schema(
    [
        ("calibration_id", pa.int64()),
        ("digest", pa.string()),
        ("intrinsics", pa.binary()),
        ("extrinsics", pa.binary()),
        ("fx", pa.float32()),
        ("fy", pa.float32()),
        ("cx", pa.float32()),
        ("cy", pa.float32()),
    ]
)


#: Every table a build writes, and the schema it must match.
TABLES = {
    "scene": SCENE,
    "frame": FRAME,
    "track": TRACK,
    "agent_box": AGENT_BOX,
    "scene_camera": SCENE_CAMERA,
    "route_primitive": ROUTE_PRIMITIVE,
    "scene_tag": SCENE_TAG,
    "tag_interval": TAG_INTERVAL,
    "tag_value": TAG_VALUE,
    "calibration": CALIBRATION,
}
