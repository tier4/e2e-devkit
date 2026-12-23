"""T4 recording layouts and reader defaults."""

from __future__ import annotations

# --------------------------------------------------------------------------- #
# Temporal window
# --------------------------------------------------------------------------- #

# Spacing between consecutive training windows, in Scene rows.
DEFAULT_CENTER_STRIDE = 5

# --------------------------------------------------------------------------- #
# Window selection: the values `t4e2e datalist` offers as options, kept here so that building
# its command-line parser does not import the selection code (and torch)
# --------------------------------------------------------------------------- #

# History/future scopes exclude current. Indices count Scene rows.
TAG_SCOPES = ("current", "history", "future", "window")
# Reject pose discontinuities above recording noise: 30 m/s², not a driving limit.
DEFAULT_MAX_EGO_ACCEL = 30.0
# Route-start selection: a row moves at `STANDSTILL_MPS` or faster; the launch must come within
# this many seconds.
ROUTE_START_LAUNCH_WITHIN_S = 0.7
#: The recorded launch must come within this long (s): a longer stop at a green
#: light is waiting for something, even if no box shows it.
GREEN_WAIT_LAUNCH_HORIZON_S = 4.0

#: The agent annotations a list guarantees (``--annotations``), recorded in its filter.
#: ``none``: ego-only supervision. ``current``: the current row's boxes are available; a
#: scene without annotations is skipped. ``future``: the current and every future row's
#: boxes are available -- what the official PDM scorer grades collisions and time to
#: collision against, so a list it scores needs it.
ANNOTATION_SETTINGS: dict[str, dict[str, bool]] = {
    "none": {
        "include_annotations": False,
        "include_history_annotations": False,
        "include_future_annotations": False,
    },
    "current": {
        "include_annotations": True,
        "include_history_annotations": False,
        "include_future_annotations": False,
    },
    "future": {
        "include_annotations": True,
        "include_history_annotations": False,
        "include_future_annotations": True,
    },
}

# --------------------------------------------------------------------------- #
# LiDAR
# --------------------------------------------------------------------------- #

T4_LIDAR_PACK_NAME = "LIDAR_CONCAT"

# --------------------------------------------------------------------------- #
# Index and list formats: every Dataset uses the same storage contract.
# --------------------------------------------------------------------------- #
SCENE_INDEX_FORMAT = "t4_scene_dataset.v6"

ANCHOR_LIST_FORMAT = "t4_anchor_list.v1"
RANGE_LIST_FORMAT = "t4_range_list.v1"
