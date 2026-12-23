"""Scoring defaults, NavSim thresholds and time grids shared by the metric kernels."""

from typing import Final, Literal

#: Polygon annotations are left out of scoring (``annotations_to_boxes`` policy).
SCORING_POLYGON_POLICY: Final[Literal["filter"]] = "filter"

PDM_HORIZON_FRAMES = 40  # 4 s at 10 Hz -- the PDM scoring horizon
SCORING_WINDOW_HISTORY_FRAMES = 31
SCORING_WINDOW_FUTURE_FRAMES = 80

# Comfort thresholds, verbatim from the public reference planner's scoring constants.
MAX_ABS_MAG_JERK = 8.37  # [m/s^3]
MAX_ABS_LAT_ACCEL = 4.89  # [m/s^2]
MAX_LON_ACCEL = 2.40  # [m/s^2]
MIN_LON_ACCEL = -4.05
MAX_ABS_YAW_ACCEL = 1.93  # [rad/s^2]
MAX_ABS_LON_JERK = 4.13  # [m/s^3]
MAX_ABS_YAW_RATE = 0.95  # [rad/s]

# Extended comfort: RMS of the feature differences between two consecutive plans.
EC_MAX_ACCEL_RMS = 0.7  # [m/s^2]
EC_MAX_JERK_RMS = 0.5  # [m/s^3]
EC_MAX_YAW_RATE_RMS = 0.1  # [rad/s]
EC_MAX_YAW_ACCEL_RMS = 0.1  # [rad/s^2]

# Aggregation weights, verbatim from PDMScorerConfig; EPDMS adds extended comfort.
PROGRESS_WEIGHT = 5.0
TTC_WEIGHT = 5.0
LANE_KEEPING_WEIGHT = 2.0
HISTORY_COMFORT_WEIGHT = 2.0
EXTENDED_COMFORT_WEIGHT = 2.0
# [m] When the larger of the plan's and the reference's progress is at most this, the progress
# ratio is not used and ego progress is 1.
PROGRESS_DISTANCE_THRESHOLD = 5.0

LANE_KEEPING_DEVIATION_M = 0.5
LANE_KEEPING_HORIZON_S = 2.0
# The analyzer's queue exemption (epdms/subscores/lane_keeping.hpp defaults): a sample this slow
# that also covered no more than the queue progress over the trailing queue window is waiting,
# not drifting, and neither it nor the following queue release counts.
LANE_KEEPING_QUEUE_SPEED_MPS = 1.0
LANE_KEEPING_QUEUE_WINDOW_S = 1.0
LANE_KEEPING_QUEUE_PROGRESS_M = 1.5
LANE_KEEPING_QUEUE_RELEASE_S = 1.5
# The analyzer widens each signalled window by these before exempting it. Only the
# turn-indicator half is available on T4; see ``lane_change_exempt``.
LANE_KEEPING_LANE_CHANGE_PRE_S = 1.0
LANE_KEEPING_LANE_CHANGE_POST_S = 1.0
