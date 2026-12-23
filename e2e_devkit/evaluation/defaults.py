"""Reviewed defaults that the closed-loop evaluators apply outside ``contacts.contact``.

Each evaluator's configuration starts from these values, so they are kept in one place; the at-fault
rule's oncoming-in-lane exception (``contacts.contact``) reads ``ONCOMING_HEADING_DEG``,
``ONCOMING_MIN_MPS`` and ``LANE_TOLERANCE_M`` here too. ``contacts.contact`` keeps the defaults of
the at-fault rule it applies (``REAR_HEADING_DEG``, ``SPEED_HALF_WINDOW_S``).
"""

# A road user seen for less than this is a detection blip: never judged, never a collision.
# Each evaluator leaves such road users out before it judges any (its ``min_track_s``).
MIN_TRACK_S = 1.0

# A lane grown along a drive's path follows its lanelets as far as they lie within this
# of the path (``contacts.lane_layout.PathLaneLayout.start_lanes``, its ``reach_m``).
START_LANE_REACH_M = 4.0

# A point up to this far outside a lane still counts as inside it: a wide vehicle in a
# narrow lane pokes a few centimetres over its lines (``lane_layout``, its ``tolerance_m``).
LANE_TOLERANCE_M = 0.1

# The oncoming constants are shared: the margin and yield-crossing evaluators' ``oncoming_*``
# settings take them, and each applies them its own way (yield-crossing: the first row within
# ``ONCOMING_RANGE_M`` of the recorded ego where the road user moves at least ``ONCOMING_MIN_MPS``
# and its heading is more than ``ONCOMING_HEADING_DEG`` off the ego's; margin: the median heading
# over the near rows, and ``ONCOMING_MIN_MPS`` only as the 90th-percentile speed of a pedestrian
# or bicycle, see ``margin.avoidance``). ``ONCOMING_HEADING_DEG`` is also the heading test of
# the at-fault rule's oncoming-in-lane exception (``contacts.contact.oncoming_vehicles``), and
# ``ONCOMING_MIN_MPS`` the least speed of a vehicle it excuses.
ONCOMING_HEADING_DEG = 120.0
ONCOMING_RANGE_M = 60.0
ONCOMING_MIN_MPS = 1.0

# A tracked vehicle whose median fitted speed over a window is below this stands: the avoided
# object of avoidance (the margin evaluator's `standing_mps`; the lane goal's blocking vehicle
# has a stricter line). A tracked box's speed carries the tracker's jitter, so the line is
# higher than the ego's `STANDSTILL_MPS`, which is read off its odometry.
AVOIDED_OBJECT_STANDING_MPS = 1.0

# The seconds a behavior or displacement evaluator judges when it names no horizon.
DEFAULT_HORIZON_S = 8.0
