"""Closed-loop lane goal: does a lane change, an avoidance or a pull-out get into the lane its route asks for, inside the window?

The manoeuvre itself must finish, at the easy and the normal level alike. The lanes come from the
route on the first row (``route_lanes``), never from the recorded (human) drive.

When the ego's box centre lies on a preferred lanelet on the first row, the start lane runs along
the preferred lanelets from it up to the route's sideways shift. A lane change that starts off the
preferred lane, and every pull-out, take the preferred lane of the route segment they start in
instead. A lane change takes it only when that lane is one lane beside its start; a pull-out also
from beside the route (``evaluator.pull_out_target``).

- A lane change finishes when at least ``complete_share`` of the ego's box is in its target lane
  (the preferred lanelets from the shift up to the next one) within ``complete_within_s``
  (``complete_within_easy_s`` in an easy scene) of the
  run's own reaching it, inside the window.
- An avoidance finishes when its rear bumper is past the blocking vehicle and at least
  ``lane_share`` of its box is back in the start lane on a row at or after the one it got past.
  The blocking vehicle is the nearest vehicle standing still or nearly, with part of its box in
  the start lane, wholly ahead of the ego.
- A pull-out finishes when, on the window's last row, it has left its stop and that share of its
  box is in its target lane.

This package never judges collisions: run the ``margin`` evaluator beside it.
``evaluation.closed_loop.margin.scene_verdict`` combines the two verdicts for a case with a lane
goal.

A lane goal has no verdict when:

- the route gives no lane to judge: an avoidance starts off the preferred lane; a run starts on no
  lanelet of a route segment that prefers a lane and, for a pull-out, none is within
  ``off_route_reach_m``; or, for a lane change, the route asks for no lane change, a double one,
  or one to a lanelet that is not beside it;
- a lane change starts in its target lane;
- an avoidance has no blocking vehicle;
- a run ends before its window without having reached its goal (a lane change that missed its
  deadline fails instead).

The rules are in ``rules``; ``evaluator`` measures them on the map.
"""
