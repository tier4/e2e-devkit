"""Closed-loop use of the turn indicator: was it on early enough before a move, and on for the time it should be?

One executed episode holds one move, as its case says: a lane change, an avoidance (its move
out only) or a pull-out. ``moments`` finds on the run itself the move's reference row (the
timing is measured to it) and done row (the indicator is kept until it; one first on after it
is not this move's); ``rules`` scores the run's indicator on them:

| Move | Reference row | Done row |
|---|---|---|
| lane change | the box is no longer wholly in the start lane | the box is wholly in the target lane |
| avoidance | the box is no longer wholly in the start lane (one that never was, or never left it: the move's start) | 90 % of the furthest point out |
| pull-out | moving off | the box centre ``moved_m`` toward the road across the heading it stood at |

Two independent scores, 0 to 1:

- timing: the lead over the full lead (3 s), clipped;
- keeping: time on x direction. Time on is lowered by off too soon, a gap and off too late;
  direction is 0 with the other side or the hazard lights.
"""
