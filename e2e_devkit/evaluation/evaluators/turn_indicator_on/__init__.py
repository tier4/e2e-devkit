"""Closed-loop timing of the turn indicator: was it on early enough before a move?

One executed episode holds one move, as its case says: a lane change, an avoidance (its move
out only) or a pull-out. ``moments`` finds on the run itself the move's reference row (the
timing is measured to it) and done row (an indicator first on after it is not this move's);
``rules`` scores the indicator's lead before the reference row:

| Move | Reference row | Done row |
|---|---|---|
| lane change | the box is no longer wholly in the start lane | the box is wholly in the target lane |
| avoidance | the box is no longer wholly in the start lane (one that never was, or never left it: the move's start) | 90 % of the furthest point out |
| pull-out | moving off | the box centre ``moved_m`` toward the road across the heading it stood at |

Timing is the lead over the full lead (3 s), clipped to `[0, 1]`.
"""
