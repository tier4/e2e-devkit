"""Closed-loop margin evaluators: does the ego keep clear of the road users that count?

One executed episode passes when the ego causes no collision (PDM scoring's NC
rule, ``contacts.collisions.first_contacts_torch`` through
``contacts.contact.episode_contacts``) and its closest box-to-box
distance to every road user that counts, in each role it counts in, stays at or
above that role's line. The lines are 0 m for now, so only a collision the ego
causes fails; the distances are still reported. Which road users count, and on
which rows, depends on the manoeuvre: see ``lane_change`` and ``avoidance``; a
pull-out takes the lane change's rule (``evaluator.MANOEUVRES``). In an easy scene
(``MarginReference.every_road_user``: no road user interacts with the ego), every
road user counts instead (``every_road_user``). The evaluator (``evaluator``) is
shared by every manoeuvre.

Not ``behavior.lane_change`` or ``behavior.object_avoidance``: those open-loop
evaluators score one planned trajectory per frame; this package judges a whole
executed closed-loop episode.
"""
