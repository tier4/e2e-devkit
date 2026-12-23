# Data augmentation: Scenes derived with a displaced ego

Scenes derived from a recording with the ego somewhere it was not: the join back onto the
recorded future, and the rigid shift of the ego that produces such Scenes. Both depend only on
`geometry`, `maps` and `data`; closed-loop label repair (`evaluation/closed_loop/label_repair.py`)
imports the join from here.

[frenet_join.py](frenet_join.py): `FrenetJoin` joins an ego at the origin, at its live speed,
back onto the recorded ego future, in batches on the recording's frame interval. It takes the
recorded poses `(C, 1 + T, 4)`, speeds and yaw rates `(C, 1 + T)` and the live speeds `(C,)`.
It returns the joined poses `(C, T, 4)`, speeds, yaw rates and whether each join is feasible:
the merge ends by the last step and stays within the named limits.
Closed-loop mining repairs its labels with it.

[ego_shift.py](ego_shift.py): a rigid shift of a Scene's ego, moved sideways and turned at its
current pose as a planner's training displaces it (`shift_offsets`), with its recorded history.
`check_shifts()` says per move why the shifted Scene is not usable (the lane region, the drivable
area and road borders, an agent at the current row) or hands its join on (`ShiftJoin`); a lateral
move may be a share of the room the ego has in its own lane or the lanes around it, capped by the
caller. `join_shifts()` joins the recorded futures of many Scenes with `FrenetJoin` in batches and
refuses a join that is infeasible, strays from the recorded ego or nears an agent's recorded box.
`shifted_scenes()` builds the shifted Scenes; the rows a joined future replaces have no
accelerations (masked). The ego box is `geometry.boxes.ego_box_params`; the agent boxes are the
Scene's own, read by `data.scene_boxes.sequence_row_boxes` without following track ids
(a polygon read as its enclosing box, one without its footprint left out; a box of unknown
heading refused; a box without a track id kept). The ego shift has no caller inside the devkit;
an ego-pose augmentation outside it uses it.
