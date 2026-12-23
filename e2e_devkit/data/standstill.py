"""The one speed that separates a stopped ego from a moving one."""

STANDSTILL_MPS = 0.5
"""The speed (m/s) under which the ego is stopped.

Every decision on whether the ego, read off its own odometry or plan, is stopped or moving takes a
parameter named `standstill_mps` with this default. The decisions are: the stop rules
(stop_overshoot, stop_line, yield_crossing), the margin evaluator's gate on the ego moving, the
lead-departure evaluator's set-off, the simulator's stuck rule, the comfort block's stuck flag, the
route-start and green-wait gates of list building, and the catalog's `frac_stopped`.

A quantity that is not "the ego is stopped" keeps its own value and says why beside it:

- a regime of a controller model (`PlacedTrackingExecutor.slow_mps`);
- a threshold that mirrors an Autoware node parameter (`drivers/controllers/longitudinal.py`);
- a speed read off a tracked box, which carries the tracker's jitter (`AVOIDED_OBJECT_STANDING_MPS`,
  `GREEN_WAIT_DEPARTING_MPS`);
- a moving/stopped pair with a gap between its two speeds;
- a published metric's constant (the PDM collision and time-to-collision kernels);
- the steering singularity guard (`sim/kinematics.py`).
"""
