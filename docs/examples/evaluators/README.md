# Evaluator examples

One file per built-in evaluator type, named by the type. Each holds an `evaluators` mapping
with every option of that type at its default value; a test keeps them equal to the code's
defaults. Copy an entry into a job configuration's `evaluators` mapping and change what you
need: an option left out takes the value shown here.

## Rules shared by every entry

- The key (`arrival:`, `epdms:`, ...) is the instance name: any nonempty label, used in
  reports and case assignments. Several instances may share a type with different options.
- `type` selects the implementation; it is the one required option, except that
  `turn_indicator` also requires `expected`.
- Numeric options are finite numbers, never booleans or null, unless an entry says otherwise.
- Behavior `horizon_s` is seconds after the Scene anchor: positive, a multiple of the nominal
  0.1 s interval and a whole number of the Scene's own steps. The prediction must cover it,
  and so must the recorded future where the evaluator reads one. It does not change the
  Source's window. A case's span (`span_policy`), when given, replaces it, up to the
  prediction's length.
- Map-reading behavior evaluators take `map_range_m` (metres, positive): they read the complete
  map primitives that meet the ego-aligned square `[-range, range]`. Predictions outside it do
  not fail coverage on that account, and the value is recorded in the diagnostics.
- `yield_crossing`, `margin`, `lane_goal` and `lead_departure` score an executed episode, so
  use `t4e2e evaluate-executed-scenes` for comparisons or `t4e2e evaluate` with
  a tagged reference. Pair `lane_goal` with `margin`.
- Use [saved-run evaluation](../../evaluation-runs.md) for `road_user_contact`,
  `speed_limit`, `time_to_collision`, `drac`, `weaving`,
  `sudden_acceleration`, `sudden_braking` and `unnecessary_stop`.
  The live open-loop job rejects metrics that require an executed drive.

| Category | Example | What it measures |
|---|---|---|
| Simulation | [simulation_health](simulation_health.yaml) | Completed attempts and execution errors, optionally filtered by simulator. |
| Drive | [road_user_contact](road_user_contact.yaml) | First contacts with tracked road users |
| Drive | [speed_limit](speed_limit.yaml) | Overspeed above the lanes' posted limits, scored as nuPlan does |
| Drive | [time_to_collision](time_to_collision.yaml) | Time-to-collision exposure: smallest TTC, TET and TIT |
| Drive | [drac](drac.yaml) | Deceleration rate to avoid a crash: the braking needed to avoid the contacts ahead |
| Drive | [weaving](weaving.yaml) | Side-to-side motion across the lanes: lateral reversals and wobble |
| Drive | [sudden_acceleration](sudden_acceleration.yaml) | Speeding up by 2.5 m/s2 or more |
| Drive | [sudden_braking](sudden_braking.yaml) | Slowing down by 2.5 m/s2 or more |
| Drive | [unnecessary_stop](unnecessary_stop.yaml) | Time standing still without a road user, red light, stop line or crosswalk to wait for |
| Behavior | [arrival](arrival.yaml) | Terminal position and heading agreement |
| Behavior | [departure](departure.yaml) | Displacement from the anchor |
| Behavior | [lane_follow](lane_follow.yaml) | Ego box and tyres against the route lanes and their painted lines |
| Behavior | [yield_progress](yield_progress.yaml) | Limited forward motion |
| Behavior | [simple_turn](simple_turn.yaml) | Pass: the ego box never touches a road border |
| Behavior | [object_avoidance](object_avoidance.yaml) | Clearance against recorded boxes |
| Behavior | [stop_line](stop_line.yaml) | Front-bumper position and stopping distance |
| Behavior | [stop_overshoot](stop_overshoot.yaml) | Stop-position overshoot along the route |
| Behavior | [lane_change](lane_change.yaml) | Recorded-direction lane-change completion |
| Trajectory | [prediction_error](prediction_error.yaml) | Displacement and heading errors |
| Trajectory | [trajectory_hit](trajectory_hit.yaml) | Per-horizon hit rate: lateral and longitudinal offsets from the recorded pose within a speed-scaled tolerance |
| Turn indicator | [turn_indicator](turn_indicator.yaml) | Pass: the predicted turn indicator is the expected one |
| Proposal score | [proposal_score](proposal_score.yaml) | PDMS / EPDMS of the predicted trajectory, ported from NAVSIM ([differences](../../scene-open-loop.md#differences-from-navsim)) |
| Closed loop | [yield_crossing](yield_crossing.yaml) | Crossing order, PET and entry gap of targets; at-fault contacts; route |
| Closed loop | [margin](margin.yaml) | Closest distance to the road users that count in a lane change, an avoidance or a pull-out; at-fault contacts |
| Closed loop | [lead_departure](lead_departure.yaml) | Set-off behind a lead vehicle: neither before the lead nor long after it |
| Closed loop | [lane_goal](lane_goal.yaml) | A lane change has 95% of the box in the route's target lane within 12 s (easy: 10 s) of the route's switch to it, an avoidance past the vehicle standing in its start lane, then 70% back in that lane, a pull-out off its stop with 70% in the route's lane |

Implementations follow the same names under
[`evaluation/evaluators`](../../../e2e_devkit/evaluation/evaluators).
