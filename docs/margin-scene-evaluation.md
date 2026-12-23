# Evaluate recorded and executed margin Scenes

`RecordedMarginEpisode` is an explicit offline entry point for the margin
evaluator. It builds `MarginReference` from the recorded ego and scenario
metadata, finds broken-track joins once on the recording, and applies the same
map to every execution before evaluation. The evaluator consumes the resulting
public Scene IDs for both distance and collision checks. No Source runs joining
automatically. EPDMS reads the same IDs, and associates geometrically only boxes without one.

Every margin threshold remains **0 m**. Distances are reported; only contacts
judged to be the ego's fault fail under these defaults. The avoidance heading
threshold stays at 120 degrees.

```python
from e2e_devkit.evaluation.closed_loop.margin import RecordedMarginEpisode
from e2e_devkit.evaluation.evaluators.margin.evaluator import MarginEvaluator

# The scenario manifest supplies the manoeuvre, window and review exclusions.
episode = RecordedMarginEpisode(
    recorded_scene,
    kind="avoidance",  # lane_change, avoidance or pull_out
    window_rows=100,
    ignored_track_ids=("known_tracking_error",),
    trailing_vehicle=False,
)
evaluator = MarginEvaluator()
runs = {"model_a": executed_a, "model_b": executed_b}
results = {name: evaluator.evaluate_episode(episode.join(run).inputs) for name, run in runs.items()}
print(episode.aliases)  # Keep this with results to inspect which IDs were joined.
```

The recorded Scene must have known ego poses on every row, annotations and a
uniform clock. Each execution must use the same Scene and recording identities,
coordinate frame, and ego shape. Its timestamps must start at the recording's
first row and form a prefix of that recording. On each row where it carries a route,
that route must be the recording's; the joined execution carries the recording's route
on its rows (a simulator run records none). An early-ending execution keeps
the whole recorded reference: the evaluator judges it on its own rows and
records `window_rows`, `executed_rows` and `recorded_rows`, so a shortened run
can be told apart from a complete one. Avoidance reads its roles on the window's
rows only, so they are a complete run's once `executed_rows` reaches
`window_rows` plus the speed fit's half window (`speed_half_window_s`), or
`recorded_rows`. Known annotation and ego measurement times must align to Scene
rows. Other origins or time intervals need explicit alignment before this call.
Scenes are borrowed read-only; build model-owned caches after joining.

`episode.join(executed, references=...)` returns the run's `EpisodeEvaluatorInput`
(`inputs`: the joined Scene and the margin reference, beside the other references
supplied) together with the observations that the join dropped on tracker switch
rows (`dropped_switch_rows`, (track ID, row) pairs).
Yielding has its own preparation,
`closed_loop.yielding.RecordedYieldEpisode`, which picks the targets on the
recording ([yield Scene evaluation](yield-scene-evaluation.md)).
It refuses an existing margin reference rather than replacing it silently.

An easy lane change or avoidance (no road user interacts with the ego) is judged with
`MarginReference(every_road_user=True)`, which `RecordedMarginEpisode` sets from
`every_road_user`: every candidate road user counts as a road user on every row, whatever
the manoeuvre, and `trailing_vehicle` is refused. The lane goal reads it too: an easy lane
change has less time ([below](#the-lane-goal-lane-changes-avoidances-and-pull-outs)).
`diagnostics["margin"]["every_road_user"]` records the mode in every result, and
`diagnostics["lane_goal"]["every_road_user"]` in every lane-goal result.

## Stored Scene invocation

`t4e2e evaluate-executed-scenes` runs this evaluator over stored recordings and executed
Scenes ([Closed-loop Scenes](closed-loop-scenes.md#2-judge-the-runs) for the command, the case tags
that give each Scene's scenario and the result files), with a `margin` and a `lane_goal`
instance in its `evaluators.yaml`. Per model it writes the alias map, metrics,
verdict, contacts, distances and configuration, and the run's observations that the join dropped on
tracker switch rows (`dropped_switch_rows`: the run's `track_id`, its public `owner` in the aliases,
the judged Scene's row as `tick`, counted from `start_row`, and that row's `timestamp_ns`; empty for
most runs). The Python API accepts `MarginConfig` and `StitchRules` for explicit threshold
changes. Matching tolerances originated in yielding scenes; inspect new joins for a new tracker or
dataset before production use.

## The lane goal: lane changes, avoidances and pull-outs

A lane change, an avoidance or a pull-out must finish its manoeuvre, at the easy and the
normal level: the `lane_goal` evaluator (`evaluators/lane_goal`) judges that, and margin
judges the collisions. Such a case passes when both pass.

- **Margin counts every road user in an easy scene** (a lane change or an avoidance with
  no road user that interacts with the ego). No road user plays a role there, so margin
  picks none: every candidate road user counts as a road user (`line_m["road_user"]`,
  0 m) on every row margin counts, instead of the manoeuvre's roles
  (`MarginReference.every_road_user`). Contacts are judged as in every scene: a
  collision the ego causes fails. The diagnostics record the mode (`every_road_user`)
  in every result. A normal scene keeps the manoeuvre's roles.
- **The goal lane comes from the route**, not from the recorded drive. When the ego's
  box centre lies on a preferred lanelet of the route (the lanelet each route segment
  prefers) on the first row, that is the start. Walking the route's preferred lanelets
  from there, each either continues the one before it (its successor in the map) or
  not: the first that does not is the sideways shift, the lane change the route asks
  for. The start lane runs from the start to the shift.
- **A start off the preferred lane** (a lane change into the lane the route already
  prefers; a pull-out from a stop bay or the shoulder) takes the segment's lane: the
  preferred lanelet of the route segment holding a lanelet under the box centre (of the
  segments that prefer a lane) or, for a pull-out on none, the route lanelet nearest it
  within `off_route_reach_m` (5 m), with the preferred lanelets that continue it. A lane
  change never borrows a lanelet beyond its box centre: the borrowed segment's lane may be
  its own lane's continuation, which a run that stays would pass. A lane change takes it
  only one lane beside its start (else `double_lane_change` or `not_a_lane_change`, as
  from the preferred lane). A lane change that starts on the preferred lane keeps the
  route's shift as its target, never the segment's lane.
- **Lane change**: the target lane is the shifted lanelet and the preferred
  lanelets that continue it up to the next shift: it starts at the shift, not
  beside the start lane before it. The shift
  counts only one lane beside the start lane (lateral neighbours in the map, or
  beside its last lanelet where the start lane ends). Pass when at least `complete_share`
  (95%) of the ego's box is in the target lane (widened by 0.1 m, as margin's) within
  `complete_within_s` (12 s; in an easy scene, with no gap to wait for,
  `complete_within_easy_s`, 10 s) of the route's switch, which the run reaches when its box
  centre passes the start of the target lane (on the first row when it starts past it).
  The clock is the run's own, not the recorded drive's. Drifting out again later does not
  undo it. Later than that fails (`not_complete_in_time`). A window that ends before the
  deadline, or before the run reaches the switch, ends the time too
  (`not_in_target_lane`).
- **Avoidance**: the goal lane is the start lane. The blocking vehicle is the
  nearest vehicle standing still or nearly (median fitted speed below `standing_mps`,
  0.5 m/s, stricter than margin's avoided-object rule so slow traffic queued at the
  lane's edge is not taken for it; never one in `ignored_track_ids`) with at least
  `blocking_share` (10%) of its box in the start lane where first seen (a car parked
  tight against the lane's edge has little of it in), wholly
  ahead of the ego's front bumper on the first row along the start lane's
  centreline, and ending before the start lane does (a vehicle beside the ego is
  not in its way; past the lane's end, where a vehicle ends along it is unknown). Pass
  when, its rear bumper past the vehicle's far end, at least `lane_share` of its
  box is back in the start lane on a row inside the window; drifting out again
  later, for a turn ahead, does not undo it. Stopping behind it, giving up or
  being too slow fails (`not_past_vehicle`); getting past it but never back in the
  lane fails (`not_in_start_lane`).
- **Pull-out**: the goal lane is the segment's lane beside its stop. Pass when, on the
  window's last row, it has left its stop (its rear bumper past where its front bumper
  was on the first row, along that lane: the whole box clear of where it stood) and at
  least `lane_share` of its box is in the lane. A stop area beside or in the lane can
  hold much of the box in it from the start, so the share alone does not pass. Not
  leaving fails (`not_left_stop`); leaving but not in the lane fails
  (`not_in_target_lane`).
- **No verdict** (`None`) when the route gives no lane to judge: an avoidance starts off
  the preferred lane (`starts_off_preferred`), a run starts on no lanelet of a route
  segment that prefers a lane (a pull-out: and none is within `off_route_reach_m`)
  (`starts_off_route`), the route keeps its lane
  (`no_lane_change`), the lane it asks for lies two lanes or more from the ego's
  lane (`double_lane_change`) or not beside it (`not_a_lane_change`), from the preferred
  lane or from a start off it; when a lane change starts in
  its target lane (`starts_in_target`); without a blocking vehicle
  (`no_blocking_vehicle`); or when a run ended before its window without reaching its
  goal (`run_ended`; a lane change that missed its deadline fails instead). A run the
  simulator stopped early (on a collision, at its goal, or by an error) is judged on its
  own rows. Leaving the road is not checked.
  When the recorded drive itself gets `starts_off_preferred`, `starts_off_route`, a route code
  (`no_lane_change`, `double_lane_change`, `not_a_lane_change`),
  `starts_in_target` or `no_blocking_vehicle`, the window needs fixing, not the
  model: these are decided on the first row or by the scene, which every run
  shares. The scenario selector's preferred-lane checks
  (validation-scenario-selector) start each case on the preferred lane, moving its
  start or leaving it out, and leave out lane changes whose route asks for none.

The scene verdict is a three-state AND: any `false` gives `false`, else any
`null` (no verdict) gives `null`, else `true`. A lane goal without a verdict because the
run ended before its window (`run_ended`) counts at every level: the run, not the scene, has
none. Any other lane goal without a verdict (the scene gives it nothing to judge, say
`no_blocking_vehicle`) leaves margin's verdict in a normal scene, so the lane goal there adds
failures only; an easy scene, judged on its manoeuvre, has no verdict without one
(`scene_verdict`'s `easy`: the case's level).

Every judged lane change, avoidance and pull-out (`difficulty:<label>=easy` or
`=normal`) gets `lane_goal` in its scenario, so the command needs a `lane_goal`
evaluator in the file; an easy lane change or avoidance also gets `every_road_user`. An
easy avoidance tagged with a trailing vehicle is refused (a trailing vehicle interacts
with the ego), as is a case whose recording has no route on its first row (the lane goal
reads it).

In Python:

```python
from e2e_devkit.evaluation.evaluators.lane_goal.evaluator import LaneGoalEvaluator
from e2e_devkit.evaluation.evaluators.margin.evaluator import MarginEvaluator
from e2e_devkit.evaluation.closed_loop.margin import RecordedMarginEpisode, scene_verdict

episode = RecordedMarginEpisode(
    recorded_scene, kind="avoidance", window_rows=120, lane_goal=True, every_road_user=True
)
inputs = {name: episode.join(run).inputs for name, run in runs.items()}  # each run joined once
margins = {name: MarginEvaluator().evaluate_episode(i) for name, i in inputs.items()}
goal = LaneGoalEvaluator()
goals = {name: goal.evaluate_episode(i) for name, i in inputs.items()}
scene_passed = {name: scene_verdict(margins[name], goals[name], easy=True) for name in runs}
```

`t4e2e evaluate-executed-scenes` gives each model of a case `passed` (the scene verdict:
margin's alone without a lane goal) with the margin `result` and, for a case with a lane
goal, the `lane_goal` result, and the
[`turn_indicator_on`](examples/evaluators/turn_indicator_on.yaml) result when the file has it.
