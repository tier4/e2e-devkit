# Evaluate recorded and executed yielding Scenes

`RecordedYieldEpisode` is the offline entry point for the `yield_crossing`
evaluator, beside [margin's](margin-scene-evaluation.md). It needs no per-scene
target list: it picks the scene's targets from the recorded (human) drive, joins
broken tracks once on the recording and applies the same alias map to every
execution before evaluation, so every model run of a scene is judged on the same
targets and public IDs.

```python
from e2e_devkit.evaluation.closed_loop.yielding import RecordedYieldEpisode
from e2e_devkit.evaluation.evaluators.yield_crossing.evaluator import YieldCrossingEvaluator

# The scenario manifest supplies the kind, window and review exclusions.
episode = RecordedYieldEpisode(
    recorded_scene,
    kind="pedestrian_yield",  # or vehicle_yield
    window_rows=141,  # the scene window; later rows are the recording's tail
    ignored_track_ids=("known_tracking_error",),
)
evaluator = YieldCrossingEvaluator()
runs = {"model_a": executed_a, "model_b": executed_b}
results = {name: evaluator.evaluate_episode(episode.join(run).inputs) for name, run in runs.items()}
print(episode.pick.target_track_ids, episode.pick.reasons)  # the targets and why
print(episode.aliases)  # Keep this with results to inspect which IDs were joined.
```

## Yielding targets come from the recording

On the recording only:

1. the data layer joins short track gaps (`find_track_aliases`,
   [track preprocessing](scene-track-preprocessing.md));
2. `yield_crossing.targets.pick_targets` picks the scene's targets from the human
   drive with eight rules (`final`, `ov`, `vru`, `near_car`, `near_pedestrian`,
   `right_after`, `side_car`, `same_direction`; the module notes state each
   threshold, `TargetRules` holds them);
3. the picked road users' longer gaps are joined (`find_kept_track_joins`,
   `JoinRules`), and a pick observed for less than `min_track_s` is dropped with
   its joins.

One set of same-road-user tests (`StitchRules`, given as `stitch_rules` or as
`TargetRules.stitch`) decides the short gaps and the target joins. The episode
applies one alias map, the short gaps and the target joins together, to the
recording and to every execution, and keeps the picks with their reasons
(`episode.pick`) for provenance. Crosswalks come from the Scene map's crosswalk
lanelets unless the caller passes rings in the map's coordinates. Ignored IDs
are left out of every rule and are never judged. The default rules are tuned on
recorded yielding scenes; check new joins and picks before using them on another
tracker or dataset.

Each execution is checked against the recording as margin's are (the same Scene
and recording identities, a prefix of its clock, its coordinate frame and ego
shape, and the recording's route on each row where it carries one;
`closed_loop.recorded`). `episode.join(executed, references=...).inputs` is
the joined Scene with the yield reference beside the other references supplied, and
an existing yield reference is refused; the join also returns the observations it
dropped on tracker switch rows (`dropped_switch_rows`).

## Stored Scene invocation

`t4e2e evaluate-executed-scenes` runs this evaluator over stored recordings and executed
Scenes ([Closed-loop Scenes](closed-loop-scenes.md#2-judge-the-runs) for the command, the case tags
that give each Scene's kind, episode window and ignored track IDs, and the result files), with a
`yield_crossing` instance in its `evaluators.yaml`.

Each known annotation and ego time, in the recording and in every execution, must equal its own
row's time or be unknown (`require_grid_times`), as for the margin evaluator: an observation held
from an earlier message keeps that message's time and is refused, the Scene is listed in `refused`,
and its results are not written. An export that keeps held observations' message times needs them
set to their rows, or to unknown, before it is scored here.

For each case the command writes the pick (`target_track_ids`, `final_track_id`, the rules that
picked each target and `track_aliases`, the targets' longer-gap joins alone), the alias map (every
joined piece), per model the verdict (`passed`) with the evaluator's result, and the run's
observations the join dropped on tracker switch rows (`dropped_switch_rows`).
