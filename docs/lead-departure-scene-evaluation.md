# Evaluate set-offs behind a lead vehicle

The `lead_departure` evaluator judges when the ego sets off behind a lead vehicle: it
stands behind the lead (at a red light, say), the lead sets off, and the ego should
follow, neither before the lead nor long after it. Scenes with the
`departure_with_lead_vehicle` label go to it.

| Outcome | When | Verdict |
|---|---|---|
| early | the ego sets off more than 0.5 s before the lead (`EARLY_LINE_S`) | fails |
| late | the ego sets off more than 3.2 s after the lead (`LATE_LINE_S`), or not before the episode ends | fails |
| in time | between the two | passes |
| run ended | the run ends before it sets off and less than `ROOM_AFTER_S` (the late line plus the speed fit's half window) after the lead's set-off: before it could be late | no verdict |

The lines are constants, not options: a judge with other lines is another rule.

## Times

Both set-offs are read at 0.5 m/s (`STANDSTILL_MPS`, the evaluator's `standstill_mps`),
with speeds from the slope of a straight line fitted to the positions within 0.2 s
(`SET_OFF_HALF_WINDOW_S`, the nearest whole number of rows; rows so far apart that it is
none are refused) either side of a row, one-sided at a run's ends:

- the ego's is the first time its speed along its heading rises through 0.5 m/s in the
  run's episode rows, interpolated between the two rows it rises between (the first row's
  time when it already moves there). Reversing does not count; a rise counts even when it
  stops again;
- the lead's is the case's `lead_departure_ns` tag, measured from its tracked positions in
  the recording: the last time its speed rose through 0.5 m/s before it kept moving, as a
  standing box's tracked speed jitters. The cases run with Autoware's perception replayer
  (`perception_mode` `replayer` in the case registry), where the lead sets off at its
  recorded time in every run; with the perception reproducer the tag's time would not hold.

The ego's speed is read off its poses, not the Scene's velocities, as the lead's time is.

## Preparing a case

```python
from e2e_devkit.evaluation.closed_loop.lead_departure import RecordedLeadDepartureEpisode
from e2e_devkit.evaluation.evaluators.lead_departure.evaluator import LeadDepartureEvaluator

evaluator = LeadDepartureEvaluator()
episode = RecordedLeadDepartureEpisode(
    recorded_scene,  # from the episode's first row
    window_rows=180,  # the episode's rows
    lead_departure_ns=lead_ns,  # when the lead set off, on the Scene's clock
    standstill_mps=evaluator.config.standstill_mps,  # the evaluator's standstill speed
)
result = evaluator.evaluate_episode(episode.join(executed_scene).inputs)
```

The evaluator reads the executed Scene from the episode's first row (the ego pose on every
row of a uniform time grid) and a `LeadDepartureReference` in `references["lead_departure"]`:
the lead's set-off on the Scene's clock and the episode's rows. Only the ego's motion is
read; contacts are not judged here.

The recording is refused (a `ValueError` naming why) when its ego moves, forwards or
backwards, at the episode's first row (the size of its speed there reaches `standstill_mps`),
or when the episode's first row is less than
`ROOM_BEFORE_S` (the early line's margin plus the speed fit's half window) before the lead's
set-off or its last row (the last before the episode end) less than `ROOM_AFTER_S` after it:
the speed fit reads that far either side of the lines. Each execution is checked against the
recording as margin's and yield's are (the same Scene and recording identities, a prefix of
its clock, its coordinate frame and ego shape, and the recording's route on each row where it
carries one); no track is joined. A run is judged on the
episode's rows only: rows after it (the future context of a stored Scene) do not count.

## Stored Scene invocation

`t4e2e evaluate-executed-scenes` runs this evaluator over stored recordings and executed
Scenes ([Closed-loop Scenes](closed-loop-scenes.md#2-judge-the-runs)), with a
`lead_departure` instance in its `evaluators.yaml`
([example](examples/evaluators/lead_departure.yaml)). When selected, this judge
requires a single valid `lead_departure_ns` timestamp. A missing or conflicting
timestamp leaves other labels on the same Scene eligible for scoring.
An `ignored_track_id` requires another eligible label on the Scene that uses track IDs,
even if the current job omits its judge.
Per model it writes the verdict and the evaluator's result. The aliases and dropped switch
rows are empty: no track is joined.

## Results

- Metrics: `success_rate_percent` (0 or 100, None without a verdict) and `delay_s` (the
  ego's set-off minus the lead's, in seconds; None without a set-off).
- Events: `early_departure` and `late_departure` (none without a verdict).
- `diagnostics["lead_departure"]`, schema 1: the configuration, the lines (`early_s`,
  `late_s`, `set_off_half_window_s`), `interval_s`, `window_rows`, `executed_rows` (the
  run's rows), `lead_departure_ns`, `ego_departure_ns` (None without a set-off; nanoseconds
  on the Scene's clock), `delay_s`, `outcome` (`early`, `late`, `in_time` or `run_ended`)
  and the fail reasons.
- `aggregate`: the episodes with a verdict, the passes, the pass rate (None without
  episodes) and the failures by outcome.
