# Changelog

What users of the devkit will notice in each release, newest first.

## Unreleased

- `viz.render.chart` draws charts in the look of the rendered frames: small multiples of lines
  (`render_line_panels`) and labelled rows of dots against reference lines (`render_dot_rows`).
- Markers can be a `diamond` or a `triangle-right` and take an edge width. An unknown marker symbol
  or dash raises instead of drawing a triangle or a dotted line.
- `t4e2e evaluate` takes `--debug-images` and `--debug-videos`: a time-series graph, and a bird's-eye
  video, of every scored drive. `EvaluationRunner.evaluate` takes `on_result`, which sees each result
  with its diagnostics.
- New episode evaluator `unnecessary_stop`: how long an executed drive stood still without a road
  user, red light, stop line or crosswalk to wait for, with a score and a series per row.
- New episode evaluators `sudden_acceleration` and `sudden_braking`: whether an executed drive's
  speed changed by 2.5 m/s2 or more, averaged over 0.5 s, with the events, their time, the
  strongest value and a series per row.
- New episode evaluator `weaving`: how often an executed drive turned back across its lanes and
  how far it wobbled, passed or failed, with a series per row.
- New episode evaluator `drac`: the deceleration an executed drive would have needed to avoid the
  road users it was closing on (DRAC), its largest value, the time above a threshold, and a series
  per row.
- New episode evaluator `time_to_collision`: how close in time an executed drive came to touching a
  road user, with the smallest TTC, the time exposed (TET) and time integrated (TIT) below a
  threshold, and a series per row.
- New episode evaluator `speed_limit`: how far and how long an executed drive was above the lanes'
  posted speed limits, scored as nuPlan's speed-limit compliance does, with a series per row.
- `evaluate-scene-open-loop` exits with code 1 when a case failed, as `evaluate` and
  `evaluate-closed-loop` do, and logs which evaluators lost cases. It used to exit 0 without a
  message. The report is written as before, and has a new `evaluator_counts`: how many cases each
  evaluator scored, failed on or had no Scene or plan for. An evaluator that fails on every case is
  no longer just absent from the report.
- With `--launch-ranks`, ranks on one GPU (a GPU listed several times in `CUDA_VISIBLE_DEVICES`) share
  their CPUs, instead of each keeping to its own part of them. `usable_cpus()` in a rank, and with it
  the thread count of the `autoware_control` controllers, is still the rank's equal share. Such a
  rank also starts with `OMP_NUM_THREADS` set to that share, unless you set it yourself; every OpenMP
  and BLAS library in it follows it.
- `t4e2e database catalog refresh` refuses a devkit checkout with uncommitted changes, as
  `catalog build` does. `T4E2E_ALLOW_DIRTY=1` overrides it.
- `evaluate-closed-loop` gives a driver that implements `BindsMapResources` the dataset's stored
  Lanelet2 OSM, as `evaluate-scene-open-loop` already did.
- `pure_pursuit` with `longitudinal: autoware` now adds half the planned acceleration, as Autoware's
  longitudinal controller does with the node's trajectory. It used to command about half the
  acceleration and braking, so launches lagged and stops were weak: results from earlier versions
  are not comparable. It has the Autoware packages' default parameters: use `autoware_control` to
  simulate a specific vehicle.
- `object_avoidance` no longer passes a case in which no neighbour was observed during the judged
  time (`status_code` 2): the case has no verdict and its `success_rate_percent` is null, so success
  rates and pass counts can differ from those of earlier versions.
- Mining's `border_margin_m` defaults to 0 m instead of 0.1 m: a route's road-border offence, and with
  it the pseudo MpD, starts when the ego touches the border, and a repaired label is refused as
  `label_near_border` only when it touches or crosses one. A distance of exactly `border_margin_m`
  now counts as within the margin.
- Mining's `driven_m`, and with it the km of the pseudo MpD, leaves out the distance the simulator
  moves an ego on after a standstill, as `progress_m` does.

## 0.4.0 - 2026-12-23

The first public release.

- Read driving scenes in the [T4Scene](https://github.com/tier4/T4Scene) format, index them in a
  catalog, and select the windows to evaluate.
- Score plans in open loop with metrics ported from NAVSIM v1 and v2
  ([differences](docs/scene-open-loop.md#differences-from-navsim)), displacement errors and
  scenario-specific evaluators.
- Drive a planner in closed loop on recorded scenes, and judge the result.
- Connect a model by exporting its plans or by implementing a `Driver`.
