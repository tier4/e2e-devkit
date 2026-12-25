# Changelog

What users of the devkit will notice in each release, newest first.

## Unreleased

- With `--launch-ranks`, ranks on one GPU (a GPU listed several times in `CUDA_VISIBLE_DEVICES`) share
  their CPUs, instead of each keeping to its own part of them. `usable_cpus()` in a rank, and with it
  the thread count of the `autoware_control` controllers, is still the rank's equal share. Such a
  rank also starts with `OMP_NUM_THREADS` set to that share, unless you set it yourself; every OpenMP
  and BLAS library in it follows it.
- `evaluate-closed-loop` gives a driver that implements `BindsMapResources` the dataset's stored
  Lanelet2 OSM, as `evaluate-scene-open-loop` already did.
- In closed loop, an ego that starts within `goal_reach_m` of its goal, such as one that waits at a
  light for the whole row, now ends there only once the last recorded frame is served, in the
  `reproducer` mode as in the `replayer` mode. Such a row used to end as `goal`, and pass, before its
  first tick. Its results are not comparable with earlier versions; other rows are unchanged.
- `pure_pursuit` with `longitudinal: autoware` now adds half the planned acceleration, as Autoware's
  longitudinal controller does with the node's trajectory. It used to command about half the
  acceleration and braking, so launches lagged and stops were weak: results from earlier versions
  are not comparable. It has the Autoware packages' default parameters: use `autoware_control` to
  simulate a specific vehicle.
- Mining's `border_margin_m` defaults to 0 m instead of 0.1 m: a route's road-border offence, and with
  it the pseudo MpD, starts when the ego touches the border, and a repaired label is refused as
  `label_near_border` only when it touches or crosses one. A distance of exactly `border_margin_m`
  now counts as within the margin.

## 0.4.0 - 2026-12-23

The first public release.

- Read driving scenes in the [T4Scene](https://github.com/tier4/T4Scene) format, index them in a
  catalog, and select the windows to evaluate.
- Score plans in open loop with the NAVSIM v1 and v2 metrics, displacement errors and
  scenario-specific evaluators.
- Drive a planner in closed loop on recorded scenes, and judge the result.
- Connect a model by exporting its plans or by implementing a `Driver`.
