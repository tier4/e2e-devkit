# Changelog

What users of the devkit will notice in each release, newest first.

## Unreleased

- Counts and limits below what an option takes are refused on the command line: `--max-scenes`,
  `--limit-per-scene`, `--center-stride`, `--workers` and `--launch-ranks` below 1, and a negative or
  non-finite `--keep`, `--older-than`, `--limit`, `--max-ego-accel` or audit limit. `datalist
  --max-scenes 0` used to build a list of one scene, and `database catalog prune` with a negative
  `--keep` or `--older-than` could remove versions that its defaults keep.
- With `--launch-ranks`, ranks on one GPU (a GPU listed several times in `CUDA_VISIBLE_DEVICES`) share
  their CPUs, instead of each keeping to its own part of them. `usable_cpus()` in a rank, and with it
  the thread count of the `autoware_control` controllers, is still the rank's equal share. Such a
  rank also starts with `OMP_NUM_THREADS` set to that share, unless you set it yourself; every OpenMP
  and BLAS library in it follows it.
- `evaluate-closed-loop` gives a driver that implements `BindsMapResources` the dataset's stored
  Lanelet2 OSM, as `evaluate-scene-open-loop` already did.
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
