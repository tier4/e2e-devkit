# Changelog

What users of the devkit will notice in each release, newest first.

## Unreleased

- With `--launch-ranks`, ranks on one GPU (a GPU listed several times in `CUDA_VISIBLE_DEVICES`) share
  their CPUs, instead of each keeping to its own part of them. `usable_cpus()` in a rank, and with it
  the thread count of the `autoware_control` controllers, is still the rank's equal share. Such a rank also starts with `OMP_NUM_THREADS`
  set to that share, unless you set it yourself; every OpenMP and BLAS library in it follows it.
- `pure_pursuit` with `longitudinal: autoware` now adds half the planned acceleration, as Autoware's
  longitudinal controller does with the node's trajectory. It used to command about half the
  acceleration and braking, so launches lagged and stops were weak: results from earlier versions
  are not comparable. It has the Autoware packages' default parameters: use `autoware_control` to
  simulate a specific vehicle.

## 0.4.0 - 2026-12-23

The first public release.

- Read driving scenes in the [T4Scene](https://github.com/tier4/T4Scene) format, index them in a
  catalog, and select the windows to evaluate.
- Score plans in open loop with the NAVSIM v1 and v2 metrics, displacement errors and
  scenario-specific evaluators.
- Drive a planner in closed loop on recorded scenes, and judge the result.
- Connect a model by exporting its plans or by implementing a `Driver`.
