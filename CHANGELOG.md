# Changelog

What users of the devkit will notice in each release, newest first.

## Unreleased

- `pure_pursuit` with `longitudinal: autoware` now adds half the planned acceleration, as Autoware's
  longitudinal controller does with the node's trajectory. It used to command about half the
  acceleration and braking, so launches lagged and stops were weak: results from earlier versions
  are not comparable.
- `t4e2e evaluate-executed-scenes` and `t4e2e evaluate` can score how early a lane change, an
  avoidance or a pull-out is signalled and how well the signal is kept, as two separate scores,
  with the optional `turn_indicator_on` evaluator. It never changes a verdict.

## 0.4.0 - 2026-12-23

The first public release.

- Read driving scenes in the [T4Scene](https://github.com/tier4/T4Scene) format, index them in a
  catalog, and select the windows to evaluate.
- Score plans in open loop with the NAVSIM v1 and v2 metrics, displacement errors and
  scenario-specific evaluators.
- Drive a planner in closed loop on recorded scenes, and judge the result.
- Connect a model by exporting its plans or by implementing a `Driver`.
