# Changelog

What users of the devkit will notice in each release, newest first.

## Unreleased

- A closed-loop job can simulate its traffic lights: `traffic_lights: {name: cycles, params: {seed: 0}}`
  puts fixed-time signals on the simulation's clock in place of the recorded ones, for the Driver, the
  red-light judge and `visualize --rollout`. The default is `recorded`. Rollout traces are of format 5: they
  name the tick and the traffic lights, and older ones no longer load.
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
