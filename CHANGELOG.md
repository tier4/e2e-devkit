# Changelog

What users of the devkit will notice in each release, newest first.

## Unreleased

- Pair a controller with a vehicle model and score live or recorded batched replay.
- Run closed-loop CARLA scenarios with a planner and an optional controller.
- Install the T4Scene Python SDK from PyPI.

## 0.4.0 - 2026-12-23

The first public release.

- Read driving scenes in the [T4Scene](https://github.com/tier4/T4Scene) format, index them in a
  catalog, and select the windows to evaluate.
- Score plans in open loop with the NAVSIM v1 and v2 metrics, displacement errors and
  scenario-specific evaluators.
- Drive a planner in closed loop on recorded scenes, and judge the result.
- Connect a model by exporting its plans or by implementing a `Driver`.
