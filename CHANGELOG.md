# Changelog

What users of the devkit will notice in each release, newest first.

## Unreleased

- `viz.render.grid` lays pictures out in rows of cells, with text lines, labels, outlines, frames
  around blocks of cells, and header and footer lines. `grid_video` writes the same layout of video
  clips as an mp4.

## 0.4.0 - 2026-12-23

The first public release.

- Read driving scenes in the [T4Scene](https://github.com/tier4/T4Scene) format, index them in a
  catalog, and select the windows to evaluate.
- Score plans in open loop with the NAVSIM v1 and v2 metrics, displacement errors and
  scenario-specific evaluators.
- Drive a planner in closed loop on recorded scenes, and judge the result.
- Connect a model by exporting its plans or by implementing a `Driver`.
