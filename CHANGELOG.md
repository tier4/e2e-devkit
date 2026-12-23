# Changelog

What users of the devkit will notice in each release, newest first.

## Unreleased

- `viz.render.chart` draws charts in the look of the rendered frames: small multiples of lines
  (`render_line_panels`) and labelled rows of dots against reference lines (`render_dot_rows`).
- Markers can be a `diamond` or a `triangle-right` and take an edge width. An unknown marker symbol
  or dash raises instead of drawing a triangle or a dotted line.

## 0.4.0 - 2026-12-23

The first public release.

- Read driving scenes in the [T4Scene](https://github.com/tier4/T4Scene) format, index them in a
  catalog, and select the windows to evaluate.
- Score plans in open loop with the NAVSIM v1 and v2 metrics, displacement errors and
  scenario-specific evaluators.
- Drive a planner in closed loop on recorded scenes, and judge the result.
- Connect a model by exporting its plans or by implementing a `Driver`.
