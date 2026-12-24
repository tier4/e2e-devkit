# Changelog

What users of the devkit will notice in each release, newest first.

## Unreleased

- `pure_pursuit` with `longitudinal: autoware` now adds half the planned acceleration, as Autoware's
  longitudinal controller does with the node's trajectory. It used to command about half the
  acceleration and braking, so launches lagged and stops were weak: results from earlier versions
  are not comparable.
- `viz.render.chart` draws charts in the look of the rendered frames: small multiples of lines
  (`render_line_panels`) and labelled rows of dots against reference lines (`render_dot_rows`).
- `t4e2e closed-loop-report --margin-chart PATH` draws each margin case's runs against their line,
  and `t4e2e visualize --rollout ... --chart PATH` draws the rollouts' speed, road-border distance
  and distance to the recorded path (`evaluation.closed_loop.charts`). `RolloutTrace` reads the
  last two from a trace (`border_m`, `deviation_m`).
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
