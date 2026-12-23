# Documentation

Start with [installation](../README.md#installation), then pick a subject. Each subject
has one document; the others link to it. For the exact command surface use
`uv run --no-sync t4e2e --help` and `uv run --no-sync t4e2e <command> --help`.

| Subject | Document |
|---|---|
| First steps, from a simulated drive to a score | [Tutorial](tutorial.ipynb) |
| Dataset storage, manifests, creation, reading and consumer data lists | [T4Scene datasets](datasets.md) |
| Data requirements, data lists, reading windows, plan export, Driver plugins | [Getting started](getting-started.md) |
| The Scene and Frame API, shared maps | [Frame and Scene API](frame-scene-contract.md) |
| T4 recordings, windows, sensors, tags | [T4 recordings](../e2e_devkit/data/t4/recordings.md) |
| Dataset index, reference types and writer APIs | [Dataset reference](../e2e_devkit/data/t4/README.md) |
| Catalog, audit store, DuckDB queries | [Database and storage](architecture/database.md) |
| Traffic-light observations and lane interpretation | [Traffic lights](traffic-lights.md) |
| Planners, adapters, Drivers, stored plans, closed-loop replay of data lists | [Drivers](driver.md) |
| Interactive CARLA closed loop with an external scenario suite | [CARLA closed loop](carla.md) |
| Controller and vehicle model configuration, external binding contract | [Autoware control](autoware-control.md) |
| Scene open-loop evaluation, evaluator evidence, reports | [Scene open loop](scene-open-loop.md) |
| Score saved predictions and executed drives, exchange format and metric inputs | [Evaluation runs](evaluation-runs.md) |
| Example configurations | [Job and evaluator examples](examples/) |
| Joining broken tracks | [Track preprocessing](scene-track-preprocessing.md) |
| Closed-loop Scenes from a simulator, `evaluate-executed-scenes`, the report | [Closed-loop Scenes](closed-loop-scenes.md) |
| Margin and lane-goal judging | [Margin evaluation](margin-scene-evaluation.md) |
| Yield judging | [Yield evaluation](yield-scene-evaluation.md) |
| Judging set-offs behind a lead vehicle | [Lead-departure evaluation](lead-departure-scene-evaluation.md) |
| Closed-loop job: config, result files, executors, simulation rules | [Driving strategies](driver.md#closed-loop-job) |
| Geometry conventions and functions | [Geometry](../e2e_devkit/geometry/README.md) |
| Infrastructure (timestamps, launch, validation, devices, provenance) | [Common](../e2e_devkit/common/README.md) |
| Plans, window ids, the standstill speed | [Data](../e2e_devkit/data/README.md) |
| Maps: native reads, lane representations, per-map caches | [Maps](../e2e_devkit/maps/README.md) |
| Package layers, owners, test-fixture convention | [Architecture](architecture/README.md) |
| CI and releases | [CI](ci.md) |
| How to contribute | [CONTRIBUTING.md](../CONTRIBUTING.md) |
| Rules for the code, for people and coding agents | [AGENTS.md](../AGENTS.md) |
| Writing and measuring fast code | [Performance](performance.md) |
| Third-party code | [VENDOR.md](../VENDOR.md) |

The T4Scene types themselves (Scene, Frame, `PlanningOutput`, `EgoShape`, maps,
`model_data`, tensor conversion) are documented in the
[T4Scene SDK](https://github.com/tier4/T4Scene/blob/main/t4scene/python/README.md); the
devkit docs do not repeat them.
