# Architecture

T4Scene is the in-memory boundary between data sources, models and evaluation.
It stores a bounded interval as aligned observation columns, one shared static map
and optional source-specific model tensors. A T4Frame is a single-time view.

```mermaid
flowchart TB
    Storage[("T4 recordings / Scene datasets")] --> Source("SceneSource")
    Assets[("Original map + projection")] --> Maps("MapResourceStore")
    Maps --> Map["MapData: shared LaneletMap"]
    Source --> Scene["T4Scene: aligned columns<br/>one shared static map<br/>optional model_data"]
    Map --> Scene
    Scene --> Frame["T4Frame: one-time view"]
    Scene --> Input("Model input adapter")
    Scene --> Target("Model target adapter")
    Input --> Model("Model")
    Target --> Loss("Training loss")
    Model --> Loss
    Model --> Output("Model output adapter")
    Output --> Trajectory["PlanningOutput"]
    Trajectory --> Consumers("Evaluation / simulation / visualization")
    Scene --> Consumers
    classDef component fill:#e8eefc,stroke:#4564a5
    classDef data fill:#e5f3ec,stroke:#36805a
    class Source,Maps,Input,Target,Model,Loss,Output,Consumers component
    class Map,Scene,Frame,Trajectory data
```

Rounded boxes are components; rectangles are data; cylinders are stored inputs.
The diagram shows the shared data flow, not a requirement to reconstruct prepared
model tensors through public geometry. Compatible adapters can use `model_data`
directly. For implemented contracts and
owners, see [Current contracts and owners](#current-contracts-and-owners).

See the [dataset guide](../datasets.md) for the storage layout, resource manifests
and consumer data lists.

## Ownership

| Owner | Responsibility |
|---|---|
| Source implementation | IO, selection, sampling and conversion into the public contract |
| Public data classes | Time, coordinates, availability and observation structure |
| Model repository | Model-specific inputs, targets, inference and output conversion |
| Evaluator | Metrics and verdicts from the evidence it requires |
| Simulator | World advancement, control and generated Scene state |

A model may provide its own Source when its sampling policy differs from the
reference implementation. Online and offline execution should reuse that model's
sampling and preprocessing implementation. Common data types alone do not ensure
preprocessing parity.

## Current contracts and owners

| Contract | Canonical owner (import from here) | Reference |
|---|---|---|
| Public records `T4Scene`, `T4Frame`, `MapData`, `TrafficLights`, `PlanningOutput`, `EgoShape` | [T4Scene](https://github.com/tier4/T4Scene/blob/main/t4scene/python/README.md) | [Frame and Scene API](../frame-scene-contract.md) |
| Time axis | `T4Scene.timestamps_ns`, per-component clocks | [Component timestamps](../frame-scene-contract.md#component-timestamps) |
| Source | `SceneSource` in `data/t4/` (Scene indexes: data lists and datasets), `StoredScene` in `data/t4/stored.py`; the optional capabilities a job uses (`RecordingSource`, `IndexedMapSource`, `OsmResourceSource`, `MapPrefetchLimit`) in `data/contract.py` | [Scene index](../../e2e_devkit/data/t4/README.md), [T4 guide](../../e2e_devkit/data/t4/recordings.md) |
| Data lists | Open-loop and closed-loop packages own their evaluation lists. The scene catalog builds training lists. The list formats live in `data/t4/datalists.py`, the references they hold in `data/t4/references.py` and the run encoding of anchor rows in `data/t4/runs.py`. | [Dataset and list examples](../../e2e_devkit/data/t4/README.md) |
| Native maps | SDK `MapResourceStore`; lane signals in `maps/signals.py` | [Loading maps](../frame-scene-contract.md#loading-maps), [traffic lights](../traffic-lights.md), [Protobuf](https://github.com/tier4/T4Scene/blob/main/t4scene/proto/README.md) |
| Model-owned data | `t4scene.data.model_data.ModelData` | [Frame and Scene API](../frame-scene-contract.md#model-owned-data-and-missing-public-observations) |
| Model interface | `Driver`, `ModelDriver`, `Planner`, `PlannerDataAdapter` in `drivers/contract.py`; plans are SDK `PlanningOutput`s | [Drivers](../driver.md) |
| Training samplers and validation callbacks | `training/sampler.py`, `plan_score.py`, `plan_viz.py` | [Getting started](../getting-started.md) |
| Evaluator ABCs and final results | `evaluation/base/` (`EvaluatorInput`, `EvaluatorResult`, `EvaluationResult`) | [Scene open-loop tools](../scene-open-loop.md) |
| Evaluators (judges shared by both jobs) and their names | `evaluation/evaluators/` (`builders.BUILTINS`) | `docs/examples/evaluators/README.md` |
| Scene open-loop job and saved-manifest scoring | `evaluation/open_loop/` | [Scene tools](../scene-open-loop.md) |
| Closed-loop jobs (Driver rollouts over Scenes, one batched simulator), merging, reports | `evaluation/closed_loop/`, `sim/batched/` | [Closed-loop Scenes](../closed-loop-scenes.md), [Driving strategies](../driver.md#closed-loop-job) |
| Dependency rules | the layer table in [AGENTS.md](../../AGENTS.md); `LAYERS` in `tests/test_import_boundaries.py` | a package imports only from lower layers, never sideways; inside a package, a module imports only from its own entry or lower ones |

The packages form layers, lowest first, and `tests/test_import_boundaries.py` fails on any
import that points up or sideways. `LAYERS` there is the one table: each layer lists its
top-level packages, and each package its entries, lowest first. A module imports from its own
entry, from a lower entry of its own package, or from a lower layer, never from another package
of its own layer (`viz` and `drivers` share a layer, so neither imports the other). A package and
the packages inside it need not sit together: `data` (the modules directly in `data/`) is below
`data/t4`, but `database` and `evaluation` rank above their subpackages
`database/audits` and `evaluation/base`, and `sim` sits between
`sim/proposals` and `sim/batched`. The order is the table's:

| Layer | Holds |
|---|---|
| `vendor` | Third-party code, see [VENDOR.md](../../VENDOR.md) |
| `geometry` | Batched torch geometry |
| `common` | Infrastructure: timestamps, validation, launch, devices, provenance |
| `maps` | Vector map, lane signals, route, evaluation geometry and the map lines near a frame |
| `data` | Annotation and pose readers, plans, window ids, standstill speed |
| `data/t4` | T4 recordings, windows, ranges, data lists, sensors, shared maps and stored planning-output files |
| `data/rosbag` | The executed-Scene builder over the T4Scene ROS 2 generator |
| `data/augmentation` | Scenes derived from a displaced ego: the Frenet join back onto the recording and the rigid ego shift with its checks |
| `database/audits` | The audit store: verdicts on scenes, and the audits that write them |
| `database/catalog` | The Parquet catalog of scenes |
| `database` | Checks across the audit store and the catalog |
| `viz` | Planning video and the display camera: `display_camera.py` picks the front camera of a Scene for display |
| `viz/render` | The PIL renderer; `camera_projection.py` projects points into a camera image, and `chart.py` draws line and dot charts in the look of the frames |
| `drivers` | The driver contract (`contract.py`: the `Driver` protocol and its capabilities, `ModelDriver`, `SessionDriver`, `Planner`, `PlannerDataAdapter`, `observation`), the constant-velocity baseline and the stored-plan driver |
| `sim/proposals` | The EPDMS rollout |
| `sim` | Scene observations, borders and vehicle kinematics |
| `sim/batched` | The batched closed-loop engine |
| `evaluation/base` | Evaluator and result contracts |
| `evaluation/object_kinds` | The category-to-kind map every judge shares |
| `evaluation/defaults` | Reviewed defaults of the closed-loop evaluators |
| `evaluation/evaluators/proposal_score` | The EPDMS scorer and its kernels |
| `evaluation/contacts` | Contact detection, crossings and track pieces, and the lane layouts of a drive's path (`lane_layout.py`); the collision and TTC kernel (`collisions.py`, a NAVSIM port) the closed-loop judges and EPDMS share |
| `evaluation/route_progress` | Progress along the route |
| `evaluation/evaluators` | The judges |
| `evaluation/runtime` | What every job runs with: Driver and evaluator construction, failure bisection, result records, model and scoring identity |
| `evaluation/open_loop/datalist` | Stored windows and anchor selections shared by inference and reference replay |
| `evaluation` | The latency job and the [evaluation recording format](../evaluation-runs.md) |
| `evaluation/closed_loop` | Batched rollouts, scenario selection and joining executions to a reference; `charts.py` draws margin results and rollout traces with `viz/render/chart.py` |
| `evaluation/runner` | Batch scoring, per-metric aggregation and the [recorded evaluation report](../evaluation-runs.md) |
| `evaluation/closed_loop/executed_scenes` | Compare multiple executions using the shared runner and combine scenario verdicts |
| `evaluation/open_loop` | Open-loop jobs that run inference and call the shared scoring layer |
| `training` | Validation callbacks and samplers |
| `cli` | The argparse tree: one module per command, named after it, translating options into one library call |

Public record types do not decode source formats, evaluators consume the public
contract, and optional training and rendering dependencies stay lazy.

Run `t4e2e --help` for the command surface.

### Open-loop evaluator contracts

`PredictionErrorEvaluator` (`evaluation/evaluators/trajectory/prediction_error.py`,
named `prediction_error` in `builders.BUILTINS`) scores a plan against the recorded
future on a fixed physical horizon (`horizon_s=8.0`, `interval_s=0.1`)
with `compute_open_loop_metrics` (`evaluation/evaluators/trajectory/error.py`):
`ade_m`, `fde_m`, `heading_mae_rad`, `final_heading_error_rad`, `miss_rate`,
`horizon_s`, `num_poses`, aggregated per metric by `macro_average`;
`final_displacement_error` reads one plan's `fde_m` at a single horizon (4 s by default).
Aggregate
original per-case results, never shard means. Proposal scoring
(`ProposalScoreEvaluator`) is a separate capability.

### Test fixtures

Shared test helpers live in `tests/fixtures/`, one module per domain. A test
module never imports another test module: add a shared helper to `tests/fixtures/`,
not to a test file.
