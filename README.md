# T4 E2E DevKit

Evaluate end-to-end driving planners on recorded drives.

The devkit reads recordings in the [T4Scene](https://github.com/tier4/T4Scene) format, selects the
moments to evaluate, and scores a planner on them: in open loop, where its plans are compared with
the recorded drive, or in closed loop, where they move a simulated ego. Scoring is batched on the GPU
and reproducible: every report names the code, the data and the configuration that made it.

It contains no planner and no dataset. You connect your own model, by exporting its plans or by
implementing a `Driver`. The [tutorial](docs/tutorial.ipynb) shows the whole path on one short drive.

## Capabilities

- Read synchronized camera, LiDAR, map, route, ego, and tracked-object data as
  `T4Scene` time columns with on-demand single-frame views and model-side input adapters.
- Use one shared native Lanelet2 map per scene, with full/local scope and
  map-scoped traffic-light observations. See [Loading maps](docs/frame-scene-contract.md#loading-maps).
- Build a searchable Parquet catalog and select reproducible data lists
  with DuckDB queries.
- Evaluate stored ego plans with open-loop and closed-loop
  PDM/NavSim scoring ([differences from NAVSIM](docs/scene-open-loop.md#differences-from-navsim)),
  reported per Scene tag.
- Run registered drivers, distributed samplers, optional training helpers, and
  planning visualizations.
- Measure with one batched torch geometry: angles, frame transforms, oriented boxes,
  clearances and segment distances in [`e2e_devkit/geometry`](e2e_devkit/geometry/README.md).

## Installation

Python 3.12 and [uv](https://docs.astral.sh/uv/) are required. Dataset
files and model checkpoints are distributed separately.

Checkout and wheel installs use the T4Scene SDK version pinned in
`pyproject.toml`. The lockfile records the resolved commit.

For a local checkout:

```bash
git clone https://github.com/tier4/e2e-devkit.git
cd e2e-devkit
uv sync --locked
uv run --no-sync t4e2e --help
```

For a downstream uv project, pin the devkit revision you tested:

```toml
[project]
dependencies = ["e2e-devkit"]

[tool.uv.sources]
e2e-devkit = { git = "https://github.com/tier4/e2e-devkit", rev = "<devkit-commit>" }
```

The core installation reads exported T4Scene Protobuf datasets and supports catalogs,
data lists, drivers and scoring on the best device. To read
raw ROS 2 recordings, also [build the T4Scene ROS 2 generator](docs/getting-started.md#reading-ros-2-recordings).
Install only the optional features your project uses:

```bash
uv sync --locked --extra training      # PyTorch Lightning validation callbacks
uv sync --locked --extra closed-loop   # every closed-loop run (t-digests)
uv sync --locked --extra video      # PyAV, for cameras stored as mp4
```

Extras can be combined. Use an editable path source while developing the
devkit and a model repository together. Pin the tested commit or a release tag
for reproducible runs.

## Quick start

The [tutorial notebook](docs/tutorial.ipynb) goes from a recorded drive to a score. It downloads a
short simulated drive (222 MB) and needs no model or GPU. The commands below do the same with your own recordings.

![One moment of the tutorial's drive: LiDAR, map and vehicles from above, beside the front camera with the driven path](docs/images/tutorial-drive.jpg)

To try the Scene API without a recording, [write a two-row Protobuf dataset](e2e_devkit/data/t4/README.md#writing).

Build a Parquet catalog with `t4e2e database catalog` and select windows with no
camera requirement:

```bash
uv run --no-sync t4e2e database catalog build \
  --root /path/to/t4_dataset \
  --output-dir ./catalog

uv run --no-sync t4e2e datalist \
  --catalog ./catalog \
  --camera-names none \
  --output ./windows.json
```

Windows are rows of the stored Scene; a list row names the LiDAR
frame of its current row. A centre is a row that carries its own sweep. Declare the
model's LiDAR history and the boxes it is supervised with:

```bash
uv run --no-sync t4e2e datalist \
  --catalog ./catalog --camera-names none \
  --history-seconds 3 --future-seconds 8 \
  --require-lidar-steps -1 -6 -11 --annotations future \
  --output ./windows.json
```

`--require-lidar-steps` keeps windows whose history rows at those steps (`-1` is the
current row) carry their own sweep. `--annotations current` keeps windows whose
current row has boxes, `future` the current and every future row's, which the
official scorer needs; under either, a scene without annotations is skipped. The
list records both settings. Extended-comfort pairs are two centres exactly
`--center-stride` Scene rows apart; a pair crossing a dropped centre is left
unpaired.

Score the plans a model repository exported (a config whose driver is `EgoPlansDriver.from_directory`, see
[Scene open loop](docs/scene-open-loop.md#score-stored-plans)):

```bash
uv run --no-sync t4e2e evaluate-scene-open-loop ./score-plans.yaml --output-dir ./scores --launch-ranks 1
```

Use `uv run --no-sync t4e2e --help` to list commands and
`uv run --no-sync t4e2e <command> --help` for exact options. `-v` (debug) and `-q` (warnings only)
before or after the command set the log level of every command; the default is info. Camera models must
declare their ordered camera channels (`--camera-names`) when constructing their data lists.

## Integrating a model

Model repositories can integrate at either of two boundaries:

1. Export a plan directory of `PlanningOutputs` files (`data.t4.plan_files.row_plans`, `write_ego_plans`) and
   score it without importing
   the model package; or, from a Lightning module, return the plans from `validation_step`
   (`data.t4.plan_files.batch_plans`) for the devkit's score and plan-viz callbacks.
2. Implement a `Planner` and its `PlannerDataAdapter` and name a `module:callable` factory
   that returns the `Driver` (`drivers/`); every devkit job builds it from that spec.

The [integration guide](docs/getting-started.md) documents both paths, including
trajectory coordinates, sampling, sensor requirements, and validation splits.

## Documentation

The [documentation index](docs/README.md) lists one document per subject.

## Development

See [CONTRIBUTING.md](CONTRIBUTING.md) to set up a checkout, run the checks and open a pull request,
and [CI and releases](docs/ci.md) for what CI runs.

## License

Copyright TIER IV, Inc. Distributed under the [Apache License 2.0](LICENSE).
[NOTICE](NOTICE) credits the third-party code it includes.
