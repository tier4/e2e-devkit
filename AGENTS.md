# AGENTS.md

The rules for changing this repository, for coding agents and people alike.
[CONTRIBUTING.md](CONTRIBUTING.md) covers the pull request process.

The devkit reads recorded driving scenes in the T4Scene format, selects windows from them, and
evaluates and simulates end-to-end planners on those windows. People compare planners by its
numbers, so a silently wrong number is the worst bug it can have.

If a request conflicts with a rule here, say so before writing code.

## Commands

```bash
uv sync --locked --all-extras                    # set up; run again when uv.lock changes
uv run --no-sync ruff format .                   # format
uv run --no-sync ruff check .                    # lint
uv run --no-sync mypy e2e_devkit              # types
uv run --no-sync deptry .                        # declared dependencies
uv run --no-sync pytest -q tests/geometry        # one directory; run what you touched first
uv run --no-sync pytest -q -m "not data and not gpu"   # the CPU suite, as CI runs it
```

Tests marked `data` need T4 recordings under `T4E2E_TEST_ROOT`, and tests marked `gpu` need CUDA.
Both skip without them, so read the skip count before you call a run green. CI has no GPU: run the
`gpu` tests yourself when you change code that runs on one.

## Where code goes

A package imports only from lower layers, never up or sideways.
`tests/test_import_boundaries.py` enforces this, and
[Architecture](docs/architecture/README.md#current-contracts-and-owners) describes every package.

| Layer | Packages |
|---|---|
| 6 | `training` (callbacks, samplers), `cli` (one module per command) |
| 5 | `evaluation` (evaluators, open-loop and closed-loop jobs) |
| 4 | `sim` (the closed-loop simulator) |
| 3 | `drivers` (planner interface), `database` (scene catalog, audits), `viz` (rendering) |
| 2 | `data` (recordings, windows, data lists) |
| 1 | `maps` (Lanelet2) |
| 0 | `common` (infrastructure), `geometry` (torch math), `vendor` (third-party) |

- **Search before you write.** Look in `geometry/`, `maps/` and `viz/render/` for the operation. If
  one is close, extend it. Two copies of a distance or a map read end up disagreeing.
- **Geometry goes in `geometry/`**: pure math on positions, headings, boxes and lines. Code that
  reads a Scene, a config or a threshold stays with its caller and calls geometry.
- **Map reads go in `maps/`.** No other package touches Lanelet2 objects; they get arrays, IDs and
  shapely shapes.
- **Drawing goes in `viz/render/`.** Do not draw with matplotlib, OpenCV or PIL anywhere else.
- **Code that two packages of one layer need goes in a lower layer.** Name a package for its
  concept, never `utils` or `helpers`.
- **Some things belong in other repositories**: the Scene format in
  [T4Scene](https://github.com/tier4/T4Scene), dataset production in the pipelines that do it, and a
  model's preprocessing in the model's repository.
- **Do not edit `e2e_devkit/vendor/`.** It is a copy; a fix goes upstream or into a module that
  calls it.
- **Keep the scores of the NAVSIM ports**: `e2e_devkit/sim/proposals/`,
  `e2e_devkit/evaluation/evaluators/proposal_score/` and
  `e2e_devkit/evaluation/contacts/collisions.py`. People compare planners by them. A fix, a
  speed-up or a deletion leaves the scores the same. A change of the scores is its own PR, with a
  before/after comparison ([without private data](#public-repository-keep-private-data-out)).
  [VENDOR.md](VENDOR.md) gives the origins.
- **Do not reformat the files in `extend-exclude`** in `pyproject.toml`, so that they stay
  comparable with their source.

## Writing code

- **Fail loudly.** Raise a clear error for a missing or invalid value. Do not hide it with
  `getattr(config, "x", default)`, a bare `except`, or a fallback to another device. A silent default
  gives a score for a configuration nobody chose.
- **Check what an input means** at its source (the Scene schema, the config, the docstring) before
  you use it: its frame, unit, reference point and clock. One name can differ by source: `ego_shape`
  is a row that starts `[base_link_to_front, length, width]` in tensors, and an `EgoShape` in a Scene.
- **Offer one way to do each thing.** Do not add a second source for a value, a second encoding, or
  a wrapper around an existing API.
- **Do not keep the old way.** When you change an interface, update every caller and delete the old
  one: no aliases, shims or deprecated flags. The PR lists the public names that changed.
- **Add only what is used.** A new public name, option or config key needs a caller here and a
  test. An extension point that others implement, such as `Driver`, is declared on its protocol and
  has a test double here.
- **Delete what you leave unused**, in the same PR.
- **Do not import another module's `_private` names.** Make the name public in the module that owns
  it.

## Geometry conventions

[The geometry README](e2e_devkit/geometry/README.md#conventions) has the full list. These are
the ones that cause wrong results:

- A pose is `[x, y, cos, sin]`. Convert `[x, y, yaw]` where the data is read or written, or inside a
  vehicle model.
- The ego pose is the rear axle, not the box centre. Other road users are given by their centre. Use
  `box_corners`, `box_clearance` and `box_border_distance`, which take the offset. Never stand in for
  the box with a widened point or an inflated margin.
- Map-frame coordinates need float64. Move them to a local frame before you use float32.
- Geometry functions take tensors, batch over the leading dimensions and hold no state. Contact is
  exactly zero.
- Do not add shapely, `scipy.spatial` or NumPy point loops. Shapely is for polygon union, repair and
  splitting when a map is loaded.

## Performance

Evaluation runs over very many windows, so code that runs per case, plan or step must be
batched torch. Read [Performance](docs/performance.md) before you change such code. In short:

- Make one call over the whole batch, not a Python loop over cases, plans, agents or points.
- Create tensors on the caller's device, and take the device from `common.devices.resolve_device`.
- Do not read single GPU values (`.item()`, `if t.any():`). Copy the result to the host once.
- Measure before and after. Do not add a speed option without a measured gain.

## Tests

- Test behaviour and public contracts, not the arithmetic of the implementation.
- A bug fix comes with a test that fails without it.
- Build inputs with `tests/fixtures/`. Put a new shared helper there; do not import it from another
  test module.
- Test geometry math in `tests/geometry/` only.

## Comments and docs

- Give each new module and public function a docstring that says what it returns, with shapes, units
  and frames. One line is usually enough.
- Comment only what the code cannot show, such as a domain rule or the reason for a constant.
  Describe the code as it is now; its history goes in the PR.
- Update the docs in the same PR. Do not cut a README or docstring to make a diff smaller.
- Each subject has one document, listed in [docs/README.md](docs/README.md); link to it instead of
  repeating it.

## Public repository: keep private data out

Everything here is public, including commits, branches, issues, PR descriptions, comments and
attached images. This holds for people and coding agents.

- **Never post results from private data**: scores, score differences, case counts, plots or logs.
  Compare on private data where it is internal, and post the numbers only there. Timings are fine
  if you say only that the data is private.
- **In the PR, use public or generated data**: the CARLA recording
  [CI downloads](docs/ci.md#test-data-and-gpu-coverage) or scenes from
  [`tests/fixtures/scene.py`](tests/fixtures/scene.py). If neither shows the change, add a generated
  scene or a test that does, and say so.
- **Never post private details**: recordings and their IDs, camera images or maps from private
  recordings, vehicle names, internal paths, host names, links to internal pages, or personal details.
- Read the diff and the text of a commit, PR or comment for these before you post it. If you are not sure that
  something is public, leave it out and ask.

## Before you say it is done

1. The commands above pass, and you ran the changed code through its real entry point.
2. If a metric or simulator output can change, you compared before and after. In the PR, say what
   changes and why, with numbers from public or generated data only. Use the `t4e2e` commands with
   their defaults; numbers from your own loop are not comparable.
3. If you changed code on a hot path, you measured it as [Performance](docs/performance.md#measuring)
   describes.
4. You report what you did not run, and why.
