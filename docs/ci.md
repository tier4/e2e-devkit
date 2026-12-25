# CI and releases

`quality.yml` runs on pull requests, pushes to `main` and `dev`, merge queues, and
manual dispatch. Branch pushes do not duplicate pull-request runs. A newer PR
revision cancels its older run. Releases reuse the same workflow on the tag.

## Merge gate

Require the GitHub Actions `ci` check on `main` and `dev`, with the branch up to date
before merging; the setting lives in the repository, not in the workflow files.
The `ci` job runs even when prerequisites fail and rejects failed, cancelled
and unexpectedly skipped prerequisites. A successful plan explicitly permits
runtime jobs to skip only for a known documentation-only PR, which runs `docs`
in their place. Missing or invalid plans fail the gate too. Do not require individual
matrix cells: `ci` aggregates static checks, `docs`, every Python shard, the installed
package, ROS, and recorded data.

## What runs

| Job | Contract |
| --- | --- |
| static | Ruff and checksum-verified actionlint; development tools only |
| docs | Documentation-only PRs: the tests of what the Markdown files name (`tests/test_doc_imports.py`); every other run has them in its Python shards |
| Python 3.12 (3 shards) | All extras, mypy, CPU regression; deptry and required synthetic-data integration once; one-off checks run in shard 1 |
| package | Build the sdist and wheel, install into a fresh environment without any extra, and exercise the T4Scene dataset API, import every module (a module may fail only on a module of an extra or of ROS, which `t4e2e` answers with the install) and run every command's `--help` outside the checkout |
| ros | The official `ros:jazzy-ros-base` container (Ubuntu 24.04, pinned by digest), system Python 3.12, ROS Jazzy and pinned Autoware messages; actual bag tests must pass without skips |
| data | A pinned CARLA recording with its map, camera images and LiDAR; every selected CPU data test must pass without skips |

The plan always runs static checks. Only `README.md`,
`AGENTS.md`, `CLAUDE.md`, `CONTRIBUTING.md`, `SECURITY.md`,
`CHANGELOG.md`, `CODE_OF_CONDUCT.md`, and documentation (`.md`, `.rst`, `.png`, `.jpg`, `.svg`) under
`docs/` qualify for the shorter PR run: static checks and `docs`. Mixed changes,
deletions outside that allowlist, executable documentation, unknown paths, and an empty
diff run the entire suite. Renames consider both paths. Source, tests, fixtures,
dependencies and workflow changes all run the full contract because these
modules share readers and test helpers. Main pushes, merge queues, manual
runs and releases always run everything. Nightly ROS integration also
remains enabled, since the ROS packages it installs change without a commit here.

uv is pinned to 0.13.6 and project installs use `--locked`. deptry is part of
the committed development lock. Builds and artifact-writing tests fetch full
Git history, so setuptools-scm can find release tags. The uv build-cache key
also includes commits and tags to refresh installed version metadata.

Hosted runtime jobs select the committed CPU PyTorch group:

```bash
uv sync --locked --no-group torch-default --group ci-cpu --all-extras
```

The mutually exclusive `torch-default` and `ci-cpu` groups select PyPI and
the explicit PyTorch CPU index respectively. They are development groups,
not published extras. The default group, package requirements and existing
extras keep the normal PyPI runtime. CPU Torch is pinned to the same upstream
version as the default lock. The package job installs registry dependencies with
hashes from the lockfile and resolves T4Scene from the release tag pinned in the devkit
wheel metadata. Both runtime and package jobs fetch the pinned SDK from its public
HTTPS Git URL.

uv caches are separated by dependency recipe, Python, OS and architecture,
with the lockfile hashed by setup-uv. Static tools cannot populate a runtime
recipe's cache key; only identical recipes share one. The package job is not
cached: its default CUDA wheels (~2.8 GB) would evict the CPU caches from the
repository's 10 GB Actions cache quota. Mypy caches are separated by interpreter and dependency
lock. Pushes to `main` and `dev` save one per revision; pull
requests only restore the newest, so they add no entries. Each restore still
runs mypy. ROS caches the installed Autoware messages, T4Scene SDK, ROS 2 conversions
and generator. The cache key includes the pinned Autoware messages and T4Scene
revisions, the installed Protobuf compiler and
runtime versions (T4Scene's C++ code is generated and linked with them), OS/architecture
and a manual `ros-msgs-v*` version. Jazzy patch releases that apt-get pulls stay ABI-compatible within
the distribution and do not force a rebuild; a new container digest or build step needs a
new version. Apt setup and the ROS bag tests still run on cache hits.

Mypy runs once, in shard 1. The ordinary CPU regression jobs
deselect `data` and `gpu` tests; recorded data has its own required job. Other
unavailable integrations still appear in `-ra` and JUnit reports.
`package_smoke.py` and `data_smoke.py` are invoked explicitly in
their dedicated environments, outside the ordinary `test_*.py` collection.
The Python shards run the full CPU suite with every extra; the
package job is the only one without extras, so a module that needs an extra
without saying so fails there. Workflow path checks reject stale
explicit test paths before a dedicated suite can silently disappear.

The Python suite runs as three parallel shards. `T4E2E_TEST_SHARD=K/N` (handled in
`tests/conftest.py`) deals the selected tests out one at a time over their sorted node IDs and keeps
every Nth from the Kth. That spreads slow and fast tests evenly with nothing to maintain as tests
change. Every shard computes the same deal, so each test runs in exactly one shard. Run one shard
locally with the same variable. Tests of one file can land in several shards, so each shard builds
that file's module fixtures; tests must not depend on another test having run first. Module-level
skips are collection reports rather than tests, so each shard's report lists them. Hosted runners have few
CPUs, so the suite runs serially inside a shard (an `-n auto` run
hung the 3.12 cells there). The recorded-data job is one job: its tests take about as long as a
second runner's setup.

Spawned worker pools cost seconds of imports. A test that is not about parallelism builds with
one worker (`tests.fixtures.cli.datalist_args` does); only tests of the pool itself spawn one.

Test reports include skip reasons and the 20 slowest tests. JUnit artifacts
are kept for seven days and tested distributions for fourteen days. Each job
has an explicit timeout. Wheel availability is checked by real installation;
the package test also checks version/tag consistency and bundled configuration.

## Test data and GPU coverage

Current runners are standard GitHub-hosted Ubuntu machines; there are no
registered self-hosted runners or GPUs. CUDA tests remain marked `gpu` and
are explicitly deselected in CPU CI. This workflow does not claim to verify
CUDA behavior or schedule jobs on nonexistent GPU runners.

Every PR runs `tests/data_smoke.py` against `tests/fixtures/scene.py`: the
existing deterministic generator writes actual T4 pack/scalar/annotation
formats. Both recording and data-list access must read the scene, generate a
human trajectory, and distinguish a perfect prediction from a displaced one.
These required checks cannot skip and need no corpus or binary download.

Recorded-scene regression downloads the versioned `t4-ci-data.tar.gz` asset of
the `ci-test-data-v1` GitHub Release of the repository. It runs on every
PR, main-branch push, merge queue and SDK release through `quality.yml`, and
on demand through `integration.yml`. The existing required `ci` check includes
this data job, so a missing pin, a failed download, or failed/skipped
tests block the check.

The archive holds one simulated drive in CARLA's Town10HD, recorded with the
[Autoware CARLA Scenario](https://github.com/autowarefoundation/autoware_carla_scenario) runner:
27 s at 10 Hz with the ego, the other vehicles, traffic lights, the route, the Lanelet2 map,
three cameras (half-size JPEG) and the LiDAR (one point in eight). It contains no real street
data. The drive has no pedestrians, its traffic lights are always green, and its clock has no
jitter; tests of those cases build their own scenes. `t4_dataset/lists/ci/carla.json` lists its
scoring windows. `fixture.json` (format version 4) records the hash of the build script, the
scene of the closed-loop test, and the SHA-256 of every packaged file.

Build a new archive from a recording that ACS exported as `*_partNN.t4scene.pb` files and one
`*.map.pb`. Work from a clean checkout, with the recording and the output under paths that
name no person or internal storage: the data list records them, and the script refuses a list
that contains the current user name.

```bash
uv run --no-sync python .github/scripts/build_test_data.py \
  /path/to/recording /path/to/new-ci-fixture --rows 270 --wheel-base 2.85
tar -C /path/to/new-ci-fixture --owner=0 --group=0 --numeric-owner \
  -czf t4-ci-data.tar.gz t4_dataset fixture.json
sha256sum t4-ci-data.tar.gz
```

`--rows` cuts the drive before its end, where the ego brakes hard and stops against another vehicle.
`--wheel-base` is that of the simulated ego. The script derives the ego acceleration and steering
angle, which ACS does not export. Run the workflow's selected data tests on the extracted archive
before publishing it.

Publish fixture revisions under a non-SDK tag such as `ci-test-data-v1`, with
the target set to `main`. These tags do not trigger `release.yml`. Both
setuptools-scm and the package-check baseline use only SDK tags matching
`v[0-9]*`, so fixture tags cannot change the package version, even on the same
commit as an SDK release. The data job in `integration.yml` names the release
and the archive's SHA-256 itself (`DATA_TAG`, `DATA_SHA256`), so a commit is tested
against the fixture it was written for and a new revision lands with the code that
needs it. Upload the tested archive first, then commit the two values,
here and in `docs/tutorial.ipynb`, which downloads the same archive.

| Pin | Value |
| --- | --- |
| `DATA_TAG` | Release tag containing `t4-ci-data.tar.gz` |
| `DATA_SHA256` | Exact 64-digit SHA-256 of that asset |

The repository token has the `contents: read` permission needed to download
the asset. The data job checks the pinned digest before extracting
with Python's safe `data` filter and restores `T4E2E_TEST_ROOT` and the explicit
closed-loop scene from the fixture. It runs the CPU tests marked `data` of the closed-loop rollout of
the pinned scene, the list provenance, the NavSim versions on a recorded window and the tutorial notebook (the ROS bag
tests are marked `data` too and run in the ROS job). Every selected test must pass without skips; ROS bag
tests run separately in the required ROS job.

The required closed-loop smoke starts at the middle valid center and runs three
replay steps with a two-step replanning interval. Simulated ego
and planning timestamps advance on the exact 100 ms clock; sensor timestamps remain recorded.

For a manual rerun use **Actions → integration → Run workflow → data**.

CUDA behaviour is not covered by hosted CI; full-corpus scans and sensor reads outside the
captured windows are checked outside it.

## Release

Development happens on `dev`; `main` holds only releases.

1. On `dev`, rename "Unreleased" in `CHANGELOG.md` to the version and its date.
2. Open a pull request from `dev` to `main` and merge it with a merge commit, not a squash, so that
   the two branches keep one history.
3. Create the stable `vMAJOR.MINOR.PATCH` tag on that merge commit.
4. Merge `main` back into `dev`, so that versions built from `dev` count from the new tag.

`release.yml` first verifies the stable tag and that its commit is on
`main`, then runs the entire quality workflow on that exact tag. The wheel
version must equal the tag with `v` removed. Only after every check succeeds
does a separate job obtain `contents: write`, verify SHA-256 checksums, and
create a GitHub Release containing the tested wheel, sdist and `SHA256SUMS`.

Publication downloads the existing build artifact; it does not rebuild or
overwrite an existing release. A failed tag run publishes nothing. There is
no PyPI credential or separate deployment service to configure. Git-tag
consumers can keep using the installation method in the README.
