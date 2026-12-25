# Common: devkit infrastructure

Infrastructure only: it knows no Scene, map, plan or vehicle and imports no other devkit package (`tests/test_import_boundaries.py`).

## Time helpers

| Module | Functions |
| --- | --- |
| [timestamps.py](timestamps.py) | The time grid: every time is integer nanoseconds. `ns_to_s()`, `s_to_ns()`, `ns_to_us()` and `s_to_ms()` are the only unit conversions. A Scene's own interval and the alignment of observations to its rows are `data.scene_times`; `NOMINAL_INTERVAL_NS` is used only where no Scene exists (a default setting, a requirement computed before the Scene is read). `whole_steps()` / `grid_steps()` are the one grid check, within `GRID_TOLERANCE_NS`; `FRAME_MATCH_TOLERANCE_NS` is the one planning-instant match. |

## Configuration and files

[validation.py](validation.py) centralizes strict configuration checks:
`require_text` checks strings; `require_path_text` accepts path-like values;
`require_int` and `require_int_sequence` reject lossy integer conversions;
`require_rank` validates rank/world-size; `require_float` checks real numbers and
bounds; `require_bool` rejects implicit truthiness; `require_choice` checks a
case-normalized vocabulary; `require_string_tuple` checks ordered strings;
`require_mapping` copies a mapping. Invalid values raise rather than silently
coercing configuration.

[artifact_io.py](artifact_io.py) provides `write_json_atomic`, `write_bytes_atomic`,
`write_text_atomic`, `write_npz_atomic` and `write_csv_atomic`: readers see a
complete replacement file. `atomic_file()` supplies the underlying temporary-file
context; `published_mode()` respects the process umask. `read_config()` reads a JSON or YAML
object strictly; `read_mapping()` and
`read_csv_rows()` treat unreadable artifacts as absent. `portable_value()` converts
values tolerantly to JSON data, whereas `json_value()` rejects unsupported values
and can require finite numbers. `fingerprint()` hashes a stable configuration
representation.

[provenance.py](provenance.py) records how artifacts were produced:
`devkit_revision()` identifies the checkout, `devkit_stamp()` is its commit, dirty flag and version, `refuse_dirty_tree()` enforces a clean
checkout where requested, `build_provenance()` builds a run record and
`format_provenance()` renders its log header. The record keeps the
devkit path and the full command line, so check them for private paths before sharing an
artifact. These utilities are separate from sample identities and tags.

## Devices

[devices.py](devices.py) holds `resolve_device()`, the one
rule behind every `device` setting (`auto`: this process's GPU when CUDA is available, else the
CPU).

## Ranks, workers, spans and extras

[launch.py](launch.py) is how a run is split: `RankInfo.from_environment()` reads the
`RANK`, `WORLD_SIZE` and `LOCAL_RANK` a launcher set; `shard()` is the one sharding rule
(contiguous shares, whole groups when a `group` key is given); `LocalDistributedLauncher` runs
one process per rank, giving each its GPU through `CUDA_VISIBLE_DEVICES` and pinning it to its own share of the allowed CPUs, pooled with the ranks on the same GPU (`rank_cpus`; `usable_cpus()` stays the rank's equal share of them, and `OMP_NUM_THREADS`, which every OpenMP and BLAS library reads, is set to it in a rank that shares its GPU, unless the user sets it)
(`devices.resolve_device` is the only consumer of the device); `write_rank_record()` and
`read_rank_records()` are the contract every merge starts from (format, version, complete world
size, one run fingerprint, one devkit). [parallel.py](parallel.py) has `usable_cpus()` and `process_pool()`
(spawned workers, one thread each). [timing.py](timing.py) has `StageTimer`, the one span
timer. [extras.py](extras.py) maps an optional import to the extra of `pyproject.toml`
that provides it; `require_binary()` is the same check for an executable on `PATH`.

## Policies every module follows

- **Errors.** [errors.py](errors.py) has `DevkitError(ValueError)`, the base of every refusal of
  the devkit's own (`WindowError`, `DataListBuildError`, `CameraSourceError`,
  `NavSimScoringError`, `CliError`); the command line prints its message and exits 2 (`-v` adds the
  traceback). A bare `ValueError` is for an argument that is wrong, and `validation.py` raises it for
  every scalar check. The code that reads a user's input turns it into a refusal where it reads it:
  `with refusing(path):` around reading a file, `from_settings(kind, settings, what)` to build an
  object from a config's keys, `check_arguments()` before calling what a config names. Never wrap more
  than the reading: an error in the code that runs afterwards is a bug and keeps its traceback.
- **Stamps.** `artifact_io.stamp(format, version)` writes and `check_stamp(record, format, version,
  what=...)` reads the `format` and `version` fields of every JSON artifact the devkit writes (rank
  records, latency and open-loop results, the closed-loop run record, the LiDAR pack index, the scene
  index manifest); an artifact of another version is rebuilt, never read. `provenance.devkit_stamp()`
  is the `commit`, `dirty` and `version` of the devkit that wrote a record, which
  `build_provenance()` embeds with its branch and path.
- **Names.** A duration carries the suffix `_s` (`interval_s`, `horizon_s`, `time_step_s`); `dt`
  stays inside `sim/kinematics.py` and the simulators. One sample on the time axis is a `row` of a Scene, a
  `tick` of the simulator, a `step` of a plan; a `frame` is a row's recorded sensor snapshot.
- **Logging.** `logger = logging.getLogger(__name__)` in every module; warnings go through it, not
  `warnings.warn`.
- **Defaults.** A default lives in one constant; help text interpolates it.
