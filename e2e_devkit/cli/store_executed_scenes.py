"""Store simulator recordings as executed Scenes on the rows of their recorded Scenes.

Example (in a ROS 2 environment with the Autoware messages):
  t4e2e store-executed-scenes --recorded human/index.json --runs runs.json \\
    --output-dir model-a/ --workers 16

runs.json maps Scene IDs of the recorded dataset to one simulator recording each:
  {"<scene id>": {"bag": "<rosbag2 directory>", "clock_offset_ns": <integer>,
                  "junit": "<the run's JUnit report>"}}
clock_offset_ns is the recording's clock minus the recorded Scene's clock. The
optional JUnit report gives the simulator's own verdict, kept as the run's
simulator_result tag (passed, failure or error). A report that does not parse
(cut off when the simulator was killed) or does not hold exactly one test case
gives no verdict: the run is stored as error and its notes say why. Relative
paths resolve against runs.json's directory.

Each run keeps its recorded Scene's identity, rows (as many from the first as
its ego odometry covers), ego shape and map, so `t4e2e evaluate-executed-scenes`
joins it to its recording. Object and signal batch times off their row become
unknown. The ego's world pose is read from its odometry; /tf is ignored (simulators
write none, or one that is not usable). --max-gap-s is the longest odometry gap
the ego interpolates across; every executed row needs a known ego pose, so a run
with a longer gap (a simulator that stalled) is refused. Its default, 0.5 s, is
above a recording's 0.2 s: a simulator running in real time stalls for longer.

Worker processes convert and write the runs (default: one per usable CPU); the
parent publishes <output-dir>/index.json in runs.json order and lists each run
(rows, recorded_rows: the whole Scene's, history context included; truncated
when the run ended before the recorded Scene's last row, batch times made
unknown, missing topics, seconds, or why it was refused, with the traceback
when the error was not a refusal of the input) in <output-dir>/report.json. Any
error in one run refuses that run. A worker that dies (out of memory, for one)
breaks the pool: every run not finished by then is refused, and the runs stored
before it stay. The command exits 1 when any run was refused.
Use <output-dir>/evaluation/run.json with `t4e2e evaluate` to score these Scenes
against the original reference without copying the Scene or map files.
"""

from __future__ import annotations

import argparse
import time
import traceback
from concurrent.futures.process import BrokenProcessPool
from dataclasses import replace
from pathlib import Path
from typing import TYPE_CHECKING, Optional

from e2e_devkit.cli.options import add_workers_option, fail, output_path
from e2e_devkit.common.artifact_io import read_config, write_json_atomic
from e2e_devkit.common.parallel import process_pool
from e2e_devkit.common.validation import require_int

if TYPE_CHECKING:
    from e2e_devkit.data.t4.source import SceneSource
    from e2e_devkit.data.t4.writer import SceneDatasetWriter

#: The longest odometry gap a run interpolates across, s (--max-gap-s).
MAX_GAP_S = 0.5

_WORKER: Optional[tuple[SceneSource, SceneDatasetWriter]] = None


def _start_worker(recorded_index: str, output: str, profile: dict) -> None:
    """Open the recorded dataset and a writer once per worker."""
    from e2e_devkit.data.t4.source import SceneSource
    from e2e_devkit.data.t4.writer import SceneDatasetWriter

    global _WORKER
    source = SceneSource(recorded_index, validate=False)
    _WORKER = (source, SceneDatasetWriter(output, profile=profile))


def _store(
    job: tuple[int, str, str, int, float, Optional[str], int],
) -> tuple[tuple[dict, Optional[str], Optional[str]] | None, dict]:
    """Convert and write one run, returning its index data and notes."""
    from e2e_devkit.data.rosbag.execution import executed_run

    position, scene_id, bag, clock_offset_ns, max_gap_s, junit, source_index = job
    started = time.perf_counter()
    if _WORKER is None:
        raise RuntimeError("store-executed-scenes worker was not started")
    source, writer = _WORKER
    try:
        recorded = source.get_scene(source_index, fields={"ego", "map"})
        if recorded.scene_metadata.scene_id != scene_id:
            raise ValueError(f"recorded Scene {scene_id!r} changed during conversion")
        run, notes = executed_run(
            recorded, bag, clock_offset_ns=clock_offset_ns, max_gap_s=max_gap_s, junit=junit
        )
        written = writer.write(replace(run, map=recorded.map), name=f"{position:06d}")
    except Exception as refused:  # listed in report.json; the other runs go on
        notes = {"refused": f"{type(refused).__name__}: {refused}"}
        if not isinstance(refused, (ValueError, OSError)):  # not a refusal of the input
            notes["traceback"] = traceback.format_exc()
        return None, notes
    return written, {**notes, "seconds": round(time.perf_counter() - started, 3)}


def _evaluation_row(
    scene_id: str,
    reference: tuple[int, tuple[str, ...]],
    written: tuple[dict, Optional[str], Optional[str]] | None,
    notes: dict,
) -> dict:
    """Link existing Scene files and keep conversion errors out of simulator health."""
    source_index, tags = reference
    if written is None:
        return {"id": scene_id, "status": "error", "tags": tags}
    sample, resource, _ = written
    files = {"scene": f"../{sample['path']}", "source_index": source_index}
    if resource is not None:
        files["map"] = f"../{resource}"
    row = {"id": scene_id, "status": "completed", "recording": files}
    if verdict := notes.get("simulator_result"):
        row["status"] = "failed" if verdict == "failure" else verdict
        if "simulator_result_note" not in notes:
            row["simulation_context"] = {"simulator": "rosbag"}
    return row


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--recorded", type=Path, required=True)
    parser.add_argument("--runs", type=Path, required=True)
    parser.add_argument("--output-dir", type=output_path, required=True)
    parser.add_argument(
        "--max-gap-s",
        type=float,
        default=MAX_GAP_S,
        help="default: %(default)s",
    )
    add_workers_option(parser)


def _jobs(args: argparse.Namespace, runs: dict) -> dict[str, tuple]:
    """Validate each run entry and resolve its paths: (bag, clock offset, max gap, junit)."""
    jobs = {}
    for scene_id, run in runs.items():
        keys = set(run) if isinstance(run, dict) else set()
        if not {"bag", "clock_offset_ns"} <= keys <= {"bag", "clock_offset_ns", "junit"}:
            fail(f"run {scene_id!r} must give bag and clock_offset_ns, and may give junit")
        offset = run["clock_offset_ns"]
        if isinstance(offset, bool) or not isinstance(offset, int):
            fail(f"run {scene_id!r}: clock_offset_ns must be an integer")
        bag = str((args.runs.parent / run["bag"]).resolve())
        junit = None if "junit" not in run else str((args.runs.parent / run["junit"]).resolve())
        jobs[scene_id] = (bag, offset, args.max_gap_s, junit)
    return jobs


def _read_references(
    args: argparse.Namespace, runs: dict
) -> tuple[dict[str, tuple[int, tuple[str, ...]]], str, dict]:
    """Find each run's recorded row; return them with the recorded snapshot and the grid profile."""
    from e2e_devkit.data.t4.source import SceneSource

    with SceneSource(args.recorded, validate=False) as recorded:
        references = {}
        for i in range(len(recorded)):
            metadata = recorded.sample_metadata(i)
            scene_id = metadata.scene_id
            if scene_id in references:
                fail(f"multiple reference windows for Scene {scene_id!r}")
            if scene_id in runs:
                references[scene_id] = (i, metadata.tags)
        identity = recorded.snapshot()
        try:
            step = recorded.metadata["profile"]["grid"]["interval_ns"]
        except KeyError:
            fail("recorded Dataset needs a generation profile with grid.interval_ns; re-export it")
        profile = {
            "mode": "range",
            "grid": {"interval_ns": require_int(step, "interval_ns", minimum=1)},
        }
    if unknown := [scene_id for scene_id in runs if scene_id not in references]:
        fail(f"Scenes missing from the recording: {unknown}")
    return references, identity, profile


def run(args: argparse.Namespace) -> int:
    if args.workers < 1:
        fail("--workers must be positive")
    if not args.max_gap_s > 0:
        fail("--max-gap-s must be positive")
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        fail(f"{args.output_dir} is not empty")
    runs = read_config(args.runs)
    if not runs:
        fail("runs must map Scene IDs to recordings")
    jobs = _jobs(args, runs)

    from e2e_devkit.data.t4.writer import SceneDatasetWriter
    from e2e_devkit.evaluation.recording import EvaluationRunWriter

    references, identity, profile = _read_references(args, runs)
    workers = min(args.workers, len(jobs))
    evaluation = EvaluationRunWriter(args.output_dir / "evaluation")
    index = SceneDatasetWriter(args.output_dir, profile=profile)
    report, started = {}, time.perf_counter()
    with process_pool(
        workers,
        _start_worker,
        (str(args.recorded.resolve()), str(args.output_dir.resolve()), profile),
    ) as pool:
        futures = {
            scene_id: pool.submit(_store, (position, scene_id, *job, references[scene_id][0]))
            for position, (scene_id, job) in enumerate(jobs.items())
        }
        for scene_id, future in futures.items():
            try:
                written, notes = future.result()
            except BrokenProcessPool as died:  # a worker died before finishing this run
                written, notes = None, {"refused": f"{type(died).__name__}: {died}"}
            report[scene_id] = notes
            if written is not None:  # each worker wrote its Scenes; the index lists them in order
                index.include_written_sample(*written)
            evaluation.append_recording(
                _evaluation_row(scene_id, references[scene_id], written, notes)
            )
    index.finish(
        metadata={
            "source": {
                "type": "simulator recordings",
                "runs": str(args.runs.resolve()),
                "recorded": str(args.recorded.resolve()),
                "max_gap_s": args.max_gap_s,
            }
        }
    )
    refused = sorted(scene_id for scene_id, notes in report.items() if "refused" in notes)
    write_json_atomic(
        args.output_dir / "report.json",
        {
            "stored": len(report) - len(refused),
            "refused": refused,
            "workers": workers,
            "seconds": round(time.perf_counter() - started, 3),
            "runs": report,
        },
        allow_nan=False,
    )
    evaluation.finish(scene_source=args.recorded, identity=identity)
    print(f"stored {len(report) - len(refused)} of {len(report)} runs in {args.output_dir}")
    return 1 if refused else 0
