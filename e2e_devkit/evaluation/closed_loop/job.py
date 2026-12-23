"""One closed-loop job: a Driver over the rows of a T4 data list, rolled out and judged.

The Driver runs on the batched simulator. Every rollout is judged under the job's pass rules and
written as one rank's files, which merge into the run's report.

The rollout itself (the input, its batches and the Driver on the simulator) is ``rollout``."""

from __future__ import annotations

import json
import logging
import shutil
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any, Protocol, runtime_checkable

import yaml

from e2e_devkit.common.artifact_io import (
    fingerprint,
    read_csv_rows,
    stamp,
    write_csv_atomic,
    write_json_atomic,
    write_text_atomic,
)
from e2e_devkit.common.devices import resolve_device
from e2e_devkit.common.launch import (
    RankInfo,
    check_input_coverage,
    read_rank_records,
    write_rank_record,
)
from e2e_devkit.common.timestamps import s_to_ns
from e2e_devkit.common.timing import NO_TIMING, StageTimer
from e2e_devkit.common.validation import (
    require_choice,
    require_float,
    require_int,
    require_mapping,
    require_rank,
)
from e2e_devkit.data.t4.datalists import (
    AnchorDataList,
    RangeDataList,
    load_data_list,
    select_data_list,
)
from e2e_devkit.data.t4.writer import SceneDatasetWriter, written_dataset
from e2e_devkit.evaluation.base.episode_evaluator import EpisodeEvaluatorInput, SimulationContext
from e2e_devkit.evaluation.closed_loop.label_repair import MINED_SCENES, mined_profile
from e2e_devkit.evaluation.closed_loop.mining import MiningRules, mpd
from e2e_devkit.evaluation.closed_loop.rollout import ReplaySettings
from e2e_devkit.evaluation.closed_loop.summary import (
    PASS_CHECKS,
    groups_manifest,
    passes,
    summarize,
    validate_clearance_digests,
)
from e2e_devkit.evaluation.closed_loop.traces import write_traces
from e2e_devkit.evaluation.evaluators.batched_replay import ReplayFacts
from e2e_devkit.evaluation.recording import (
    EvaluationCase,
    EvaluationRunReader,
    EvaluationRunWriter,
)
from e2e_devkit.evaluation.runner import EvaluationRunner
from e2e_devkit.evaluation.runtime.construction import (
    build_controller,
    build_driver,
    resolve_factory,
)
from e2e_devkit.evaluation.runtime.inference_identity import inference_identity
from e2e_devkit.sim.batched.simulator import (
    PERCEPTION,
    PERCEPTION_MODES,
    SimulatorConfig,
)

from .rollout import ClosedLoopInput, Perturbation, SceneInput

logger = logging.getLogger(__name__)


REPLAY_METRICS = {"replay": {"type": "batched_replay", "clearance_digests": True}}

INPUT_KEYS = frozenset({"data_list", "center_stride", "max_rows", "batch_size"})


CONFIG_KEYS = frozenset(
    {
        "input",
        "driver",
        "simulator",
        "perturbations",
        "pass_conditions",
        "recording",
        "mining",
    }
)


SIMULATOR_KEYS = frozenset(
    {
        "perception_mode",
        "replan_steps",
        "goal_reach_m",
        "episode_s",
        "max_steps_per_frame",
        "tracking",
        "vehicle_model",
        "control_mode",
        "planner_latency_s",
        "rolling_start_mps",
    }
)


#: The pass rules of a job whose config states none.
PASS_CONDITIONS_FILE = Path(__file__).with_name("pass_conditions.yaml")


@dataclass(frozen=True)
class PassRules:
    """The checks a rollout must pass, each a full mapping of every check to whether it is enforced.

    ``default`` applies to every group; ``groups`` holds the per-group overrides.
    """

    default: dict[str, bool]
    groups: dict[str, dict[str, bool]]

    @classmethod
    def read(cls, spec: Mapping[str, Any] | None) -> PassRules:
        """The rules of ``{default: {check: bool}, groups: {group: {check: bool}}}``.

        A check left out is enforced by the default, and inherits the default in a group. Without a
        spec, the packaged per-group table (``pass_conditions.yaml`` beside this module) applies.
        """
        if spec is None:
            spec = yaml.safe_load(PASS_CONDITIONS_FILE.read_text(encoding="utf-8"))[
                "pass_conditions"
            ]
        spec = require_mapping(spec, "pass_conditions")
        unknown = set(spec) - {"default", "groups"}
        if unknown:
            raise ValueError(f"pass_conditions has unknown keys {sorted(unknown)}")
        default = require_mapping(spec.get("default", {}), "pass_conditions default")
        groups = require_mapping(spec.get("groups", {}), "pass_conditions groups")
        for values in (default, *groups.values()):
            if set(values) - set(PASS_CHECKS):
                raise ValueError(f"unknown pass checks {sorted(set(values) - set(PASS_CHECKS))}")
        base = {check: bool(default.get(check, True)) for check in PASS_CHECKS}
        return cls(
            base,
            {
                name: {check: bool(values.get(check, base[check])) for check in PASS_CHECKS}
                for name, values in groups.items()
            },
        )

    def of(self, group: str) -> dict[str, bool]:
        """The checks of `group`."""
        return self.groups.get(group, self.default)


def rollout_dir(job: Any) -> Path:
    """The directory, relative to the output directory, of a route's trace."""
    return Path("rollouts") / job.key


# ---- the job ---------------------------------------------------------------------------------


def closed_loop_rows(jobs, results, dt, *, runner=None, recording=None, cases=None):
    """Score a live batch and return each job's segment row and clearance digest sidecar.

    Rows follow the closed-loop report's key order. The sidecars cover object and road-border
    clearances. When recording is enabled, write the same simulation facts used for scoring.
    """
    runner = runner or EvaluationRunner(REPLAY_METRICS, scoring_batch_size=len(jobs))
    inputs = [
        EpisodeEvaluatorInput(
            simulation_context=SimulationContext(simulator="batched_replay", facts=facts),
            status="completed",
        )
        for facts in ReplayFacts.rows(results, dt, [job.entry.perception_mode for job in jobs])
    ]
    scores = runner.score_batch(
        ((job.entry.route_id, ("replay",), item) for job, item in zip(jobs, inputs, strict=True)),
        fail_fast=True,
    )
    rows, sidecars = [], []
    for job, score, item in zip(jobs, scores, inputs, strict=True):
        entry = job.entry
        evidence = score.evaluators["replay"].diagnostics
        rows.append(
            {
                "route": entry.route_id,
                **entry.extra,
                "perception_mode": entry.perception_mode,
                **evidence["segment"],
            }
        )
        sidecars.append({"route": entry.route_id, **evidence["digest"]})
        if recording is not None:
            case = EvaluationCase(case_id=score.case_id) if cases is None else cases[score.case_id]
            recording.append(
                replace(
                    case,
                    status=item.status,
                    tags=(f"perception_mode:{entry.perception_mode}",),
                    simulation_context=item.simulation_context,
                )
            )
    return rows, sidecars


def run_rank(
    source: ClosedLoopInput,
    rules: PassRules,
    output_dir: Path,
    rank: int,
    world_size: int,
    *,
    timer: StageTimer = NO_TIMING,
) -> None:
    """Roll out this rank's share of ``source``, judge each rollout under ``rules``.

    The rank takes every ``world_size``-th route from ``rank`` and writes ``segments_<rank>.jsonl``,
    ``tdigests_<rank>.jsonl``, ``failures_<rank>.csv``, the record ``rank_<rank>.json`` and, under
    ``rollouts/<group key>/``, one trace per route. ``timer`` times the stages.
    """
    rank, world_size = require_rank(rank, world_size)
    scope = {
        "source": source.scope,
        "pass_rules": {"default": rules.default, "groups": rules.groups},
    }
    run = fingerprint(scope | {"world_size": world_size})
    destination = output_dir / "recording"
    if destination.exists():
        raise FileExistsError(
            f"{output_dir} contains a recording. Choose a fresh output directory."
        )
    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / f"rank_{rank}.json").unlink(missing_ok=True)
    _remove_tree(output_dir / "rollouts")
    # Captured before anything is read or rolled out: the record describes the input this rank saw.
    input_identity = source.input_record()
    assigned = source.assigned(rank, world_size)
    position = {route: index for index, route in enumerate(assigned)}
    lines: list[tuple[int, str, str | None]] = []
    mined: list[tuple[int, str]] = []
    failures: list[tuple[str, str]] = []
    started = time.perf_counter()
    _remove_tree(output_dir / MINED_SCENES)
    writer = SceneDatasetWriter(
        output_dir / MINED_SCENES, profile=mined_profile(source.frame_interval_ns)
    )
    if source.mining is not None and source.mining.label is not None:
        writer.path.mkdir(parents=True)
    runner = EvaluationRunner(REPLAY_METRICS, scoring_batch_size=max(1, len(assigned)))
    recording = EvaluationRunWriter(destination) if source.scope.get("recording") else None
    for batch in source.batches(rank, world_size, failures, timer):
        if source.mining is not None:
            for job, record in zip(batch.jobs, batch.mined, strict=True):
                mined.append((position[(job.key, job.entry.route_id)], json.dumps(record)))
            with timer.stage("write_scenes"):
                for scene in batch.scenes:
                    writer.write(scene, name=f"{rank}_{len(writer.samples):06d}")
        with timer.stage("score"):
            rows, sidecars = closed_loop_rows(
                batch.jobs,
                batch.results,
                batch.dt,
                runner=runner,
                recording=recording,
                cases=batch.cases,
            )
        write_traces(
            batch.jobs,
            batch.results,
            batch.dt,
            [output_dir / rollout_dir(job) for job in batch.jobs],
            batch.settings | {"run": run},
            timer,
        )
        for job, row, sidecar in zip(batch.jobs, rows, sidecars, strict=True):
            row["passed"] = passes(row, rules.of(job.group))
            row["group"] = job.key
            order = position[(job.key, job.entry.route_id)]
            digest = json.dumps(sidecar, default=float) if len(sidecar) > 1 else None
            lines.append((order, json.dumps(row, default=float), digest))
    if recording is not None:
        for route, message in failures:
            recording.append(
                EvaluationCase(
                    case_id=route,
                    status="error",
                    simulation_context=SimulationContext(
                        simulator="batched_replay", error_code="rollout", error_message=message
                    ),
                )
            )
        recording.finish()
    lines.sort(key=lambda line: line[0])
    write_text_atomic(
        output_dir / f"segments_{rank}.jsonl", "".join(f"{row}\n" for _, row, _ in lines)
    )
    write_text_atomic(
        output_dir / f"tdigests_{rank}.jsonl",
        "".join(f"{digest}\n" for _, _, digest in lines if digest is not None),
    )
    write_csv_atomic(output_dir / f"failures_{rank}.csv", ["route", "error"], failures)
    if source.mining is None:
        (output_dir / f"mined_{rank}.jsonl").unlink(missing_ok=True)
    else:
        mined.sort(key=lambda line: line[0])
        write_text_atomic(
            output_dir / f"mined_{rank}.jsonl", "".join(f"{record}\n" for _, record in mined)
        )
        if source.mining.label is not None:
            writer.finish()
    write_rank_record(
        output_dir / f"rank_{rank}.json",
        RankInfo(rank, world_size),
        run,
        scope=scope,
        input=input_identity,
        routes=[list(route) for route in assigned],
        failed=[route for route, _ in failures],
        elapsed_sec=time.perf_counter() - started,
    )


def _check_rank(
    rank_rows: list[dict],
    rank_sidecars: list[dict],
    rank_failures: list[list[str]],
    routes: Sequence[Sequence[str]],
) -> None:
    """Refuse a rank whose rows, digests and failures are not exactly its assigned routes."""
    identities = [(row["group"], row["route"]) for row in rank_rows]
    assigned = {(group, route) for group, route in routes}
    failed = {route for route, _ in rank_failures}
    if len(identities) != len(set(identities)) or not set(identities) <= assigned:
        raise ValueError("a rank's rows are not routes it was assigned, once each")
    if len(failed) != len(rank_failures):
        raise ValueError("a rank lists a failed route twice")
    side_ids = [side["route"] for side in rank_sidecars]
    if len(side_ids) != len(set(side_ids)) or not set(side_ids) <= {r for _, r in identities}:
        raise ValueError("digest identities do not match segment rows")
    if len(identities) + len(failed) != len(assigned):
        raise ValueError("a rank's rows and failures are not exactly its assigned routes")
    validate_clearance_digests(rank_rows, rank_sidecars)


def _pooled_summary(
    rows: list[dict], sidecars: list[dict], failed: int, records: Sequence[dict]
) -> dict:
    """The summary of every group and of all rows, pooled over the ranks."""
    digests = {side["route"]: side for side in sidecars}
    summaries = {}
    by_group: dict = {}
    for row in rows:
        by_group.setdefault(row["group"], []).append(row)
    for group, mine in by_group.items():
        summaries[group] = summarize(
            mine, [digests[row["route"]] for row in mine if row["route"] in digests]
        )
    return {
        "groups": summaries,
        "all": {**groups_manifest(list(summaries.values())), "failed_routes": failed},
        "elapsed_sec": max(record["elapsed_sec"] for record in records),
    }


def merge_ranks(rank_dirs: Sequence[Path], output_dir: Path) -> dict:
    """Gather the ranks' rows, digests, failures and traces into ``output_dir``; return the summary.

    It writes ``segments.jsonl``, ``tdigests.jsonl``, ``failures.csv``, ``summary.json`` (the pooled
    summary of every group and of all rows) and ``run.json``. A mining run also writes
    ``mined.jsonl`` and puts the pseudo MpD of its records (``mining.mpd``) in ``summary.json`` as
    ``mpd``. A run without mining removes a ``mined.jsonl`` an earlier run left there.
    """
    # Two layouts: ranks merged into a directory of their own (`--launch-ranks`), or a lone
    # rank merged in place, whose traces are already where they belong.
    in_place = [directory.resolve() == output_dir.resolve() for directory in rank_dirs]
    if any(in_place) and len(rank_dirs) > 1:
        raise ValueError(
            "ranks merge into a directory of their own; only a lone rank merges in place"
        )
    records = read_rank_records(
        [directory / f"rank_{rank}.json" for rank, directory in enumerate(rank_dirs)]
    )
    check_input_coverage(records, [record["routes"] for record in records])
    rows: list[dict] = []
    sidecars: list[dict] = []
    failures: list[list[str]] = []
    mines = records[0]["scope"]["source"]["mining"] is not None
    labels = mines and records[0]["scope"]["source"]["mining"]["label"] is not None
    mined: list[dict] = []
    traces: list[Path] = []
    for rank, directory in enumerate(rank_dirs):
        if mines:
            mined += _read_lines(directory / f"mined_{rank}.jsonl")
        rank_rows = _read_lines(directory / f"segments_{rank}.jsonl")
        rank_sidecars = _read_lines(directory / f"tdigests_{rank}.jsonl")
        rank_failures = [
            [row["route"], row["error"]]
            for row in read_csv_rows(directory / f"failures_{rank}.csv")
        ]
        _check_rank(rank_rows, rank_sidecars, rank_failures, records[rank]["routes"])
        rows += rank_rows
        sidecars += rank_sidecars
        failures += rank_failures
        if (directory / "rollouts").exists():
            traces.append(directory / "rollouts")
    if len({(row["group"], row["route"]) for row in rows}) != len(rows):
        raise ValueError("cannot merge duplicate rollout identities")
    # Everything that can still refuse the ranks runs before anything is published.
    summary = _pooled_summary(rows, sidecars, len(failures), records)
    if mines:
        summary["mpd"] = mpd(mined)
    if labels:
        profile, samples = _mined_samples(rank_dirs, mined)
    scope = records[0]["scope"]
    output_dir.mkdir(parents=True, exist_ok=True)
    if not any(in_place):
        if (output_dir / "recording").exists():
            raise FileExistsError(
                f"{output_dir} contains a recording. Choose a fresh output directory."
            )
        if scope["source"].get("recording"):
            _merge_recordings(rank_dirs, output_dir, records)
    if any(in_place):
        for name in ("segments_0.jsonl", "tdigests_0.jsonl", "failures_0.csv"):
            (output_dir / name).unlink()
        if mines:
            (output_dir / "mined_0.jsonl").unlink()
    else:
        _publish_traces(traces, output_dir)
    write_text_atomic(
        output_dir / "segments.jsonl", "".join(json.dumps(r, default=float) + "\n" for r in rows)
    )
    write_text_atomic(
        output_dir / "tdigests.jsonl",
        "".join(json.dumps(s, default=float) + "\n" for s in sidecars),
    )
    write_csv_atomic(output_dir / "failures.csv", ["route", "error"], failures)
    if mines:
        write_text_atomic(output_dir / "mined.jsonl", "".join(json.dumps(r) + "\n" for r in mined))
    else:
        (output_dir / "mined.jsonl").unlink(missing_ok=True)
    if labels:
        _merge_mined_scenes(rank_dirs, output_dir, profile, samples)
    else:
        _remove_tree(output_dir / MINED_SCENES)
    write_json_atomic(output_dir / "summary.json", summary, sort_keys=False)
    write_json_atomic(
        output_dir / "run.json",
        {
            **scope,
            **stamp("t4.closed-loop.run", 1),
            "devkit": records[0]["devkit"],
            "status": "failed" if failures else "completed",
            "world_size": len(rank_dirs),
            "num_completed": len(rows),
            "num_failed": len(failures),
        },
    )
    return summary


def _remove_tree(path: Path) -> None:
    """Remove the directory `path` if it exists (`rmtree` refuses a symlink there)."""
    if path.exists():
        shutil.rmtree(path)


def _merge_recordings(rank_dirs, output_dir, records):
    """Collect per-rank replay evidence through the portable recording API."""
    with TemporaryDirectory(dir=output_dir) as staging:
        writer = EvaluationRunWriter(Path(staging) / "recording")
        for directory, record in zip(rank_dirs, records, strict=True):
            reader = EvaluationRunReader(directory / "recording/run.json")
            expected = {route for _, route in record["routes"]}
            failed = set(record["failed"])
            for case in reader:
                if case.case_id not in expected or (case.status == "error") != (
                    case.case_id in failed
                ):
                    raise ValueError(
                        "recording differs from the rank's assigned routes or failures"
                    )
                expected.remove(case.case_id)
                writer.append(case)
            if expected:
                raise ValueError("recording does not cover its assigned routes")
        writer.finish()
        writer.root.rename(output_dir / "recording")


def _publish_traces(sources: Sequence[Path], output_dir: Path) -> None:
    """Replace the traces of an earlier run in ``output_dir/rollouts`` with those of ``sources``.

    The ranks have validated by now. The copy is staged beside the target, so a failed copy leaves
    the published traces whole.
    """
    staging = output_dir / ".rollouts.staging"
    _remove_tree(staging)
    staging.mkdir()
    for source in sources:
        shutil.copytree(source, staging, dirs_exist_ok=True)
    _remove_tree(output_dir / "rollouts")
    staging.rename(output_dir / "rollouts")


def _mined_samples(rank_dirs: Sequence[Path], mined: Sequence[dict]) -> tuple[Any, list[tuple]]:
    """The frame grid of the ranks' training Scenes, and the sample of each credited frame.

    The samples cover every credited frame that has a Scene, in the order of the records ``mined``
    and their credited frames. Raises ValueError when the ranks' grids differ or a credited Scene is
    missing.
    """
    written = [written_dataset(directory / MINED_SCENES) for directory in rank_dirs]
    profiles = [profile for profile, _ in written]
    if any(profile != profiles[0] for profile in profiles):
        raise ValueError("the ranks wrote their training Scenes on different frame grids")
    found = {scene_id: entry for _, scenes in written for scene_id, entry in scenes.items()}
    wanted = [
        entry["scene_id"]
        for record in mined
        for entry in record.get("credited", ())
        if "scene_id" in entry
    ]
    if missing := sorted(set(wanted) - found.keys()):
        raise ValueError(f"the ranks wrote no training Scene for {missing[:3]}")
    return profiles[0], [found[scene_id] for scene_id in wanted]


def _merge_mined_scenes(
    rank_dirs: Sequence[Path], output_dir: Path, profile: Any, samples: Sequence[tuple]
) -> None:
    """Gather the ranks' training Scenes into the Scene dataset ``output_dir/mined_scenes``.

    The dataset is on the frame grid ``profile``; its index is the written ``samples`` in order.
    """
    target = output_dir / MINED_SCENES
    if not any(directory.resolve() == output_dir.resolve() for directory in rank_dirs):
        _remove_tree(target)
        for directory in rank_dirs:
            shutil.copytree(directory / MINED_SCENES, target, dirs_exist_ok=True)
    writer = SceneDatasetWriter(target, profile=profile)
    for sample in samples:
        writer.include_written_sample(*sample)
    writer.finish()


def _read_lines(path: Path) -> list[dict]:
    """The JSON objects of a JSON-lines file."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


# ---- from a config ---------------------------------------------------------------------------


@runtime_checkable
class NativeBuild(Protocol):
    """Optional build provenance for external dependencies."""

    @staticmethod
    def build() -> dict[str, str]:
        """Preflight the binding and identify its compiled sources."""
        ...


def _replay_settings(driver, simulator, device):
    """Validate the two independently replaceable components before opening a dataset."""
    if "controller" not in driver and "vehicle_model" not in simulator:
        if "planner_latency_s" in simulator or "control_mode" in simulator:
            raise ValueError(
                "control settings require driver.controller and simulator.vehicle_model"
            )
        direct = require_mapping(simulator.get("tracking", {}), "simulator.tracking")
        if set(direct) - {"name", "params"}:
            raise ValueError("simulator.tracking takes name and params")
        name = require_choice(
            direct.get("name", "placed"), "tracking.name", ("placed", "pure_pursuit")
        )
        params = require_mapping(direct.get("params", {}), "tracking.params")
        return ReplaySettings(tracking=name, params=params), {}
    if "tracking" in simulator or "controller" not in driver or "vehicle_model" not in simulator:
        raise ValueError(
            "set both driver.controller and simulator.vehicle_model and omit simulator.tracking"
        )
    controller = require_mapping(driver["controller"], "driver.controller")
    model = require_mapping(simulator["vehicle_model"], "simulator.vehicle_model")
    for component in (controller, model):
        if set(component) - {"factory", "kwargs"}:
            raise ValueError("controller and vehicle model specifications take factory and kwargs")
        require_mapping(component.get("kwargs", {}), "kwargs")
    resolve_factory(controller)
    vehicle = resolve_factory(model)
    latency = s_to_ns(
        require_float(simulator.get("planner_latency_s", 0.0), "planner_latency_s", minimum=0)
    )
    mode = require_choice(simulator.get("control_mode", "auto"), "control_mode", ("auto", "step"))
    build = vehicle.build() if isinstance(vehicle, NativeBuild) else {}
    return ReplaySettings(
        partial(build_controller, controller, device=device),
        partial(vehicle, **model.get("kwargs", {})),
        latency,
        mode == "step",
    ), build


def _input_data_list(
    spec: Mapping[str, Any], simulator: Mapping[str, Any]
) -> AnchorDataList | RangeDataList:
    """The data list of the input, restricted to the rows the job runs."""
    data_list = load_data_list(spec["data_list"])
    if isinstance(data_list, RangeDataList):
        if "episode_s" in simulator or "center_stride" in spec:
            raise ValueError("explicit ranges already define starts and lengths")
        if spec.get("max_rows") is not None:
            limit = require_int(spec["max_rows"], "max_rows", minimum=1)
            data_list = RangeDataList(
                data_list.range_index, data_list.rows[:limit], path=data_list.path
            )
    else:
        data_list = select_data_list(
            data_list, center_stride=spec.get("center_stride"), max_rows=spec.get("max_rows")
        )
        if "episode_s" not in simulator:
            raise ValueError("an anchor data list requires simulator.episode_s")
    return data_list


def _named_modes(
    data_list: AnchorDataList | RangeDataList, simulator: Mapping[str, Any]
) -> set[str]:
    """The perception modes the spans of a range list name, checked; empty when none does."""
    # A range list may name each span's perception mode; then the list alone decides it.
    spans = (
        [ref.perception_mode for ref in data_list] if isinstance(data_list, RangeDataList) else []
    )
    named = {name for name in spans if name is not None}
    if named:
        if None in spans:
            raise ValueError("name a perception_mode on every span of the data list or on none")
        if "perception_mode" in simulator:
            raise ValueError(
                "the data list names each span's perception_mode; drop simulator.perception_mode"
            )
        if not named <= set(PERCEPTION_MODES):
            raise ValueError(f"a span's perception_mode must be one of {PERCEPTION_MODES}")
    return named


def _simulator_configs(simulator: Mapping[str, Any], modes: set[str]) -> dict[str, SimulatorConfig]:
    """The simulator of each perception mode, with the job's settings over its defaults."""
    return {
        name: replace(
            PERCEPTION[name],
            replan_steps=require_int(
                simulator.get("replan_steps", PERCEPTION[name].replan_steps),
                "replan_steps",
                minimum=1,
            ),
            goal_reach_m=float(simulator.get("goal_reach_m", PERCEPTION[name].goal_reach_m)),
            max_steps_per_frame=require_int(
                simulator.get("max_steps_per_frame", PERCEPTION[name].max_steps_per_frame),
                "max_steps_per_frame",
                minimum=1,
            ),
        )
        for name in modes
    }


def build_job(config: Mapping[str, Any], device: str) -> tuple[ClosedLoopInput, PassRules]:
    """The input and pass rules a job config describes.

    The config keys are those of ``docs/examples/closed_loop.yaml``, which a test keeps complete.
    """
    config = require_mapping(config, "the job config")
    if set(config) - CONFIG_KEYS:
        raise ValueError(f"unknown job config keys {sorted(set(config) - CONFIG_KEYS)}")
    recording = require_choice(
        config.get("recording", "none"), "recording", ("none", "facts", "full")
    )
    spec = require_mapping(config.get("input"), "input")
    if set(spec) - INPUT_KEYS:
        raise ValueError(f"unknown input keys {sorted(set(spec) - INPUT_KEYS)}")
    simulator = require_mapping(config.get("simulator", {}), "simulator")
    if set(simulator) - SIMULATOR_KEYS:
        raise ValueError(f"unknown simulator keys {sorted(set(simulator) - SIMULATOR_KEYS)}")
    mode = simulator.get("perception_mode", PERCEPTION_MODES[0])
    if mode not in PERCEPTION_MODES:
        raise ValueError(f"perception_mode must be one of {PERCEPTION_MODES}")
    target = resolve_device(device)
    rules = PassRules.read(config.get("pass_conditions"))
    if "data_list" not in spec:
        raise ValueError("input needs a data_list")
    if not config.get("driver"):
        raise ValueError("a data_list input takes a driver")
    driver_spec = require_mapping(config["driver"], "driver")
    replay, build = _replay_settings(driver_spec, simulator, str(target))
    data_list = _input_data_list(spec, simulator)
    named = _named_modes(data_list, simulator)
    modes = named or {mode}
    built = build_driver(driver_spec, device=str(target))
    sensors = built.sensors
    sims = _simulator_configs(simulator, modes)
    perturbations = tuple(
        Perturbation(**require_mapping(p, "perturbations item"))
        for p in config.get("perturbations") or [{}]
    )
    scope = {
        "driver": dict(driver_spec),
        "inference_identity": inference_identity(
            driver_spec,
            source={
                "history_frames": built.requirements.history_frames,
                "sensors": sensors.__dict__,
            },
        ),
        "simulator": dict(simulator),
        "build": build,
        "center_stride": spec.get("center_stride"),
        "max_rows": spec.get("max_rows"),
    }
    return (
        SceneInput(
            built,
            data_list,
            target,
            sims,
            None if named else mode,
            float(simulator["episode_s"]) if "episode_s" in simulator else None,
            sensors,
            replay,
            perturbations,
            batch_size=require_int(
                spec.get("batch_size", SceneInput.batch_size), "batch_size", minimum=1
            ),
            rolling_start_mps=simulator.get("rolling_start_mps"),
            scope=scope,
            recording=recording,
            mining=MiningRules.read(config["mining"]) if "mining" in config else None,
        ),
        rules,
    )
