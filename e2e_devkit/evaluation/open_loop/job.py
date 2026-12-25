"""Bounded read/prepare, model inference, and ordered score/write stages."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import Future, ProcessPoolExecutor, ThreadPoolExecutor
from concurrent.futures.process import BrokenProcessPool
from contextlib import suppress
from dataclasses import asdict, fields, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import torch
from t4scene import PlanningOutput, PlanningOutputMetadata, PlanningOutputs
from t4scene.data.array_ops import to_numpy

from e2e_devkit.common.artifact_io import fingerprint, write_json_atomic
from e2e_devkit.common.devices import resolve_device
from e2e_devkit.common.launch import (
    EXECUTION_SETTINGS,
    RankInfo,
    check_input_coverage,
    read_rank_records,
    write_rank_record,
)
from e2e_devkit.drivers.contract import Closes, Driver
from e2e_devkit.evaluation.base.result import EvaluationResult
from e2e_devkit.evaluation.evaluators.aggregation import release_diagnostics
from e2e_devkit.evaluation.recording import EvaluationCase, EvaluationRunWriter
from e2e_devkit.evaluation.runner import EvaluationRunner
from e2e_devkit.evaluation.runtime.construction import build_scene_driver
from e2e_devkit.evaluation.runtime.scoring_identity import scoring_identity

from . import visualization
from .pipeline import Loaded, ScenePrefetcher
from .results import ResultWriter, case_records, stored_results, summarize
from .runner import InferenceBatch, OpenLoopCase, SceneBatchOpenLoopRunner

if TYPE_CHECKING:
    from .config import SceneOpenLoopConfig

#: Why a run stops when its drawing processes do: a broken pool fails every drawing after it.
DRAWERS_STOPPED = (
    "the case drawing processes stopped: one could not open the source in a new process "
    "(its error is in this rank's log) or was killed"
)


def _host_plans(plans: Iterable[PlanningOutput | None]) -> list[PlanningOutput | None]:
    """Copy tensor fields for recording and drawing once per device and dtype per scoring group."""
    host = list(plans)
    plan_fields = fields(PlanningOutput)
    groups: defaultdict[tuple[torch.device, torch.dtype], list[tuple[Any, str, torch.Tensor]]] = (
        defaultdict(list)
    )
    for i, plan in enumerate(host):
        if plan is None:
            continue
        for field in plan_fields:
            value = getattr(plan, field.name)
            if not isinstance(value, torch.Tensor):
                continue
            if host[i] is plan:
                host[i] = replace(plan)
            if value.device.type == "cpu":
                setattr(host[i], field.name, to_numpy(value, detach=True, copy_arrays=False))
            else:
                groups[value.device, value.dtype].append((host[i], field.name, value.detach()))
    for group in groups.values():
        # Horizons and candidate counts can differ. Restore views onto one flat host buffer.
        parts = [value.reshape(-1) for _, _, value in group]
        flat = to_numpy(torch.cat(parts) if len(parts) > 1 else parts[0], copy_arrays=False)
        start = 0
        for plan, name, value in group:
            end = start + value.numel()
            setattr(plan, name, flat[start:end].reshape(value.shape))
            start = end
    return host


def config_fingerprint(config: SceneOpenLoopConfig) -> str:
    """The identity of what a rank of ``config`` computes, which every rank must share to merge.

    Its evaluators enter as their scoring fingerprints, so equivalent spellings of a setting (left
    out at its default, ``5`` or ``5.0``) are one run.
    """
    canonical = {k: v for k, v in asdict(config).items() if k not in EXECUTION_SETTINGS}
    canonical["evaluators"] = {
        name: entry["fingerprint"]
        for name, entry in scoring_identity(config.evaluators)["evaluators"].items()
    }
    return fingerprint({"config": canonical, "partition": "contiguous-map-recording-v1"})


def aggregation_evaluators(
    evaluators: Mapping[str, Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    """The evaluator settings with every scorer on the CPU, as aggregation builds them.

    Aggregation scores nothing, so a GPU run merges on any host under the same configuration.
    """
    return {
        name: {**settings, **dict.fromkeys(EXECUTION_SETTINGS & settings.keys(), "cpu")}
        for name, settings in evaluators.items()
    }


def _evaluation_runner(config: SceneOpenLoopConfig) -> EvaluationRunner:
    """The rank's evaluators, built with its GPU current and checked to be plan scorers."""
    device = resolve_device(config.device)
    if device.type == "cuda":
        torch.cuda.set_device(device)  # the evaluators' "auto" is this rank's GPU
    evaluation = EvaluationRunner(config.evaluators, scoring_batch_size=config.scoring_batch_size)
    if evaluation.requirements.keys() != evaluation.evaluators.keys():
        raise ValueError("open loop requires a plan or a sequence of planning decisions")
    return evaluation


def _refuse_recorded_output(config: SceneOpenLoopConfig, root: Path) -> None:
    """Refuse an output directory whose recording this run would orphan or mix with its own."""
    # The other ranks of a recorded run write beside this one until their report is merged.
    replaces_run = config.recording == "none" or (root / "report.json").exists()
    if any(root.glob(f"rank-{'*' if replaces_run else config.rank}/recording")):
        raise FileExistsError(f"{root} contains a recording. Choose a fresh output directory.")


def _remove_stale_outputs(destination: Path, root: Path) -> None:
    """Remove the completion markers and images of an earlier run of this rank."""
    # Completion markers are published only after all work, including drawing.
    for path in (destination / "summary.json", root / "summary.json", root / "report.json"):
        path.unlink(missing_ok=True)
    for path in (destination / "visualization").glob("*.png"):
        path.unlink()


def _unavailable_result(key: str, names: Iterable[str], error: str | None) -> EvaluationResult:
    """The result of a case whose Scene could not be read."""
    result = EvaluationResult(case_id=key, errors={"source": error})  # type: ignore[dict-item]
    for name in names:
        result.errors[f"evaluator.{name}"] = "not evaluated: Scene unavailable"
    return result


def _completed_case(
    key: str, case: OpenLoopCase, output: PlanningOutput | None, excluded: tuple[str, ...]
) -> EvaluationCase:
    """The recording entry of a case that was read, with its plan unless prediction failed."""
    plans = (
        None
        if output is None
        else PlanningOutputs(PlanningOutputMetadata(case.scene.scene_metadata.scene_id), [output])
    )
    return EvaluationCase(
        case_id=key,
        reference_scene=case.scene,
        planning_outputs=plans,
        span_s=case.span_s,
        excluded_evaluators=excluded,
        status="error" if output is None else "completed",
    )


def _infer_and_score(
    source: ScenePrefetcher,
    runner: SceneBatchOpenLoopRunner,
    driver: Driver | None,
    scoring_batch_size: int,
    submit: Callable[
        [Future[None] | None, list[tuple[list[Loaded], InferenceBatch]]], Future[None] | None
    ],
) -> None:
    """Infer each batch on this thread and hand scoring groups to ``submit``; wait for the last."""
    pending: Future[None] | None = None
    group: list[tuple[list[Loaded], InferenceBatch]] = []
    for loaded, batch in source.batches(runner.prepare_batch, driver=driver):
        runner.predict_batch(batch, source.on_reader)
        group.append((loaded, batch))
        # At most one scoring group, one inferred group and one read-ahead.
        if sum(len(loaded) for loaded, _ in group) >= scoring_batch_size:
            pending, group = submit(pending, group), []
    if group:
        pending = submit(pending, group)
    if pending is not None:
        pending.result()


def _rank_summary(
    config: SceneOpenLoopConfig,
    records: list[tuple[EvaluationResult, dict[str, Any]]],
    evaluation: EvaluationRunner,
    expected: dict[str, None],
    inference_identity: dict[str, Any] | None,
) -> dict[str, Any]:
    """The rank's summary: its pooled metrics, the cases it ran and the identities."""
    summary = summarize(records, evaluation, config.tag_groups)
    summary.update(
        expected=len(expected),
        case_ids=list(expected),
        inference_identity=inference_identity,
        scoring_identity=scoring_identity(config.evaluators),
    )
    return summary


def _write_rank_files(
    config: SceneOpenLoopConfig, destination: Path, summary: dict[str, Any], source_input: Any
) -> None:
    """Write the rank's config and, last, its summary record, which marks the rank complete."""
    write_json_atomic(destination / "config.json", asdict(config))
    write_rank_record(
        destination / "summary.json",
        RankInfo(config.rank, config.world_size),
        config_fingerprint(config),
        input=source_input,
        **summary,
    )


def run(config: SceneOpenLoopConfig) -> dict[str, Any]:
    evaluation = _evaluation_runner(config)
    evaluators = evaluation.evaluators
    root = Path(config.output)
    destination = root / f"rank-{config.rank}"
    _refuse_recorded_output(config, root)
    recording = (
        EvaluationRunWriter(destination / "recording") if config.recording != "none" else None
    )
    writer = ResultWriter(destination)
    _remove_stale_outputs(destination, root)
    writer.reset()
    driver: Driver | None = None
    inference_identity: dict[str, Any] | None = None
    records: list[tuple[EvaluationResult, dict[str, Any]]] = []
    drawing: deque[tuple[Future[None], EvaluationResult, dict[str, Any], Path]] = deque()
    expected: dict[str, None] = {}

    def finish_drawing() -> None:
        future, result, info, path = drawing.popleft()
        try:
            future.result()
            result.logs["visualization_path"] = str(path.relative_to(destination))
        except BrokenProcessPool as error:
            raise RuntimeError(DRAWERS_STOPPED) from error
        except Exception as error:
            result.logs["visualization_error"] = f"{type(error).__name__}: {error}"
        writer.write_result(result, info)
        release_diagnostics(evaluators, result)

    def should_draw(result: EvaluationResult) -> bool:
        """Only request host data for images that will be written."""
        return config.visualize == "all" or (
            config.visualize == "failures" and result.passed is False
        )

    def save(
        case: OpenLoopCase | None,
        result: EvaluationResult,
        info: dict[str, Any],
        drawers: ProcessPoolExecutor,
        output: PlanningOutput | None = None,
    ) -> None:
        # Keep scored results durable even if the process stops during drawing.
        writer.write_result(result, info)
        records.append((result, info))
        if output is None or not should_draw(result):
            release_diagnostics(evaluators, result)
            return
        # One drawing batch at most. Waiting here bounds retained results.
        if len(drawing) >= config.batch_size:
            finish_drawing()
        path = writer.visualization_path(info)
        # A drawing process reads the case again from its own Source, so neither the Scene nor
        # the drawing holds this rank's GIL.
        try:
            future = drawers.submit(
                visualization.draw_case,
                info["source_index"],
                visualization.drawn_fields(case.scene),  # type: ignore[union-attr]
                output.poses[0],
                *visualization.case_text(result),
                path,
            )
        except BrokenProcessPool as error:
            raise RuntimeError(DRAWERS_STOPPED) from error
        drawing.append((future, result, info, path))

    def finish_batches(group: list[tuple[list[Loaded], InferenceBatch]]) -> None:
        """Score loaded windows together, then report and record in original source order."""
        results = runner.finish_batches([batch for _, batch in group])
        host = _host_plans(
            output if recording is not None or should_draw(result) else None
            for result, output in results
        )
        scored = iter(zip(results, host, strict=True))
        for loaded, _ in group:
            for case, info, names, error in loaded:
                key = str(info["case_id"])
                if key in expected:
                    raise ValueError(f"duplicate case: {key}")
                expected[key] = None
                excluded: tuple[str, ...] = ()
                if recording is not None and len(names) < len(evaluators):
                    excluded = tuple(name for name in evaluators if name not in names)
                if case is None:
                    result = _unavailable_result(key, names, error)
                    if recording is not None:
                        recording.append(
                            EvaluationCase(
                                case_id=key,
                                tags=tuple(info["tags"]),
                                status="error",
                                excluded_evaluators=excluded,
                            )
                        )
                    save(None, result, info, drawers)
                    continue
                (result, _), output = next(scored)
                if recording is not None:
                    recording.append(
                        _completed_case(key, case, output, excluded),
                        source_index=info["source_index"]
                        if config.recording == "reference"
                        else None,
                    )
                save(case, result, info, drawers, output)
        writer.flush()

    def finish_drawings() -> None:
        while drawing:
            finish_drawing()

    try:
        with (
            ScenePrefetcher(
                config, evaluation.requirements, map_workers=config.map_workers
            ) as source,
            # Drawing holds the GIL; in processes it leaves the rank's threads free.
            visualization.drawing_processes(config.source) as drawers,  # type: ignore[arg-type]
            ThreadPoolExecutor(1, thread_name_prefix="scene-results") as results,
        ):
            if source.indices:
                driver, inference_identity = build_scene_driver(config, source)
            runner = SceneBatchOpenLoopRunner(driver=driver, evaluation=evaluation)
            device = None if runner.requires_main_thread_scoring else runner.scoring_card

            def score(group: list[tuple[list[Loaded], InferenceBatch]]) -> None:
                """``finish_batches`` with the GPU scorer's card current in the scoring thread.

                Overlapped GPU scoring (CUDA-graph capture included) runs there.
                """
                if device is None:
                    return finish_batches(group)
                with torch.cuda.device(device):
                    return finish_batches(group)

            def submit(
                pending: Future[None] | None, group: list[tuple[list[Loaded], InferenceBatch]]
            ) -> Future[None] | None:
                """Wait for the scoring group in flight, then score ``group``.

                It scores on this thread, or overlapped with the next inference.
                """
                if pending is not None:
                    pending.result()
                if runner.requires_main_thread_scoring:
                    finish_batches(group)
                    return None
                return results.submit(score, group)

            _infer_and_score(source, runner, driver, config.scoring_batch_size, submit)
            if runner.requires_main_thread_scoring:
                finish_drawings()
            else:
                results.submit(finish_drawings).result()
        writer.finish()
        if recording is not None:
            recording.finish(
                data_list=config.source["kwargs"]["path"]  # type: ignore[index]
                if config.recording == "reference"
                else None,
                identity=source.input["identity"],
            )
        summary = _rank_summary(config, records, evaluation, expected, inference_identity)
        _write_rank_files(config, destination, summary, source.input)
        return summary
    except BaseException:
        if recording is not None:
            with suppress(OSError):
                recording.root.rmdir()  # only when empty: a recorded case is never removed
        raise
    finally:
        if isinstance(driver, Closes):
            driver.close()  # type: ignore[unreachable]


def merge(config: SceneOpenLoopConfig) -> dict[str, Any]:
    from .report import write_report

    output = Path(config.output)
    expected_fingerprint = config_fingerprint(config)
    records = []
    folders = [output / f"rank-{rank}" for rank in range(config.world_size)]
    summaries = read_rank_records(
        [folder / "summary.json" for folder in folders], run=expected_fingerprint
    )
    for rank, (folder, summary) in enumerate(zip(folders, summaries, strict=True)):
        saved = case_records(folder)
        if saved.keys() != set(summary["case_ids"]):
            raise ValueError(f"rank-{rank} case records differ from its summary's cases; rerun it")
        for case_id in summary["case_ids"]:
            record = saved[case_id]
            image = record["logs"].get("visualization_path")
            if image:
                record["logs"]["visualization_path"] = str(folder / image)
            records.append(record)
    check_input_coverage(summaries, [item["case_ids"] for item in summaries])
    identities = [item.get("inference_identity") for item in summaries if item["case_ids"]]
    if identities and any(identity != identities[0] for identity in identities):
        raise ValueError("rank results have different inference identities")
    # One run fingerprint covers the evaluators' settings and `read_rank_records` requires one
    # devkit, so every rank's scoring identity is the same.
    scoring = next((item["scoring_identity"] for item in summaries if item["case_ids"]), None)
    # Restore source order, independent of the recording/map assignment to ranks.
    records.sort(key=lambda record: record["metadata"].get("source_index", 0))
    evaluation = EvaluationRunner(aggregation_evaluators(config.evaluators))
    report = summarize(stored_results(records, evaluation), evaluation, config.tag_groups)
    report["expected"] = sum(item["expected"] for item in summaries)
    if identities and identities[0] is not None:
        report["inference_identity"] = identities[0]
    if scoring is not None:
        report["scoring_identity"] = scoring
    (output / "summary.json").unlink(missing_ok=True)
    (output / "report.json").unlink(missing_ok=True)
    write_report(output, records, report)
    return report
