"""Distributed open-loop scoring of the plans a validation pass produces, for any model."""

from __future__ import annotations

import json
import logging
import math
import shutil
import time
from collections.abc import Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any

from t4scene import PlanningOutputs

from e2e_devkit.common.artifact_io import write_json_atomic, write_text_atomic
from e2e_devkit.common.extras import require_extra
from e2e_devkit.common.validation import (
    require_bool,
    require_choice,
    require_float,
    require_int,
    require_path_text,
    require_string_tuple,
    require_text,
)
from e2e_devkit.data.t4.datalists import select_data_list
from e2e_devkit.data.t4.plan_files import (
    link_plan_files,
    read_plan_files,
    write_ego_plans,
)
from e2e_devkit.data.t4.source import DEFAULT_SCENE_CACHE_SIZE
from e2e_devkit.evaluation.open_loop import job
from e2e_devkit.evaluation.open_loop.config import (
    stored_plans_config,
    stored_plans_evaluators,
)
from e2e_devkit.training.loggers import logging_step

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import pytorch_lightning as pl
    from pytorch_lightning.utilities.types import STEP_OUTPUT

    from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig
else:
    pl = require_extra("pytorch_lightning")


def group_metrics(group: Mapping[str, Any]) -> dict[str, float]:
    """The metrics of one report group (``report["groups"][label]``) as ``{name: value}``.

    Each evaluator's aggregate is keyed by its full metric name.

    :raises ValueError: for a metric name that two evaluators report, and for a nonfinite value.
    """
    flat: dict[str, float] = {}
    for evaluator, aggregate in group.items():
        for name, value in aggregate.items():
            if isinstance(value, Mapping):
                value = value.get("mean")
            if name == "num_scenes" or isinstance(value, bool):
                continue
            if not isinstance(value, (int, float)):
                continue
            if name in flat:
                first = next(other for other in group if name in group[other])
                raise ValueError(f"evaluators {first!r} and {evaluator!r} both report {name!r}")
            if not math.isfinite(value):
                raise ValueError(f"evaluator {evaluator!r} reports a nonfinite {name!r}")
            flat[name] = float(value)
    return flat


def publish_score_report(
    trainer: pl.Trainer,
    epoch: int,
    metrics: Mapping[str, float],
    *,
    log_prefix: str = "devkit",
) -> None:
    """Write one group's metrics (:func:`group_metrics`) to every logger the trainer carries.

    Public because the same mapping is produced for subsets of the scored windows. A caller
    that groups the report holds one per group, and each must reach the logger under the same
    names and on the same step, or a group's curve plots against a different x-axis from the
    total it belongs to.
    """
    payload = {f"{log_prefix}/{name}": float(value) for name, value in metrics.items()}
    if not payload:
        return
    payload["epoch"] = int(epoch)
    # The step Lightning stamps ``val/*`` with; ``global_step`` counts optimizer steps and
    # diverges from it under gradient accumulation.
    step = logging_step(trainer)
    if step is None:
        step = int(epoch)
    for sink in getattr(trainer, "loggers", []) or []:
        log_metrics = getattr(sink, "log_metrics", None)
        if not callable(log_metrics):
            continue
        try:
            log_metrics(payload, step=step)
        except Exception:
            # Telemetry is best effort and must not abort scoring.
            logger.exception("official devkit report logger failed")


class PlanScoreCallback(pl.Callback):
    """Score the plans a model's validation pass produces, through the shared devkit.

    The contract with the model is one thing: ``validation_step`` returns a
    mapping whose ``"ego_plans"`` is a list of T4Scene ``PlanningOutputs`` batches, one
    per validated window Scene -- the selected candidate (candidate 0) of each Scene
    anchor, in that anchor's ego axes (:func:`~e2e_devkit.data.t4.plan_files.batch_plans` builds
    them from a batch). Collecting the plans, merging the ranks' into one
    plan directory per validation, distributed scoring, report merging and
    logger writes all stay here.
    """

    def __init__(
        self,
        data_list: str | Path,
        output_dir: str | Path,
        *,
        version: str = "v2",
        metric_names: tuple[str, ...] | None = None,
        batch_size: int = 128,
        center_stride: int = 1,
        scene_cache_size: int = DEFAULT_SCENE_CACHE_SIZE,
        max_consecutive_failures: int = 3,
        compile_rollout: bool = False,
        log_prefix: str = "devkit",
        status_timeout_s: float = 3600.0,
        tag_groups: tuple[str, ...] = (),
    ) -> None:
        super().__init__()
        self.batch_size = require_int(batch_size, "official devkit batch_size", minimum=1)
        #: The validation list's windows the model runs on: every ``center_stride``-th centre.
        self.center_stride = require_int(center_stride, "official devkit center_stride", minimum=1)
        # How long a rank waits on a peer's status file before giving up. The wait costs the
        # whole job's GPUs, so the default is a backstop rather than a budget: shorten it
        # for a run whose validation shard is small enough that an hour of silence can only
        # mean a wedged rank.
        self.status_timeout_s = require_float(
            status_timeout_s,
            "official devkit status_timeout_s",
            minimum=0.0,
            inclusive=False,
        )
        self.scene_cache_size = require_int(
            scene_cache_size, "official devkit scene_cache_size", minimum=1
        )
        #: Report prefixes the job also groups every metric by (``vehicle`` and Scene-tag
        #: prefixes): the report's ``groups``, read by :func:`group_metrics`.
        self.tag_groups = require_string_tuple(tag_groups, "official devkit tag_groups")
        self.max_consecutive_failures = require_int(
            max_consecutive_failures,
            "official devkit max_consecutive_failures",
            minimum=1,
        )
        self.data_list = (
            Path(require_path_text(data_list, "official devkit data_list")).expanduser().resolve()
        )
        self.output_dir = (
            Path(require_path_text(output_dir, "official devkit output_dir")).expanduser().resolve()
        )
        self.version = require_choice(version, "official devkit version", {"v1", "v2"})
        self.metric_names = (
            None
            if metric_names is None
            else require_string_tuple(metric_names, "official devkit metric_names")
        )
        self.compile_rollout = require_bool(compile_rollout, "official devkit compile_rollout")
        self.log_prefix = require_text(log_prefix, "official devkit log_prefix").strip("/")
        if not self.log_prefix:
            raise ValueError("official devkit log_prefix must not be empty")
        self._active = False
        self._validation_key = (0, 0)
        self._plans: list[PlanningOutputs] = []
        self._error: str | None = None
        self._consecutive_failures = 0
        #: Path of the last scored validation's merged ``report.json`` (every rank): the
        #: seam for consumers that act on the official score after validation, so they do
        #: not re-derive this callback's file layout. Updated only on a scored validation;
        #: a later failed one keeps it.
        self.last_report_path: Path | None = None

    def validation_dir(self, epoch: int, step: int) -> Path:
        """The directory one validation's plans, status and reports live in.

        Keyed by the optimizer step as well as the epoch, so that several validations in one
        epoch do not overwrite each other, and a failed validation never leaves the previous
        one's ``aggregate.json`` in place for its consumers to read as its own.
        """
        return self.output_dir / f"epoch-{epoch:04d}-step-{step:08d}"

    def score_dir(self, epoch: int, step: int) -> Path:
        """Where the open-loop job writes the validation's per-rank and merged results."""
        return self.validation_dir(epoch, step) / "score"

    def report_path(self, epoch: int, step: int) -> Path:
        """Where the validation at ``(epoch, step)`` puts its merged ``report.json``.

        Public: read the location from the callback instead of re-deriving the
        directory convention, so a layout change here cannot silently strand a
        downstream consumer. ``step`` is ``trainer.global_step``, which does
        not move during validation. The report carries the scoring ``version``
        — a consumer that stamps artifacts with the score should verify it
        against the version it believes it is reporting.
        """
        return self.score_dir(epoch, step) / "report.json"

    @staticmethod
    def _barrier() -> None:
        import torch.distributed as dist

        if dist.is_available() and dist.is_initialized():
            dist.barrier()

    @staticmethod
    def _world_size() -> int:
        import torch.distributed as dist

        return dist.get_world_size() if dist.is_available() and dist.is_initialized() else 1

    @staticmethod
    def _remove_dir(path: Path) -> None:
        if path.is_dir():
            shutil.rmtree(path)

    @staticmethod
    def _write_status(path: Path, message: str = "") -> None:
        write_text_atomic(path, message)

    @staticmethod
    def _wait_for_status(
        path: Path, *, failure_path: Path | None = None, timeout_s: float = 3600.0
    ) -> bool:
        deadline = time.monotonic() + timeout_s
        while True:
            if path.is_file():
                return True
            if failure_path is not None and failure_path.is_file():
                return False
            if time.monotonic() >= deadline:
                raise TimeoutError(f"timed out waiting for {path}")
            time.sleep(0.25)

    def on_validation_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        active = not bool(getattr(trainer, "sanity_checking", False))
        self._active = active
        epoch = int(getattr(trainer, "current_epoch", 0))
        step = int(getattr(trainer, "global_step", 0))
        rank = int(getattr(trainer, "global_rank", 0))
        if active and rank == 0:
            # A validation re-run at the same step (a resumed attempt) starts
            # from nothing, its report included.
            directory = self.validation_dir(epoch, step)
            for name in ("score-ready", "score-complete", "score-failed"):
                (directory / name).unlink(missing_ok=True)
            for index in range(self._world_size()):
                for suffix in ("complete", "failed"):
                    (directory / f"score-rank-{index:05d}.{suffix}").unlink(missing_ok=True)
                self._remove_dir(self._rank_path(directory, index))
                self._rank_failure_path(directory, index).unlink(missing_ok=True)
            self._remove_dir(directory / "plans")
            # The windows every rank scores: the ones the model planned.
            select_data_list(self.data_list, center_stride=self.center_stride).write(
                directory / "windows.json"
            )
        if active:
            self._barrier()
        self._plans = []
        self._error = None

    def on_validation_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        if not self._active or outputs is None:  # None: an empty rank's placeholder batch
            return
        plans = outputs.get("ego_plans") if isinstance(outputs, Mapping) else None
        if plans is None:
            # Recorded, not raised: this rank would leave the collectives the
            # others are waiting in. The epoch end shares it with every rank.
            self._error = (
                "validation_step must return a mapping with 'ego_plans' (a list of PlanningOutputs), "
                f"got {type(outputs).__name__}"
                + (f" with keys {sorted(outputs)}" if isinstance(outputs, Mapping) else "")
            )
            return
        self._plans.extend(plans)

    @staticmethod
    def _rank_path(directory: Path, rank: int) -> Path:
        return directory / f"plans-rank-{rank:05d}"

    @staticmethod
    def _rank_failure_path(directory: Path, rank: int) -> Path:
        return directory / f"plans-rank-{rank:05d}.failed"

    def _write_rank_plans(self, directory: Path, rank: int) -> None:
        """Write this rank's plans, or what refused them.

        A refusal is written as the rank's ``.failed`` text, not raised or retried. Every cause
        (no plans in a step's output, a non-finite pose) is a property of what the module
        returned, so a retry raises identically. Raising would also take this rank out while
        the other ranks wait in the barrier, and the job would hang until the NCCL watchdog
        times out. The merge reads the text, fails the epoch for every rank alike, and names
        the rank that caused it.
        """
        try:
            if self._error is not None:
                raise RuntimeError(self._error)
            write_ego_plans(self._rank_path(directory, rank), self._plans)
        except Exception as error:
            logger.exception("official plan export failed on rank %d", rank)
            write_text_atomic(self._rank_failure_path(directory, rank), repr(error))

    def _merge_plans(self, directory: Path, world_size: int, plans_path: Path) -> dict[str, int]:
        """Merge every rank's plans and publish their validated sampling grid for scoring."""
        errors: list[str] = []
        shards: list[Path] = []
        for rank in range(world_size):
            failure = self._rank_failure_path(directory, rank)
            shard = self._rank_path(directory, rank)
            if failure.is_file():
                errors.append(f"rank {rank}: {failure.read_text(encoding='utf-8')}")
            elif not shard.is_dir():
                errors.append(f"missing rank plans directory: {shard}")
            else:
                shards.append(shard)
        if errors:
            raise RuntimeError("; ".join(errors))
        files = read_plan_files(shards)  # decodes each file once; refuses a Scene twice
        batches = [batch for _, batch in files]
        plans = [plan for batch in batches for plan in batch.outputs]
        if not plans:
            raise RuntimeError("official devkit validation produced no plans")
        grids = {(plan.interval_ns, plan.poses.shape[1]) for plan in plans}
        if len(grids) > 1:
            raise RuntimeError(f"plans disagree on interval and length: {sorted(grids)}")
        producers = {repr(batch.meta.producer) for batch in batches}
        if len(producers) > 1:
            raise RuntimeError(f"ranks disagree on the plan producer: {sorted(producers)}")
        # The ranks' files are final, so they are linked, not written again.
        link_plan_files(files, plans_path)
        interval_ns, steps = grids.pop()
        return {"count": len(plans), "interval_ns": interval_ns, "steps": steps}

    def _config(
        self, directory: Path, rank: int, world_size: int, plans_path: Path, grid: Mapping[str, int]
    ) -> SceneOpenLoopConfig:
        """The open-loop job scoring this validation's merged plans over its windows."""

        evaluators = stored_plans_evaluators(
            interval_ns=grid["interval_ns"],
            steps=grid["steps"],
            version=self.version,
            metric_names=self.metric_names,
            compile_rollout=self.compile_rollout,
        )
        return stored_plans_config(
            data_list=directory / "windows.json",
            plans=plans_path,
            output=self.score_dir(*self._validation_key),
            evaluators=evaluators,
            device="auto",
            rank=rank,
            world_size=world_size,
            scene_cache_size=self.scene_cache_size,
            batch_size=self.batch_size,
            tag_groups=self.tag_groups,
        )

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        if not self._active:
            return
        epoch = int(trainer.current_epoch)
        step = int(getattr(trainer, "global_step", 0))
        directory = self.validation_dir(epoch, step)
        self._validation_key = (epoch, step)
        rank = int(getattr(trainer, "global_rank", 0))
        world_size = self._world_size()
        plans_path = directory / "plans"
        ready = directory / "score-ready"
        failed = directory / "score-failed"
        complete = directory / "score-complete"
        try:
            self._write_rank_plans(directory, rank)
            self._barrier()

            if rank == 0:
                try:
                    write_json_atomic(ready, self._merge_plans(directory, world_size, plans_path))
                except Exception as error:
                    logger.exception("official plan merge failed at epoch %d", epoch)
                    self._write_status(failed, repr(error))

            if self._wait_for_status(ready, failure_path=failed, timeout_s=self.status_timeout_s):
                rank_complete = directory / f"score-rank-{rank:05d}.complete"
                rank_failed = directory / f"score-rank-{rank:05d}.failed"
                try:
                    grid = json.loads(ready.read_text(encoding="utf-8"))
                    config = self._config(directory, rank, world_size, plans_path, grid)
                    job.run(config)
                    self._write_status(rank_complete, "ok")
                except Exception as error:
                    logger.exception("official GPU scoring failed on rank %d", rank)
                    self._write_status(rank_failed, repr(error))

                if rank == 0:
                    failures = []
                    for index in range(world_size):
                        rank_complete = directory / f"score-rank-{index:05d}.complete"
                        rank_failed = directory / f"score-rank-{index:05d}.failed"
                        if not self._wait_for_status(
                            rank_complete,
                            failure_path=rank_failed,
                            timeout_s=self.status_timeout_s,
                        ):
                            failures.append(rank_failed.read_text(encoding="utf-8"))
                    if failures:
                        self._write_status(failed, "; ".join(failures))
                    else:
                        try:
                            report = job.merge(config)
                            metrics = group_metrics(report["groups"].get("all", {}))
                            if not metrics:
                                raise RuntimeError(
                                    f"no validation metrics to publish, see {self.report_path(epoch, step)}"
                                )
                            publish_score_report(
                                trainer, epoch, metrics, log_prefix=self.log_prefix
                            )
                            self._write_status(complete, "ok")
                        except Exception as error:
                            logger.exception("official report merge failed at epoch %d", epoch)
                            self._write_status(failed, repr(error))
        except Exception as error:
            logger.exception("official scoring coordination failed on rank %d", rank)
            if rank == 0:
                self._write_status(failed, repr(error))
            else:
                self._write_status(directory / f"score-rank-{rank:05d}.failed", repr(error))

        # Every rank polls the same pair, so every rank reaches the same
        # verdict and they escalate together instead of one raising into a
        # barrier the others are still waiting on.
        scored = self._wait_for_status(
            complete, failure_path=failed, timeout_s=self.status_timeout_s
        )
        if scored:
            self.last_report_path = self.report_path(epoch, step)
        self._barrier()
        self._active = False
        self._plans = []
        self._error = None
        self._note_outcome(epoch, scored, directory)

    def _note_outcome(self, epoch: int, scored: bool, directory: Path) -> None:
        """Stop a run that has scored nothing for several epochs running.

        One failed epoch is absorbed: a wedged rank or an unreadable scene
        should not end a training run that is otherwise healthy. A run that
        keeps training while reporting no official score is not doing what it
        was launched to do, and nothing else will say so: the per-rank
        failures are caught and written to disk, and the loop carries on.
        """
        if scored:
            self._consecutive_failures = 0
            return
        self._consecutive_failures += 1
        if self._consecutive_failures < self.max_consecutive_failures:
            logger.warning(
                "official scoring produced nothing at epoch %d (%d in a row, aborting at %d)",
                epoch,
                self._consecutive_failures,
                self.max_consecutive_failures,
            )
            return
        raise RuntimeError(
            f"official scoring produced no score for {self._consecutive_failures} "
            f"consecutive epochs, through epoch {epoch}; see "
            f"{directory}/score-failed"
        )


__all__ = ["PlanScoreCallback", "group_metrics", "publish_score_report"]
