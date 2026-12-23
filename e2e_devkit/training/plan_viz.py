"""Pictures of the plans a validation pass produces, for any model.

It puts a figure of the model's plans in front of whoever is watching the run.

:class:`PlanVizCallback` reads the T4Scene ``PlanningOutputs`` batches (one per window Scene) a
module's ``validation_step`` returns (``{"ego_plans": [...]}``, as
:class:`~e2e_devkit.training.plan_score.PlanScoreCallback` does). It picks its subjects spread
across the validation set and every rank, and draws each over its Scene window from the data
list, against the recorded future. See :func:`viz_target_batches` for why the spread matters.
"""

from __future__ import annotations

import hashlib
import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from t4scene import PlanningOutputs, T4Scene

from e2e_devkit.common.extras import require_extra
from e2e_devkit.common.launch import shard_bounds
from e2e_devkit.common.validation import require_float, require_int, require_path_text
from e2e_devkit.data.plans import (
    anchor_ego_pose,
    future_plan,
)
from e2e_devkit.data.t4.datalists import load_data_list
from e2e_devkit.data.t4.source import SceneSource
from e2e_devkit.data.window_id import parse_window_id, plan_key
from e2e_devkit.geometry.angles import cos_sin_to_yaw
from e2e_devkit.geometry.arrays import float64
from e2e_devkit.training.loggers import media_logger, send_images
from e2e_devkit.viz.render.scene import anchor_poses
from e2e_devkit.viz.render.style import OPEN_LOOP_VIEW_HALF_M
from e2e_devkit.viz.render.views import prediction_bev
from e2e_devkit.viz.trajectory import recorded_poses

logger = logging.getLogger(__name__)

if TYPE_CHECKING:
    import pytorch_lightning as pl
    from pytorch_lightning.utilities.types import STEP_OUTPUT
else:
    pl = require_extra("pytorch_lightning")


def viz_target_batches(n_samples: int, num_batches: int) -> tuple[int, ...]:
    """Which validation batch indices to draw one visualisation sample from.

    Evenly spaced across the whole shard, endpoints included.

    Taking the first ``n_samples`` rows of batch 0 is not a sample of the validation set.  Every
    locality-preserving sampler in this pipeline hands a rank a short run of
    consecutive windows from one scene, precisely so the scene cache hits, so
    those rows are the same road a second apart.  Rendered every epoch for the
    length of the run, they cannot show how the model behaves anywhere else, and
    they look plausible while doing it.

    Spacing by BATCH rather than by row is the load-bearing part: rows within
    one batch are neighbouring windows of the same scene under those samplers,
    so spreading *within* a batch still lands in one place.

    :param n_samples: how many samples the caller will render.
    :param num_batches: batches this rank will see this pass.  ``<= 0`` means
        the length is unknown (an ``IterableDataset``) and degrades to the first
        ``n`` batches -- one sample from each of ``n`` batches still beats ``n``
        rows of a single batch.
    :return: ascending, duplicate-free batch indices.
    """
    n = require_int(n_samples, "n_samples", minimum=0)
    if n == 0:
        return ()
    total = require_int(num_batches, "num_batches")
    if total <= 0:
        return tuple(range(n))
    if n >= total:
        return tuple(range(total))
    if n == 1:
        # Mid-shard, not batch 0.  A single picture from the very start of the
        # list is the least representative one on offer.
        return (total // 2,)
    step = (total - 1) / (n - 1)
    return tuple(sorted({round(index * step) for index in range(n)}))


def _distributed_backend() -> Any:
    """Return the initialized torch distributed backend, when there is one."""
    try:
        import torch.distributed as dist
    except (ImportError, RuntimeError):
        return None
    if not dist.is_available() or not dist.is_initialized():
        return None
    return dist


def _distributed_rank() -> int:
    dist = _distributed_backend()
    if dist is None:
        return 0
    return int(dist.get_rank())


def _normalise_batch_count(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return max(0, int(value))


def _validation_batch_counts(local_count: int) -> tuple[int, ...]:
    """Get the validation batch count for every rank participating in DDP."""
    local_count = _normalise_batch_count(local_count)
    dist = _distributed_backend()
    if dist is None:
        return (local_count,)

    world_size = int(dist.get_world_size())
    if world_size <= 1:
        return (local_count,)

    counts: list[Any] = [None] * world_size
    # Counts are tiny, and object gather also handles ranks whose last shard is
    # one batch shorter without introducing a device-specific tensor collective.
    dist.all_gather_object(counts, local_count)
    return tuple(_normalise_batch_count(count) for count in counts)


def _global_media_logger_available(local_available: bool) -> bool:
    """Make the rank-zero image sink decision visible to every DDP rank."""
    dist = _distributed_backend()
    if dist is None:
        return local_available

    world_size = int(dist.get_world_size())
    if world_size <= 1:
        return local_available

    available: list[Any] = [None] * world_size
    # Lightning normally constructs the same logger on every rank, but using
    # rank zero's result explicitly also handles strategies that only attach a
    # logger to the process that owns the external logging run.
    dist.all_gather_object(available, bool(local_available))
    return bool(available[0])


def _viz_target_batches_for_rank(
    n_samples: int,
    batch_counts: Sequence[int],
    rank: int,
) -> tuple[int, ...]:
    """Map globally spread validation targets onto one contiguous rank shard.

    ``viz_target_batches`` works in one rank's local index space.  For a
    contiguous distributed sampler, first choose targets in the concatenated
    rank-order validation stream, then translate only the targets belonging to
    ``rank`` back to local batch indices.
    """
    counts = tuple(_normalise_batch_count(count) for count in batch_counts)
    if not counts or rank < 0 or rank >= len(counts):
        return ()

    n = max(0, int(n_samples))
    if n == 0:
        return ()

    total = sum(counts)
    if total <= 0:
        # An IterableDataset has no endpoint to spread across.  Still assign a
        # bounded number of early batches across ranks, instead of having rank
        # zero collect every requested picture by itself.
        world_size = len(counts)
        if world_size == 1:
            return viz_target_batches(n, 0)
        if n <= world_size:
            selected_ranks = viz_target_batches(n, world_size)
            return (0,) if rank in selected_ranks else ()
        return tuple(range(shard_bounds(n, rank, world_size)[1]))

    shard_start = sum(counts[:rank])
    shard_end = shard_start + counts[rank]
    global_targets = viz_target_batches(n, total)
    return tuple(
        target - shard_start for target in global_targets if shard_start <= target < shard_end
    )


def _gather_candidates(samples: Sequence[Any]) -> list[Any]:
    """Gather bounded per-rank sample payloads in rank order."""
    dist = _distributed_backend()
    if dist is None:
        return list(samples)

    world_size = int(dist.get_world_size())
    if world_size <= 1:
        return list(samples)

    gathered: list[Any] = [None] * world_size
    # The callback contract is deliberately a handful of numpy/tensor payloads,
    # so an object gather avoids padding variable-sized map tensors to a common
    # shape. Every rank calls this, including ranks with no assigned target.
    dist.all_gather_object(gathered, list(samples))
    flattened: list[Any] = []
    for rank_samples in gathered:
        if isinstance(rank_samples, (list, tuple)):
            flattened.extend(rank_samples)
    return flattened


def _anchor(scene_id: str) -> tuple[str, int]:
    """``(recording, frame)`` of the Scene window a plan was made for."""
    recording, frame, _ = parse_window_id(scene_id)
    return recording, frame


def _stable(batch: PlanningOutputs) -> str:
    return hashlib.sha256(batch.meta.scene_id.encode()).hexdigest()


def select_viz_samples(
    samples: Sequence[Mapping[str, Any]], n_samples: int, min_distance: float = 3.0
) -> list[dict[str, Any]]:
    """Deterministic moving examples, balanced across turns and distinct scenes.

    ``samples`` are mappings with ``gt_xy`` (the recorded future, anchor ego frame) and
    ``scene_id``. Uses only recorded motion, never prediction error: the review set must
    not change as the model improves. Parked windows are omitted, not disguised as
    useful examples. An all-stationary candidate pool produces no pictures.
    """
    if n_samples <= 0:
        return []
    candidates = []
    for sample in samples:
        xy = np.asarray(sample["gt_xy"], dtype=np.float64)[:, :2]
        if len(xy) == 0 or not np.isfinite(xy).all():
            continue
        travel = float(np.linalg.norm(np.diff(np.vstack(([0.0, 0.0], xy)), axis=0), axis=1).sum())
        if travel < min_distance:
            continue
        # The bearing of the final position from the start: the plan's overall turn.
        angle = float(np.degrees(float(cos_sin_to_yaw(float64(xy[-1])))))
        maneuver = "left" if angle > 15 else "right" if angle < -15 else "straight"
        recording, frame = _anchor(sample["scene_id"])
        stable = hashlib.sha256(f"{recording}:{frame}".encode()).hexdigest()
        candidates.append(
            (stable, recording, maneuver, {**sample, "travel_m": travel, "maneuver": maneuver})
        )
    candidates.sort(key=lambda item: item[0])
    selected, scenes, maneuvers = [], set(), set()
    for diverse in (True, False):
        for _, recording, maneuver, sample in candidates:
            if recording in scenes or (diverse and maneuver in maneuvers):
                continue
            selected.append(sample)
            scenes.add(recording)
            maneuvers.add(maneuver)
            if len(selected) >= n_samples:
                return selected
    return selected


class PlanVizCallback(pl.Callback):
    """Draw a spread of a model's validation plans over their Scene windows.

    The model's side of the contract is the same as for scoring: ``validation_step``
    returns ``{"ego_plans": [PlanningOutputs, ...]}``. Nothing else is asked of the module --
    no attributes, no handshake -- because **which** plans are drawn is this callback's
    decision: it keeps one plan from each of the validation batches
    :func:`viz_target_batches` spreads across the complete validation list (mapped onto
    each rank's contiguous shard), gathers the few kept plans at epoch end, and renders
    on rank zero. Each is drawn from its Scene window in ``data_list`` -- map, route,
    lights, boxes, the recorded future -- so the picture does not depend on what the
    model happened to keep of its input.

    Pictures go to the trainer's image logger (``log_image`` or a TensorBoard
    experiment) and, with ``output_dir``, to PNG files. It is deliberately best-effort:
    a plotting or logging failure never aborts training.
    """

    #: The media key every model line's panel shares.
    LOG_KEY = "val/bev_trajectory"

    #: The Scene fields a picture draws.
    FIELDS = frozenset({"ego", "annotations", "map", "route", "traffic_lights"})

    def __init__(
        self,
        data_list: str | Path,
        n_samples: int = 4,
        every_n_epochs: int = 1,
        view_range: float = OPEN_LOOP_VIEW_HALF_M,
        max_failures: int = 3,
        candidate_multiplier: int = 8,
        output_dir: str | Path | None = None,
        min_travel_m: float = 3.0,
    ) -> None:
        """
        :param data_list: the validation list the plans' Scenes are read from.
        :param n_samples: pictures per rendered epoch, chosen among ``n_samples *
            candidate_multiplier`` candidate plans spread across the validation batches.
        :param every_n_epochs: render cadence, counted from epoch 0 so a broken
            picture shows up on the first validation rather than the fifth.
        :param view_range: half-extent of the rendered BEV window, in metres.
        :param max_failures: disable the callback after this many failed epochs.
        :param candidate_multiplier: candidates kept per picture, so that parked
            windows can be skipped.
        :param output_dir: also write the PNGs here; the only sink of a run with no
            image logger.
        :param min_travel_m: the recorded future a window must cover to be drawn;
            parked windows are skipped.
        """
        super().__init__()
        self.data_list = require_path_text(data_list, "data_list")
        self.n_samples = require_int(n_samples, "n_samples", minimum=0)
        self.every_n_epochs = require_int(every_n_epochs, "every_n_epochs", minimum=1)
        self.view_range = require_float(view_range, "view_range", minimum=0.0, inclusive=False)
        self.max_failures = require_int(max_failures, "max_failures", minimum=1)
        self.candidate_multiplier = require_int(
            candidate_multiplier, "candidate_multiplier", minimum=1
        )
        self.output_dir = (
            None if output_dir is None else Path(require_path_text(output_dir, "output_dir"))
        )
        self.min_travel_m = require_float(min_travel_m, "min_travel_m", minimum=0.0)
        self._source: SceneSource | None = None
        self._failures = 0
        self._disabled = False
        self._announced: tuple[int, ...] | None = None
        self._targets: frozenset[int] = frozenset()
        self._kept: list[PlanningOutputs] = []
        self._warned = False

    # ------------------------------------------------------------------ #

    @staticmethod
    def _num_val_batches(trainer: pl.Trainer) -> int:
        """Batches this rank will see this validation pass.

        Read from the trainer rather than from a config: ``limit_val_batches``,
        the validation list and the world size all move it, and a stale count
        collapses the spread back towards the start of the shard without
        anything looking wrong.

        :param trainer: the Lightning trainer.
        :return: the batch count, or ``0`` when it is unknown -- which includes
            Lightning's ``inf`` for a loader with no length.
        """
        counts = getattr(trainer, "num_val_batches", None)
        if isinstance(counts, (list, tuple)):
            counts = counts[0] if counts else 0
        return int(counts) if isinstance(counts, int) and not isinstance(counts, bool) else 0

    def _scheduled(self, trainer: pl.Trainer) -> bool:
        return not trainer.sanity_checking and trainer.current_epoch % self.every_n_epochs == 0

    # ------------------------------------------------------------------ #

    def on_validation_epoch_start(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Decide which of this rank's batches to keep a plan from."""
        scheduled = self._scheduled(trainer)
        local_total = self._num_val_batches(trainer) if scheduled else 0
        batch_counts = _validation_batch_counts(local_total) if scheduled else (0,)
        # With ``output_dir`` there is always a sink, so no rank needs to ask.
        sink = scheduled and (
            self.output_dir is not None
            or _global_media_logger_available(media_logger(trainer) is not None)
        )
        active = scheduled and not self._disabled and sink
        targets = (
            _viz_target_batches_for_rank(
                self.n_samples * self.candidate_multiplier, batch_counts, _distributed_rank()
            )
            if active
            else ()
        )
        self._targets = frozenset(targets)
        self._kept = []

        global_targets = viz_target_batches(
            self.n_samples * self.candidate_multiplier, sum(batch_counts)
        )
        if active and trainer.is_global_zero and global_targets != self._announced:
            # Once per change, into the run's own log, so the sampling policy is visible.
            self._announced = global_targets
            logger.info(
                "PlanVizCallback: %d sample(s) from global validation batches %s "
                "across %d rank shard(s); rank 0 local targets %s",
                len(global_targets),
                list(global_targets),
                len(batch_counts),
                list(targets),
            )

    def on_validation_batch_end(
        self,
        trainer: pl.Trainer,
        pl_module: pl.LightningModule,
        outputs: STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
        dataloader_idx: int = 0,
    ) -> None:
        """Keep one plan of a targeted batch.

        Chosen by a stable hash of its anchor, so the same validation set keeps the same
        plans every epoch; whether it is worth drawing (not parked) is decided later,
        from the recorded future, over all the batches' candidates.
        """
        if batch_idx not in self._targets:
            return
        plans = outputs.get("ego_plans") if isinstance(outputs, Mapping) else None
        if not plans:
            if not self._warned:
                self._warned = True
                logger.warning(
                    "PlanVizCallback: validation_step returned no 'ego_plans'; nothing to draw"
                )
            return
        self._kept.append(min(plans, key=_stable))

    def on_validation_epoch_end(self, trainer: pl.Trainer, pl_module: pl.LightningModule) -> None:
        """Gather the kept plans, then draw and log them on rank zero."""
        kept, self._kept, self._targets = self._kept, [], frozenset()
        if self._scheduled(trainer):
            kept = _gather_candidates(kept)
        if not kept or not trainer.is_global_zero or trainer.sanity_checking:
            return
        sink = media_logger(trainer)
        if sink is None and self.output_dir is None:
            return
        try:
            samples = self._samples(kept)
            selected = select_viz_samples(samples, self.n_samples, self.min_travel_m)
            if not selected:
                logger.info(
                    f"No moving visualization candidates (minimum GT travel {self.min_travel_m:g} m); "
                    "skipping parked windows"
                )
                return
            panels = [self._panel(trainer, sample) for sample in selected]
            if sink is not None:
                send_images(trainer, sink, self.LOG_KEY, [panel[:3] for panel in panels])
            self._failures = 0
        except Exception as error:
            self._failures += 1
            logger.warning(
                "PlanVizCallback failed at epoch %d (%d/%d): %r",
                trainer.current_epoch,
                self._failures,
                self.max_failures,
                error,
            )
            if self._failures >= self.max_failures:
                self._disabled = True
                logger.warning("PlanVizCallback disabled after repeated failures")

    # ------------------------------------------------------------------ #

    def _window(self, scene_id: str, fields: frozenset[str], future: int | None = None) -> T4Scene:
        """The Scene window of a plan, ``future`` rows ahead of its anchor.

        The default ``future`` is the data list's.
        """
        if self._source is None:
            self._source = SceneSource(
                load_data_list(self.data_list), history=1, verify_scenes=False
            )
        recording, frame = _anchor(scene_id)
        stored = self._source.stored(recording)
        return stored.window(
            stored.row(frame),
            1,
            self._source.future if future is None else future,
            fields=fields,
            sensors=self._source.sensors,
        )

    def _samples(self, batches: Sequence[PlanningOutputs]) -> list[dict[str, Any]]:
        """Each plan with the recorded future of its Scene window, in the anchor's ego frame.

        A plan whose window the recorded ego does not cover that far is left out.

        :raises ValueError: when a plan's window id (version included) or decision time is not
            its window's: the recorded future would belong to another build or decision.
        """
        samples = []
        for batch in batches:
            window = self._window(batch.meta.scene_id, frozenset({"ego"}))
            for plan in batch.outputs:
                if plan_key(window) != (batch.meta.scene_id, int(plan.timestamp_ns)):
                    raise ValueError(
                        f"a plan for {batch.meta.scene_id!r} at {int(plan.timestamp_ns)} ns is "
                        f"not for the window {plan_key(window)!r} the data list holds"
                    )
                try:
                    future = future_plan(
                        window, plan.poses.shape[1], int(plan.interval_ns), current_ego_local=True
                    )
                except ValueError:
                    continue
                samples.append(
                    {
                        "scene_id": batch.meta.scene_id,
                        "gt_xy": np.asarray(future.poses[0])[:, :2],
                        "pred_xy": np.asarray(plan.poses[0])[:, :2],
                    }
                )
        return samples

    def _panel(self, trainer: pl.Trainer, sample: dict[str, Any]) -> tuple[str, str, Any]:
        """``(recording, caption, image)`` of one selected sample, and its PNG when asked."""
        gt, pred = sample["gt_xy"], sample["pred_xy"]
        recording, frame = _anchor(sample["scene_id"])
        ade = float(np.linalg.norm(pred - gt, axis=-1).mean())
        # The recording is what makes "are these four different scenes?" answerable
        # from the panel itself.
        caption = (
            f"ep{trainer.current_epoch} | {recording} @ {frame} | "
            f"{sample['maneuver']} | travel {sample['travel_m']:.1f}m | ADE {ade:.2f}m"
        )
        # No future rows: the picture draws the recorded future it is handed, once.
        window = self._window(sample["scene_id"], self.FIELDS, 0)
        history = recorded_poses(window, slice(None, window.current_index + 1))
        if history is not None:
            history = anchor_poses(history[:, :3], anchor_ego_pose(window)).numpy()
        image = prediction_bev(
            gt, pred, scene=window, history=history, view_half_m=self.view_range, title=caption
        )
        if self.output_dir is not None:
            from PIL import Image

            self.output_dir.mkdir(parents=True, exist_ok=True)
            name = f"epoch{trainer.current_epoch:03d}_{sample['scene_id'].replace('/', '_')}.png"
            Image.fromarray(image).save(self.output_dir / name)
        return recording, caption, image

    def teardown(
        self, trainer: pl.Trainer, pl_module: pl.LightningModule, stage: str | None = None
    ) -> None:
        if self._source is not None:
            self._source.close()
            self._source = None
