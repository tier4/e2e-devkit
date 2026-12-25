"""Locality-aware samplers for the row-addressed dataset.

A fully random row permutation makes every worker switch between large
``scene.pb``/LiDAR pack files on almost every sample.  These two samplers
are what keep that from happening, and what keeps an exact validation manifest
exact.
"""

from __future__ import annotations

import itertools
import math
from collections.abc import Sized
from typing import Any, Iterator, cast

import numpy as np
import torch
from torch.utils.data import Dataset, DistributedSampler

from e2e_devkit.common.launch import shard_bounds
from e2e_devkit.common.validation import require_bool, require_int, require_rank

__all__ = ["T4DistributedEvalSampler", "T4SceneDistributedSampler", "mid_epoch_resume"]


class _Sharded(DistributedSampler):
    """A torch ``DistributedSampler`` that says ``world_size`` for torch's ``num_replicas``."""

    @property
    def world_size(self) -> int:
        return self.num_replicas


class T4DistributedEvalSampler(_Sharded):
    """Shard evaluation rows across ranks without padding or duplication.

    ``torch.utils.data.DistributedSampler`` pads the final shard by repeating
    rows when the dataset length is not divisible by the world size. That is
    acceptable for optimization, where every rank must have the same number
    of batches, but it corrupts exact validation manifests: a repeated row is
    a duplicate ``(scene, center)`` prediction. Evaluation does not need equal
    lengths, so assign each original row to exactly one rank instead.

    This intentionally subclasses ``DistributedSampler`` even though its
    iteration policy is different. Lightning uses that type check to recognize
    that the sampler is already DDP-sharded. Keeping it as a plain ``Sampler``
    makes Lightning wrap it in a second distributed sampler, silently leaving
    most of the validation set unevaluated.

    With fewer rows than ranks, the last ranks get no rows, because a repeated
    row would corrupt the manifest. Lightning refuses a loader that is empty on
    one rank only, so give a rank whose ``len(sampler)`` is 0 the loader
    ``DataLoader([None], batch_size=None)`` and return ``None`` from
    ``validation_step`` for its batch, which ``PlanScoreCallback`` skips.
    """

    def __init__(
        self,
        dataset: Dataset,
        *,
        world_size: int | None = None,
        rank: int | None = None,
    ) -> None:
        if world_size is None:
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                world_size = torch.distributed.get_world_size()
            else:
                world_size = 1
        if rank is None:
            if torch.distributed.is_available() and torch.distributed.is_initialized():
                rank = torch.distributed.get_rank()
            else:
                rank = 0
        rank, world_size = require_rank(rank, world_size)
        super().__init__(
            dataset,
            num_replicas=world_size,
            rank=rank,
            shuffle=False,
            drop_last=False,
        )

    def _bounds(self) -> tuple[int, int]:
        """This rank's ``(start, count)`` in a CONTIGUOUS partition of the rows.

        Contiguous, not strided. ``DistributedSampler`` hands rank ``r`` the rows
        ``[r : total : world_size]``, so with many ranks no rank holds two
        adjacent windows, and the devkit's extended comfort pairs a plan with
        the plan one window earlier. Strided sharding therefore leaves
        ``extended_comfort`` unavailable, and the extended PDM-Score
        aggregation then drops that weighted term and renormalises over the
        remaining weights instead of failing (unless ``require_extended_comfort``
        is set). The headline score would read as a full EPDMS while being a
        partial-weight one.

        A contiguous partition costs only ``world_size - 1`` boundary windows
        their predecessor.

        Rows never repeat and none is dropped: the first ``total % world_size``
        ranks take one extra row, which is what makes the manifest exact.
        """
        # ``Dataset`` declares only ``__getitem__``; ``__len__`` comes with the
        # map-style protocol, which is the only kind of dataset this sampler
        # partitions -- so the cast states what torch's type cannot.
        total = len(cast(Sized, self.dataset))
        return shard_bounds(total, self.rank, self.world_size)

    def __iter__(self) -> Iterator[int]:
        start, count = self._bounds()
        return iter(range(start, start + count))

    def __len__(self) -> int:
        return self._bounds()[1]


class T4SceneDistributedSampler(_Sharded):
    """Shuffle T4 rows with configurable scene locality.

    A fully random row permutation makes every worker switch between large
    ``scene.pb``/LiDAR pack files on almost every sample.  This sampler
    shuffles scene order and independently shuffles rows inside each scene,
    then applies DistributedSampler's stride split.  Each rank therefore sees
    the same number of samples and retains scene/file locality without making
    the training set deterministic.

    ``block_rows`` optionally changes the locality granularity.  A positive
    value makes global blocks containing ``block_rows`` rows per rank from one
    scene, then shuffles those blocks across scenes.  A local batch can thus
    contain several scenes while each scene still contributes a short,
    contiguous pack-read run.  ``0`` is the whole-scene mode.

    ``block_ranks`` (run layout only) is how many consecutive ranks share one
    block and must divide the world size. Unset, it is the world size: all ranks
    share one block.
    A full block holds ``block_rows * block_ranks`` rows. An optimizer step
    made of whole blocks draws on ``world_size * batch * accumulation /
    (block_rows * block_ranks)`` blocks. With the default that count halves
    when the world doubles at the same global batch size. Fewer blocks
    make a step's rows less varied, so the same settings can train differently
    at another world size.

    Setting ``block_ranks`` explicitly packs scene tails together before
    assigning blocks to rank groups. For the same inputs, block settings,
    and global batch size, complete optimizer steps shared by both layouts
    contain the same rows if ``batch * accumulation`` is a multiple of
    ``block_rows`` in both layouts. Only ``block_rows=1`` with ``block_ranks=1``
    allows this for every world size that divides the global batch size.
    ``block_ranks=8`` keeps full blocks within one eight-rank node when ranks
    are ordered by node. With ``block_rows > 1``, the last incomplete round
    can share a block across groups to keep identical rank lengths.

    The DataLoader owns ``drop_last`` at the batch boundary.  The sampler
    keeps DistributedSampler's padding semantics so all DDP ranks still have
    identical lengths.

    ``repeats[row]`` visits a row that many times per epoch.  A row's copies
    follow its scene's own rows, so the block and run layouts still read one
    scene's packs together and a row's copies do not sit side by side in one
    batch.  The epoch grows by the copies, sized the way ``DistributedSampler``
    sizes it, so every rank sees the same number.

    ``resume_at`` makes the sampler resumable in the middle of an epoch.
    Lightning builds the loader's iterator before it sets the sampler's epoch
    and skips nothing, so an interrupted epoch would replay epoch 0's
    permutation from its start.  ``resume_at`` settles both before the iterator
    exists: the interrupted epoch's own permutation, minus the samples it
    already trained.
    """

    _resume_epoch = -1
    _resume_skip = 0

    def __init__(
        self,
        dataset: Dataset,
        *args: Any,
        repeats: Any = None,
        **kwargs: Any,
    ) -> None:
        block_rows = kwargs.pop("block_rows", 0)
        self.block_rows = block_rows = require_int(block_rows, "block_rows", minimum=0)
        # ``run_layout`` transposes each full global block so that after
        # DistributedSampler's stride split every rank receives ``block_rows``
        # CONSECUTIVE data-list rows (one per-scene run), instead of rows
        # ``world_size`` apart. Plain block mode preserves nearby PACK reads
        # per worker; run layout additionally makes adjacent WINDOWS land in
        # the same rank's batch — which lets a temporal model
        # deduplicate the (scene, frame) sweeps they share. The cost is
        # higher within-batch correlation; the trade is the experiment's to
        # make, hence a mode and not a default.
        run_layout = kwargs.pop("run_layout", False)
        require_bool(run_layout, "run_layout")
        if run_layout and block_rows == 0:
            raise ValueError("run_layout requires block_rows > 0")
        self.run_layout = run_layout
        block_ranks = kwargs.pop("block_ranks", None)
        if block_ranks is not None:
            require_int(block_ranks, "block_ranks", minimum=1)
            if not run_layout:
                raise ValueError("block_ranks requires run_layout")
        grouper = getattr(dataset, "scene_groups", None)
        if grouper is None:
            raise TypeError("T4SceneDistributedSampler requires a dataset with .scene_groups()")
        # DistributedSampler assumes an initialized process group whenever
        # world_size/rank are omitted.  DataLoader construction is also
        # used in single-process smoke tests and local training, where the
        # correct explicit values are one replica and rank zero.
        if "num_replicas" in kwargs:
            raise TypeError("pass world_size, not num_replicas")
        if "world_size" in kwargs:
            kwargs["num_replicas"] = kwargs.pop("world_size")
        elif not torch.distributed.is_initialized():
            kwargs["num_replicas"] = 1
            kwargs["rank"] = 0
        super().__init__(dataset, *args, **kwargs)
        if block_ranks is not None and self.world_size % block_ranks:
            raise ValueError(
                f"block_ranks {block_ranks} does not divide world_size {self.world_size}"
            )
        self._explicit_block_ranks = block_ranks is not None
        self.block_ranks = self.world_size if block_ranks is None else block_ranks
        self._scene_rows = tuple(grouper())
        rows = np.fromiter(itertools.chain.from_iterable(self._scene_rows), dtype=np.int64)
        total = len(cast(Sized, dataset))
        if not np.array_equal(np.sort(rows), np.arange(total)):
            raise ValueError(
                f"scene_groups() must hold each of the dataset's {total} rows exactly once"
            )
        if repeats is not None:
            self._repeat_rows(repeats)

    def _repeat_rows(self, repeats: Any) -> None:
        if len(repeats) != len(cast(Sized, self.dataset)):
            raise ValueError(
                f"{len(repeats)} repeat counts for a dataset of "
                f"{len(cast(Sized, self.dataset))} rows"
            )
        counts = np.asarray(repeats)
        if (counts < 1).any() or (counts % 1).any():
            raise ValueError("repeat counts must be whole numbers of at least 1")
        self._scene_rows = tuple(
            tuple(rows) + tuple(row for row in rows for _ in range(int(repeats[row]) - 1))
            for rows in self._scene_rows
        )
        total = sum(len(rows) for rows in self._scene_rows)
        if self.drop_last and total % self.world_size:
            self.num_samples = math.ceil((total - self.world_size) / self.world_size)
        else:
            self.num_samples = math.ceil(total / self.world_size)
        self.total_size = self.num_samples * self.world_size

    def resume_at(self, epoch: int, samples: int) -> None:
        """Replay ``epoch`` without its first ``samples`` samples on this rank."""
        self.set_epoch(epoch)
        self._resume_epoch, self._resume_skip = epoch, samples

    def __iter__(self) -> Iterator[int]:
        indices = self._epoch_indices()
        if self._resume_skip and self.epoch == self._resume_epoch:
            skip, self._resume_skip = self._resume_skip, 0
            return itertools.islice(indices, skip, None)
        return indices

    def _epoch_indices(self) -> Iterator[int]:
        generator = torch.Generator()
        generator.manual_seed(self.seed + self.epoch)

        scene_order = list(range(len(self._scene_rows)))
        if self.shuffle:
            scene_order = torch.randperm(len(scene_order), generator=generator).tolist()

        if self.block_rows == 0:
            indices = self._scene_indices(scene_order, generator)
        else:
            # Each rank in a block's group gets a run of ``block_rows`` rows.
            global_block_rows = self.block_rows * self.block_ranks
            blocks = self._blocks(scene_order, generator, global_block_rows)
            if self._explicit_block_ranks:
                indices = self._pack_tails(blocks, global_block_rows)
            elif self.run_layout:
                indices = self._interleave_ranks(blocks, global_block_rows)
            else:
                indices = [row for block in blocks for row in block]
        return self._rank_rows(indices)

    def _scene_indices(self, scene_order: list[int], generator: torch.Generator) -> list[int]:
        """The rows of every scene in ``scene_order``, shuffled within a scene when ``shuffle``."""
        indices: list[int] = []
        for scene_index in scene_order:
            rows = self._scene_rows[scene_index]
            if self.shuffle:
                order = torch.randperm(len(rows), generator=generator).tolist()
                indices.extend(rows[position] for position in order)
            else:
                indices.extend(rows)
        return indices

    def _blocks(
        self, scene_order: list[int], generator: torch.Generator, global_block_rows: int
    ) -> list[list[int]]:
        """Each scene cut into runs of ``global_block_rows`` rows, the runs shuffled when ``shuffle``."""
        blocks: list[list[int]] = []
        for scene_index in scene_order:
            rows = self._scene_rows[scene_index]
            # Keep centers in data-list order inside a block.  The
            # block order is already randomized, while preserving nearby
            # centers here lets ``__getitems__`` turn each scene run into
            # nearby pack reads instead of another random seek pattern.
            ordered = list(rows)
            blocks.extend(
                ordered[start : start + global_block_rows]
                for start in range(0, len(ordered), global_block_rows)
            )
        if self.shuffle:
            block_order = torch.randperm(len(blocks), generator=generator).tolist()
            blocks = [blocks[index] for index in block_order]
        return blocks

    @staticmethod
    def _pack_tails(blocks: list[list[int]], global_block_rows: int) -> list[int]:
        """The blocks in order, with the short ones packed into complete ones."""
        indices: list[int] = []
        # Pack tails as they arrive so groups get equal shares
        # in every complete round of blocks.
        tail: list[int] = []
        for block in blocks:
            if len(block) == global_block_rows:
                indices.extend(block)
            else:
                tail.extend(block)
                if len(tail) >= global_block_rows:
                    indices.extend(tail[:global_block_rows])
                    del tail[:global_block_rows]
        indices.extend(tail)
        return indices

    def _interleave_ranks(self, blocks: list[list[int]], global_block_rows: int) -> list[int]:
        """The blocks dealt into one queue per rank, interleaved so rank ``r`` reads queue ``r``."""
        # Build every rank's sequence directly and interleave, so that
        # ``indices[rank::world_size] == queue[rank]`` holds exactly
        # regardless of partial blocks. A per-block transpose looks
        # equivalent but is not: a scene-tail block whose length is
        # not divisible by ``world_size`` shifts the stride phase of
        # every block after it, silently breaking the runs.
        queues: list[list[int]] = [[] for _ in range(self.world_size)]
        rotate = 0
        for block in blocks:
            if len(block) == global_block_rows:
                for r in range(self.world_size):
                    queues[r].extend(block[r * self.block_rows : (r + 1) * self.block_rows])
            else:
                # Partial blocks become shorter runs, dealt round-robin
                # (rotating so no rank collects every scene tail).
                per = -(-len(block) // self.world_size)
                for offset, start in enumerate(range(0, len(block), per)):
                    queues[(rotate + offset) % self.world_size].extend(block[start : start + per])
                rotate += 1
        target = self.total_size // self.world_size
        # Equalize by MOVING overflow to short queues (one run seam per
        # move), never by trimming: a trim silently drops real rows for
        # the epoch.
        overflow: list[int] = []
        for queue in queues:
            if len(queue) > target:
                overflow.extend(queue[target:])
                del queue[target:]
        for queue in queues:
            if overflow and len(queue) < target:
                take = min(target - len(queue), len(overflow))
                queue.extend(overflow[:take])
                del overflow[:take]
        for queue in queues:
            if not queue:
                # Degenerate tiny dataset: fall back to whatever any
                # rank has; the plain padding below handles it.
                continue
            while len(queue) < target:
                queue.extend(queue[: target - len(queue)])
        if all(queues):
            return [
                queues[position % self.world_size][position // self.world_size]
                for position in range(self.total_size)
            ]
        return [row for block in blocks for row in block]

    def _rank_rows(self, indices: list[int]) -> Iterator[int]:
        """This rank's share of ``indices`` once padded or cut to ``total_size``."""
        if len(indices) < self.total_size:
            padding = self.total_size - len(indices)
            if not indices:
                return iter(())
            repeats = (padding + len(indices) - 1) // len(indices)
            indices += (indices * repeats)[:padding]
        else:
            indices = indices[: self.total_size]
        if self._explicit_block_ranks and self.block_rows > 1:
            stripe = self.block_rows * self.world_size
            full = self.total_size - self.total_size % stripe
            rank_rows: list[int] = []
            for start in range(self.rank * self.block_rows, full, stripe):
                rank_rows.extend(indices[start : start + self.block_rows])
            # Share the final incomplete round evenly to keep equal rank lengths.
            remaining = (self.total_size - full) // self.world_size
            start = full + self.rank * remaining
            rank_rows.extend(indices[start : start + remaining])
            return iter(rank_rows)
        return iter(indices[self.rank : self.total_size : self.world_size])


def mid_epoch_resume(trainer: Any) -> tuple[int, int] | None:
    """``(epoch, batches this rank already trained in it)`` on a mid-epoch resume.

    Read from the loop state the checkpoint restored, which is in place when
    ``train_dataloader`` is requested.  A step checkpoint is written in
    ``on_train_batch_end``, before its batch counts as completed; Lightning
    counts it on restart, and so does this.
    """
    fit_loop = getattr(trainer, "fit_loop", None)
    if fit_loop is None or not fit_loop.restarting:
        return None
    progress = fit_loop.epoch_loop.batch_progress.current
    batches = max(progress.completed, progress.processed)
    return (fit_loop.epoch_progress.current.processed, batches) if batches else None
