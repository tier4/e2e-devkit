"""What the samplers guarantee: locality, exactness, and equal rank lengths."""

from __future__ import annotations

import pytest
import torch

from e2e_devkit.training.sampler import (
    T4DistributedEvalSampler,
    T4SceneDistributedSampler,
)

pytestmark = pytest.mark.training


class _Rows:
    """The only surface the samplers need: ``scene_groups()`` and a length."""

    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def scene_groups(self):
        groups = {}
        for index, (scene, _) in enumerate(self.rows):
            groups.setdefault(scene, []).append(index)
        return tuple(groups.values())


def _dataset(scenes=4, per_scene=8):
    return _Rows([(f"scene-{s:03d}", c) for s in range(scenes) for c in range(per_scene)])


class TestEvalShardingIsExact:
    """A repeated row is a duplicate (scene, centre) prediction in a manifest."""

    @pytest.mark.parametrize("world", [1, 3, 8])
    def test_every_row_lands_on_exactly_one_rank(self, world):
        data = _dataset()
        seen = []
        for rank in range(world):
            seen += list(T4DistributedEvalSampler(data, world_size=world, rank=rank))
        assert sorted(seen) == list(range(len(data)))

    def test_each_rank_gets_a_contiguous_run(self, world=4):
        data = _dataset()
        for rank in range(world):
            indices = list(T4DistributedEvalSampler(data, world_size=world, rank=rank))
            assert indices == list(range(indices[0], indices[0] + len(indices)))

    def test_it_is_a_distributed_sampler_so_lightning_does_not_wrap_it(self):
        # Wrapping would shard an already-sharded sampler and silently shrink
        # the validation set.
        assert issubclass(T4DistributedEvalSampler, torch.utils.data.DistributedSampler)

    @pytest.mark.parametrize("bad", [{"world_size": 0}, {"rank": -1}, {"rank": 4}])
    def test_bad_topology_is_refused(self, bad):
        kwargs = {"world_size": 4, "rank": 0, **bad}
        with pytest.raises(ValueError):
            T4DistributedEvalSampler(_dataset(), **kwargs)


class TestTrainingShardingKeepsLocality:
    def test_every_rank_gets_the_same_count(self, world=3):
        data = _dataset()
        lengths = {
            len(list(T4SceneDistributedSampler(data, world_size=world, rank=r)))
            for r in range(world)
        }
        assert len(lengths) == 1

    def test_whole_scene_mode_keeps_a_rank_inside_few_scenes(self):
        data = _dataset(scenes=4, per_scene=8)
        sampler = T4SceneDistributedSampler(data, world_size=1, rank=0, shuffle=False)
        scenes = [data.rows[i][0] for i in sampler]
        # Unshuffled whole-scene mode: each scene's rows are contiguous.
        starts = [i for i, s in enumerate(scenes) if i == 0 or scenes[i - 1] != s]
        assert len(starts) == 4

    def test_run_layout_hands_a_rank_consecutive_rows(self):
        data = _dataset(scenes=4, per_scene=8)
        sampler = T4SceneDistributedSampler(
            data, world_size=2, rank=0, shuffle=False, block_rows=4, run_layout=True
        )
        indices = list(sampler)
        # Runs of block_rows consecutive data-list rows, which is what lets a
        # temporal runner deduplicate shared sweeps.
        assert any(indices[i + 1] == indices[i] + 1 for i in range(len(indices) - 1))

    @staticmethod
    def _rank_rows(data, world, block_rows=1, **kwargs):
        """Collect every rank's sampler output for the same epoch."""
        return [
            list(
                T4SceneDistributedSampler(
                    data,
                    world_size=world,
                    rank=r,
                    seed=3,
                    block_rows=block_rows,
                    run_layout=True,
                    **kwargs,
                )
            )
            for r in range(world)
        ]

    @staticmethod
    def _step_rows(ranks, per_step):
        """Collect each complete optimizer step's rows across all ranks."""
        return [
            sorted(i for queue in ranks for i in queue[s * per_step : (s + 1) * per_step])
            for s in range(len(ranks[0]) // per_step)
        ]

    def test_block_ranks_makes_a_step_independent_of_the_world(self):
        # 2 ranks x 2 accumulated batches and 4 ranks x 1 train on the same rows per step
        # when a block spans 2 ranks; by default the 4-rank blocks are twice as long.
        data = _dataset(scenes=16, per_scene=12)
        two = self._step_rows(self._rank_rows(data, world=2), per_step=6)
        assert self._step_rows(self._rank_rows(data, world=4, block_ranks=2), per_step=3) == two
        assert self._step_rows(self._rank_rows(data, world=4), per_step=3) != two
        assert self._step_rows(self._rank_rows(data, world=2, block_ranks=2), per_step=6) == two

    @pytest.mark.parametrize(("block_rows", "batch"), [(1, 3), (2, 4)])
    def test_block_ranks_keeps_step_rows_and_full_blocks_with_scene_tails(self, block_rows, batch):
        data = _dataset(scenes=16, per_scene=13)
        two = self._rank_rows(data, world=2, block_rows=block_rows, block_ranks=2)
        four = self._rank_rows(data, world=4, block_rows=block_rows, block_ranks=2)

        assert self._step_rows(four, per_step=batch) == self._step_rows(two, per_step=2 * batch)
        assert all(len(rows) == len(data) // 4 for rows in four)
        assert sorted(i for rows in four for i in rows) == list(range(len(data)))
        group_by_row = {row: rank // 2 for rank, rows in enumerate(four) for row in rows}
        block_size = 2 * block_rows
        for scene in range(0, len(data), 13):
            for start in range(scene, scene + 13 - block_size + 1, block_size):
                assert len({group_by_row[row] for row in range(start, start + block_size)}) == 1

    @pytest.mark.parametrize("drop_last", [False, True])
    def test_block_ranks_keeps_padding_and_drop_last(self, drop_last):
        data = _dataset(scenes=3, per_scene=5)
        ranks = self._rank_rows(data, world=4, block_rows=2, block_ranks=2, drop_last=drop_last)
        expected_per_rank = 3 if drop_last else 4
        assert all(len(rows) == expected_per_rank for rows in ranks)
        assert len({row for rows in ranks for row in rows}) == min(len(data), 4 * expected_per_rank)

    @pytest.mark.parametrize(
        ("kwargs", "match"),
        [
            ({"block_ranks": 3}, "does not divide"),
            ({"block_ranks": 0}, "at least 1"),
            ({"block_ranks": True}, "must be an integer"),
            ({"block_ranks": 2, "run_layout": False}, "requires run_layout"),
        ],
    )
    def test_bad_block_ranks_are_refused(self, kwargs, match):
        args = {"world_size": 4, "rank": 0, "block_rows": 1, "run_layout": True, **kwargs}
        with pytest.raises(ValueError, match=match):
            T4SceneDistributedSampler(_dataset(), **args)

    def test_run_layout_requires_blocks(self):
        with pytest.raises(ValueError, match="run_layout requires block_rows"):
            T4SceneDistributedSampler(_dataset(), world_size=1, rank=0, run_layout=True)

    @pytest.mark.parametrize("bad", [-1, True, 1.5])
    def test_block_rows_must_be_a_non_negative_int(self, bad):
        with pytest.raises(ValueError, match="block_rows"):
            T4SceneDistributedSampler(_dataset(), world_size=1, rank=0, block_rows=bad)


class TestRepeatsAndResume:
    def test_a_scene_that_comes_back_is_one_group_not_two(self):
        data = _Rows([("a", 1), ("a", 2), ("b", 1), ("a", 3)])
        sampler = T4SceneDistributedSampler(data, world_size=1, rank=0, shuffle=False)
        assert sampler._scene_rows == ([0, 1, 3], [2])

    def test_a_dataset_without_scene_groups_is_refused(self):
        with pytest.raises(TypeError, match="scene_groups"):
            T4SceneDistributedSampler(object(), world_size=1, rank=0)  # type: ignore[arg-type]

    @pytest.mark.parametrize("groups", [([0, 1], [2]), ([0, 1, 2], [2]), ([0, 1, 2], [4])])
    def test_scene_groups_must_hold_every_row_once(self, groups):
        data = _dataset(scenes=2, per_scene=2)
        data.scene_groups = lambda: groups
        with pytest.raises(ValueError, match="each of the dataset's 4 rows exactly once"):
            T4SceneDistributedSampler(data, world_size=1, rank=0)

    @pytest.mark.parametrize("bad", [0, -1, 1.5])
    def test_a_repeat_count_must_be_a_whole_number_of_at_least_one(self, bad):
        data = _dataset(scenes=1, per_scene=2)
        with pytest.raises(ValueError, match="whole numbers of at least 1"):
            T4SceneDistributedSampler(data, world_size=1, rank=0, repeats=[bad, 1])

    def test_repeats_visit_a_row_that_many_times_after_its_scene(self):
        data = _dataset(scenes=2, per_scene=2)
        sampler = T4SceneDistributedSampler(
            data, world_size=1, rank=0, shuffle=False, repeats=[1, 3, 1, 1]
        )
        assert list(sampler) == [0, 1, 1, 1, 2, 3]
        assert len(sampler) == 6

    def test_repeat_count_must_match_the_dataset(self):
        with pytest.raises(ValueError, match="repeat counts"):
            T4SceneDistributedSampler(_dataset(), world_size=1, rank=0, repeats=[1])

    def test_resume_skips_what_the_epoch_already_trained_once(self):
        sampler = T4SceneDistributedSampler(_dataset(), world_size=1, rank=0, shuffle=True)
        sampler.set_epoch(2)
        full = list(sampler)
        sampler.resume_at(2, 5)
        assert list(sampler) == full[5:]
        assert list(sampler) == full
