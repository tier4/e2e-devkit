"""The plan viz callback draws a spread of a model's validation plans over their Scenes."""

from __future__ import annotations

from itertools import pairwise
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("pytorch_lightning", reason="install e2e-devkit[training]")
pytestmark = pytest.mark.training

from t4scene import PlanningOutput, PlanningOutputMetadata, PlanningOutputs  # noqa: E402

from e2e_devkit.data.t4.datalists import load_data_list  # noqa: E402
from e2e_devkit.data.t4.plan_files import batch_plans  # noqa: E402
from e2e_devkit.data.t4.source import SceneSource  # noqa: E402
from e2e_devkit.training import plan_viz  # noqa: E402
from e2e_devkit.training.loggers import send_images  # noqa: E402
from e2e_devkit.training.plan_viz import (  # noqa: E402
    PlanVizCallback,
    _viz_target_batches_for_rank,
    select_viz_samples,
    viz_target_batches,
)
from tests.fixtures.datalist import identified  # noqa: E402
from tests.fixtures.scene import make_scene, window_manifest  # noqa: E402


class _MediaLogger:
    """A logger whose ``log_image`` takes no step, like a minimal consumer's."""

    def __init__(self):
        self.calls = []

    def log_image(self, **kwargs):
        self.calls.append(kwargs)


class _SteppedMediaLogger(_MediaLogger):
    """Lightning's own signature: ``step`` is declared before ``**kwargs``."""

    def log_image(self, key, images, step=None, **kwargs):
        self.calls.append({"key": key, "images": images, "step": step, **kwargs})


def _trainer(**overrides):
    defaults = {
        "is_global_zero": True,
        "sanity_checking": False,
        "current_epoch": 0,
        "global_step": 1234,
        "num_val_batches": [428],
        "loggers": [_MediaLogger()],
        "fit_loop": SimpleNamespace(epoch_loop=SimpleNamespace(_batches_that_stepped=999)),
    }
    defaults.update(overrides)
    return SimpleNamespace(**defaults)


class _Run:
    """Two recordings of a data list, and the plans a model made for their windows."""

    def __init__(self, tmp_path):
        self.recordings = [
            make_scene(tmp_path, name=name).relative_to(tmp_path).as_posix()
            for name in ("scene-000", "scene-001")
        ]
        rows = [(recording, 30) for recording in self.recordings]
        self.data_list = identified(tmp_path, rows, manifest=window_manifest(31, 80)).write(
            tmp_path / "list.json"
        )
        self.rows = rows

    def plans(self, offset=0.0):
        """Plans for every row: driving straight at 5 m/s, ``offset`` m to the left."""
        with SceneSource(load_data_list(self.data_list), verify_scenes=False) as source:
            windows = [source.window(*row) for row in self.rows]
        anchors = [(w.scene_metadata.scene_id, w.timestamps_ns[w.current_index]) for w in windows]
        poses = np.zeros((len(windows), 40, 3), dtype=np.float32)
        poses[..., 0] = 0.5 * np.arange(1, 41)
        poses[..., 1] = offset
        return batch_plans(anchors, poses, interval_s=0.1)


def _sample(scene_id, distance=20.0, lateral=0.0):
    xy = np.column_stack([np.linspace(0, distance, 40), np.linspace(0, lateral, 40)])
    return {"scene_id": scene_id, "gt_xy": xy, "pred_xy": xy.copy()}


class TestSpread:
    """Which plans get drawn is the callback's decision, and it must spread.

    Taking the first ``n`` rows of batch 0 would draw consecutive windows of ONE scene under
    every locality-preserving sampler here: the same road a second apart, every epoch, for
    the whole run. These tests pin the spread, not the pixels.
    """

    def test_targets_span_the_whole_shard_endpoints_included(self):
        targets = viz_target_batches(4, 428)
        assert targets == (0, 142, 285, 427)
        gaps = [b - a for a, b in pairwise(targets)]
        assert max(gaps) - min(gaps) <= 1, gaps

    def test_degenerate_and_unknown_lengths_are_safe(self):
        assert viz_target_batches(0, 428) == ()
        assert viz_target_batches(4, 3) == (0, 1, 2)  # fewer batches than samples
        assert viz_target_batches(4, 0) == (0, 1, 2, 3)  # unknown length -> first n
        assert viz_target_batches(1, 54) == (27,)  # one sample -> mid-shard, not 0
        assert viz_target_batches(4, 1) == (0,)

    def test_callback_chooses_the_batches_it_keeps_a_plan_from(self, tmp_path):
        callback = PlanVizCallback(tmp_path / "list.json", n_samples=4, candidate_multiplier=1)
        callback.on_validation_epoch_start(_trainer(), None)
        assert callback._targets == frozenset({0, 142, 285, 427})

        plans = _Run(tmp_path).plans()
        for batch_idx in (0, 1, 285):
            callback.on_validation_batch_end(None, None, {"ego_plans": plans}, None, batch_idx)
        # One plan per targeted batch; the neighbour of a target is not one.
        assert len(callback._kept) == 2
        assert callback._kept[0] is callback._kept[1] is min(plans, key=plan_viz._stable)

    def test_contiguous_rank_targets_cover_the_complete_validation_list(self):
        counts = (221,) * 8
        local_targets = [
            _viz_target_batches_for_rank(4, counts, rank) for rank in range(len(counts))
        ]
        global_targets = [
            rank * counts[0] + local
            for rank, targets in enumerate(local_targets)
            for local in targets
        ]

        assert global_targets == list(viz_target_batches(4, sum(counts)))
        assert local_targets == [(0,), (), (147,), (), (), (73,), (), (220,)]

    def test_contiguous_rank_targets_handle_unequal_last_shards(self):
        counts = (3, 5, 2)
        local_targets = [
            _viz_target_batches_for_rank(5, counts, rank) for rank in range(len(counts))
        ]
        global_targets = [
            sum(counts[:rank]) + local
            for rank, targets in enumerate(local_targets)
            for local in targets
        ]

        assert global_targets == list(viz_target_batches(5, sum(counts)))

    def test_unknown_length_targets_are_shared_across_ranks(self):
        counts = (0,) * 8
        local_targets = [
            _viz_target_batches_for_rank(4, counts, rank) for rank in range(len(counts))
        ]

        assert local_targets == [(0,), (), (0,), (), (), (0,), (), (0,)]

    def test_unknown_batch_count_still_spreads_over_batches(self, tmp_path):
        """An ``inf`` count is Lightning's "no length"; it must not become one batch."""
        callback = PlanVizCallback(tmp_path / "list.json", n_samples=4, candidate_multiplier=1)
        callback.on_validation_epoch_start(_trainer(num_val_batches=[float("inf")]), None)

        assert callback._targets == frozenset({0, 1, 2, 3})

    def test_default_callback_keeps_a_bounded_candidate_pool(self, tmp_path):
        callback = PlanVizCallback(tmp_path / "list.json", n_samples=4)
        callback.on_validation_epoch_start(_trainer(), None)
        assert len(callback._targets) == 32
        assert (min(callback._targets), max(callback._targets)) == (0, 427)

    def test_nothing_is_kept_during_sanity_check_or_without_a_sink(self, tmp_path):
        callback = PlanVizCallback(tmp_path / "list.json", n_samples=4, candidate_multiplier=1)
        for trainer in (_trainer(sanity_checking=True), _trainer(loggers=[])):
            callback.on_validation_epoch_start(trainer, None)
            assert callback._targets == frozenset()
        # A PNG directory is a sink of its own.
        callback = PlanVizCallback(tmp_path / "list.json", output_dir=tmp_path / "png")
        callback.on_validation_epoch_start(_trainer(loggers=[]), None)
        assert callback._targets

    def test_rank_zero_gathers_the_plans_kept_on_every_rank(self, tmp_path, monkeypatch):
        run = _Run(tmp_path)
        local, remote = run.plans()
        gathered = []

        class _FakeDistributed:
            def get_world_size(self):
                return 2

            def get_rank(self):
                return 0

            def all_gather_object(self, output, value):
                gathered.append(value)
                output[:] = [value, value] if isinstance(value, (bool, int)) else [value, [remote]]

        monkeypatch.setattr(plan_viz, "_distributed_backend", lambda: _FakeDistributed())
        logger = _MediaLogger()
        trainer = _trainer(loggers=[logger])
        callback = PlanVizCallback(
            run.data_list, n_samples=2, candidate_multiplier=1, min_travel_m=0.1
        )

        callback.on_validation_epoch_start(trainer, None)
        assert callback._targets == frozenset({0})
        callback.on_validation_batch_end(trainer, None, {"ego_plans": [local]}, None, 0)
        callback.on_validation_epoch_end(trainer, None)

        assert len(gathered) == 3  # counts, logger decision, then the plans
        recordings = {c.split(" | ")[1].split(" @ ")[0] for c in logger.calls[0]["caption"]}
        assert recordings == set(run.recordings)


class TestDrawing:
    def _draw(self, run, tmp_path, *, logger=None, **kwargs):
        logger = logger or _MediaLogger()
        trainer = _trainer(loggers=[logger], current_epoch=7, num_val_batches=[1])
        callback = PlanVizCallback(
            run.data_list,
            n_samples=2,
            candidate_multiplier=1,
            max_failures=1,
            min_travel_m=0.1,
            **kwargs,
        )
        callback.on_validation_epoch_start(trainer, None)
        callback.on_validation_batch_end(trainer, None, {"ego_plans": run.plans()[:1]}, None, 0)
        callback.on_validation_epoch_end(trainer, None)
        return callback, logger

    def test_a_plan_is_drawn_over_its_scene_window_and_named_by_its_recording(self, tmp_path):
        run = _Run(tmp_path)
        _, logger = self._draw(run, tmp_path, output_dir=tmp_path / "png")

        (call,) = logger.calls
        assert call["key"] == "val/bev_trajectory"
        (image,) = call["images"]
        assert image.ndim == 3 and image.shape[-1] == 3 and image.dtype == np.uint8
        (caption,) = call["caption"]
        assert caption.startswith(
            f"ep7 | {run.recordings[0]} @ 30 | straight | travel 20.0m | ADE 0.00m"
        )
        (png,) = (tmp_path / "png").glob("*.png")
        assert png.name.startswith("epoch007_")

    def test_a_logger_without_a_step_parameter_is_not_given_one(self, tmp_path):
        for logger, expected in ((_SteppedMediaLogger(), 999), (_MediaLogger(), None)):
            self._draw(_Run(tmp_path / str(expected)), tmp_path, logger=logger)
            # Lightning stamps its scalars with ``_batches_that_stepped``; the
            # pictures must land on that same axis or the panels cannot be read
            # against each other.
            assert logger.calls[0].get("step") == expected

    def test_a_plan_off_its_data_list_disables_the_callback_without_raising(self, tmp_path, caplog):
        run = _Run(tmp_path)
        plan = PlanningOutputs(
            PlanningOutputMetadata("not/in/the/list@30@0123456789ab"), run.plans()[0].outputs
        )
        trainer = _trainer(num_val_batches=[1])
        callback = PlanVizCallback(run.data_list, n_samples=1, max_failures=1)
        callback.on_validation_epoch_start(trainer, None)
        callback.on_validation_batch_end(trainer, None, {"ego_plans": [plan]}, None, 0)
        callback.on_validation_epoch_end(trainer, None)

        assert callback._disabled
        assert "PlanVizCallback failed" in caplog.text

    def test_a_plan_is_matched_to_its_window_by_version_and_decision_time(self, tmp_path):
        run = _Run(tmp_path)
        (batch, _) = run.plans()
        callback = PlanVizCallback(run.data_list)
        (sample,) = callback._samples([batch])
        assert sample["scene_id"] == batch.meta.scene_id

        (plan,) = batch.outputs
        other_build = PlanningOutputs(
            PlanningOutputMetadata(batch.meta.scene_id[:-12] + "0" * 12), batch.outputs
        )
        other_time = PlanningOutputs(
            batch.meta,
            [PlanningOutput(plan.timestamp_ns + 1, plan.interval_ns, plan.poses)],
        )
        for stale in (other_build, other_time):
            with pytest.raises(ValueError, match="not for the window"):
                callback._samples([stale])

    def test_outputs_without_plans_are_reported_once_and_draw_nothing(self, tmp_path, caplog):
        logger = _MediaLogger()
        trainer = _trainer(loggers=[logger], num_val_batches=[2])
        callback = PlanVizCallback(tmp_path / "list.json", n_samples=2, candidate_multiplier=1)
        callback.on_validation_epoch_start(trainer, None)
        for batch_idx in (0, 1):
            callback.on_validation_batch_end(trainer, None, {"loss": 1.0}, None, batch_idx)
        callback.on_validation_epoch_end(trainer, None)

        assert logger.calls == []
        assert caplog.text.count("returned no 'ego_plans'") == 1

    def test_non_zero_ranks_keep_plans_but_never_log(self, tmp_path):
        run = _Run(tmp_path)
        logger = _MediaLogger()
        trainer = _trainer(loggers=[logger], is_global_zero=False, num_val_batches=[1])
        callback = PlanVizCallback(run.data_list, n_samples=1, candidate_multiplier=1)
        callback.on_validation_epoch_start(trainer, None)
        callback.on_validation_batch_end(trainer, None, {"ego_plans": run.plans()}, None, 0)
        assert callback._kept
        callback.on_validation_epoch_end(trainer, None)
        assert logger.calls == [] and callback._kept == []


def test_moving_selection_is_diverse_stable_and_independent_of_prediction_error():
    candidates = [
        _sample("parked@42@0123456789ab", distance=0),
        _sample("straight@42@0123456789ab"),
        _sample("left@42@0123456789ab", lateral=12),
        _sample("right@42@0123456789ab", lateral=-12),
        _sample("left@43@0123456789ab", lateral=13),
    ]
    selected = select_viz_samples(candidates, 4)
    assert {item["scene_id"].split("@")[0] for item in selected} == {"straight", "left", "right"}
    assert {item["maneuver"] for item in selected} == {"straight", "left", "right"}
    for item in candidates:
        item["pred_xy"][:] = 1000
    assert [s["scene_id"] for s in select_viz_samples(list(reversed(candidates)), 4)] == [
        s["scene_id"] for s in selected
    ]
    assert select_viz_samples([candidates[0]], 4) == []
    assert select_viz_samples(candidates, 0) == []


def test_recordings_deduplicate_scenes():
    samples = [
        _sample(scene_id, distance=10.0)
        for scene_id in (
            "db/scene@10@0123456789ab",
            "db/scene@20@0123456789ab",
            "db/other@10@0123456789ab",
        )
    ]
    selected = select_viz_samples(samples, 3)
    assert len(selected) == 2
    assert {s["scene_id"].split("@")[0] for s in selected} == {"db/scene", "db/other"}
    assert selected == select_viz_samples(list(reversed(samples)), 3)


def test_a_tensorboard_shaped_logger_gets_one_stable_tag_per_image():
    calls = []

    def add_image(tag, _image, global_step=None, dataformats=None):
        del dataformats
        calls.append((tag, global_step))

    logger = SimpleNamespace(experiment=SimpleNamespace(add_image=add_image))
    image = np.zeros((4, 4, 3), np.uint8)
    for epoch in (3, 4):
        send_images(_trainer(), logger, "val/x", [("db/scene_a", f"ep{epoch} db/scene_a", image)])

    # The tag is the name, not the caption: a per-epoch caption in the tag would
    # mint a new TensorBoard series every epoch instead of a comparable one.
    assert calls == [("val/x/db/scene_a", 999)] * 2
