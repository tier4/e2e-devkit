"""The run encoding: what it must preserve, not just what it saves.

A data list was a cross product written out in full -- one row per window, the
scene path repeated once per centre, so most of the file repeated a
few distinct paths.  Version 2 stores the scene table and the centre runs instead.

The saving is the easy part and is not what these tests are for.  Two things
must survive it exactly, and neither fails loudly if it does not:

* ``fingerprint(list(rows))`` is the evaluation ``data_digest``.  A row that
  round-trips to an equal-but-differently-typed value silently reprints every
  score under a new digest.
* ``T4SceneLocalitySampler`` derives its permutation from row order and scene
  first-appearance order.  Re-ordering rows during encoding would keep the list
  correct and make the same seed mean a different training run.
"""

from __future__ import annotations

import json

import numpy as np
import pytest

from e2e_devkit.data.t4.constants import ANCHOR_LIST_FORMAT
from e2e_devkit.data.t4.datalists import list_snapshot, load_data_list
from e2e_devkit.data.t4.runs import RowView, encode_runs, expand_runs
from tests.fixtures.datalist import identified
from tests.fixtures.scene import window_manifest

SCENE_A = "fleet/vehicle-a/2025-12-24/scene-a"
SCENE_B = "fleet/vehicle-b/2025-12-24/scene-b"


def roundtrip(rows):
    """:return: ``rows`` after an encode/expand cycle, as a list of tuples."""
    scenes, runs = encode_runs(rows)
    scene_idx, centre = expand_runs(runs)
    return list(RowView(scenes, scene_idx, centre))


class TestTheEncodingPreservesOrder:
    """Order is load-bearing: the sampler's permutation is derived from it."""

    def test_a_contiguous_scene_becomes_one_run(self):
        rows = [(SCENE_A, c) for c in range(30, 500)]
        scenes, runs = encode_runs(rows)
        assert scenes == [SCENE_A]
        assert runs == [[0, 30, 500, 1]]
        assert roundtrip(rows) == rows

    def test_a_strided_scene_keeps_its_step(self):
        rows = [(SCENE_A, c) for c in range(30, 500, 5)]
        _, runs = encode_runs(rows)
        assert runs == [[0, 30, 500, 5]], "stride-5 centres are one run, not ninety-four"
        assert roundtrip(rows) == rows

    def test_a_gap_breaks_the_run_rather_than_being_smoothed_over(self):
        rows = [(SCENE_A, 0), (SCENE_A, 1), (SCENE_A, 9), (SCENE_A, 10)]
        _, runs = encode_runs(rows)
        assert len(runs) == 2
        assert roundtrip(rows) == rows

    def test_a_scene_that_reappears_opens_a_new_run(self):
        # Joining it to its earlier run would reorder the rows, and the sampler
        # would then draw a different permutation from the same seed.
        rows = [(SCENE_A, 0), (SCENE_B, 0), (SCENE_A, 1)]
        scenes, runs = encode_runs(rows)
        assert scenes == [SCENE_A, SCENE_B]
        assert [run[0] for run in runs] == [0, 1, 0]
        assert roundtrip(rows) == rows

    def test_descending_centres_are_not_a_run(self):
        rows = [(SCENE_A, 9), (SCENE_A, 4), (SCENE_A, 1)]
        assert roundtrip(rows) == rows

    def test_duplicate_rows_survive(self):
        # A list is allowed to hold them; it must read back as it was written.
        rows = [(SCENE_A, 7), (SCENE_A, 7), (SCENE_A, 7)]
        assert roundtrip(rows) == rows

    def test_a_single_row_scene_round_trips(self):
        assert roundtrip([(SCENE_A, 42)]) == [(SCENE_A, 42)]

    def test_the_encoding_never_sorts(self):
        rows = [(SCENE_B, 5), (SCENE_A, 3), (SCENE_B, 6), (SCENE_A, 1)]
        assert roundtrip(rows) == rows
        assert encode_runs(rows)[0] == [SCENE_B, SCENE_A], "first-appearance order, not sorted"

    def test_empty(self):
        assert roundtrip([]) == []


class TestTheRowViewBehavesLikeTheListItReplaces:
    def rows(self):
        return [(SCENE_A, c) for c in range(10)] + [(SCENE_B, c) for c in range(5)]

    def view(self):
        scenes, runs = encode_runs(self.rows())
        return RowView(scenes, *expand_runs(runs))

    def test_length_indexing_and_iteration(self):
        view, rows = self.view(), self.rows()
        assert len(view) == len(rows)
        assert view[0] == rows[0] and view[7] == rows[7]
        assert list(view) == rows

    def test_negative_indexing(self):
        assert self.view()[-1] == self.rows()[-1]

    def test_slicing(self):
        # prediction_scoring shards a list with rows[start:end].
        view, rows = self.view(), self.rows()
        assert view[3:9] == rows[3:9]
        assert view[:] == rows

    def test_equality_against_a_plain_list(self):
        assert self.view() == self.rows()
        assert self.view() != self.rows()[:-1]

    def test_centres_are_python_ints_not_numpy_scalars(self):
        # The evaluation digest serialises rows through
        # json.dumps(..., default=str); np.int32 would land as "0", not 0, and
        # quietly reprint every score under a new digest.
        scene, centre = self.view()[0]
        assert type(centre) is int, f"centre is {type(centre)!r}"
        assert type(scene) is str
        assert json.dumps(list(self.view())) == json.dumps(self.rows())

    def test_scene_dirs_comes_from_the_table_not_a_row_scan(self):
        assert self.view().scene_dirs == [SCENE_A, SCENE_B]


class TestOnDisk:
    def test_duplicate_rows_are_rejected_when_reading(self, tmp_path):
        rows = [(SCENE_A, 7), (SCENE_B, 3), (SCENE_A, 7)]
        out = identified(root=tmp_path, rows=rows).write(tmp_path / "duplicates.json")

        with pytest.raises(ValueError, match=r"repeat a \(scene, centre\) address"):
            load_data_list(out)

    def test_a_written_list_reloads_identically(self, tmp_path):
        rows = [(SCENE_A, c) for c in range(30, 200)] + [(SCENE_B, c) for c in range(30, 90, 5)]
        out = identified(root=tmp_path, rows=rows).write(tmp_path / "list.json")
        loaded = load_data_list(out)
        assert list(loaded.rows) == rows
        assert loaded.scene_dirs == [SCENE_A, SCENE_B]

    def test_the_header_comes_before_the_build_statistics(self, tmp_path):
        """``head`` must answer "what is this, and who wrote it".

        The stamps are added last, and ``dict.update`` appends keys it has not
        seen, so insertion order put ``format`` and ``provenance`` *after* the
        gate statistics -- and ``scenes_with_errors`` alone runs to thousands
        of entries on a real build.
        """
        out = identified(
            root=tmp_path,
            rows=[(SCENE_A, c) for c in range(30, 500)],
            manifest={
                "scenes_with_errors": [f"scene-{i}" for i in range(1859)],
                "glob": "fleet/*/*/*",
            },
        ).write(tmp_path / "l.json", tool="t4e2e datalist")

        keys = list(json.loads(out.read_text(encoding="utf-8")))
        assert keys[:6] == ["format", "dataset_index", "sha256", "n_scenes", "n_rows", "provenance"]
        # The two bulk blocks go last, whatever else the manifest carries.
        assert keys[-2:] == ["scenes", "runs"]
        assert keys.index("scenes_with_errors") > keys.index("provenance")
        head = out.read_text(encoding="utf-8").splitlines()[:20]
        assert any("t4e2e datalist" in line for line in head), "head -20 must name the writer"

    @pytest.mark.parametrize(
        "run, message",
        [
            ([0, 5, 5, 1], "invalid data-list run"),  # empty
            ([0, 5, 9, 0], "invalid data-list run"),  # zero step
            ([0, 9, 5, 1], "invalid data-list run"),  # descending
            ([3, 0, 5, 1], "outside the scene table"),
            ([0, 0, 5], "invalid data-list run"),
        ],
    )
    def test_a_malformed_run_is_refused(self, tmp_path, run, message):
        bad = tmp_path / "bad.json"
        bad.write_text(
            json.dumps(
                {
                    "format": ANCHOR_LIST_FORMAT,
                    "version": 2,
                    "root": str(tmp_path),
                    "scenes": [SCENE_A],
                    "runs": [run],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match=message):
            load_data_list(bad)

    def test_an_unsafe_scene_path_is_still_refused(self, tmp_path):
        bad = tmp_path / "bad.json"
        bad.write_text(
            json.dumps(
                {
                    "format": ANCHOR_LIST_FORMAT,
                    "version": 2,
                    "root": str(tmp_path),
                    "scenes": ["../../etc/passwd"],
                    "runs": [[0, 0, 1, 1]],
                }
            ),
            encoding="utf-8",
        )
        with pytest.raises(ValueError, match="must be relative and stay below root"):
            load_data_list(bad)

    def test_the_scene_table_does_not_leak_into_the_manifest(self, tmp_path):
        out = identified(root=tmp_path, rows=[(SCENE_A, 1)]).write(tmp_path / "l.json")
        manifest = load_data_list(out).manifest
        assert "scenes" not in manifest and "runs" not in manifest and "rows" not in manifest

    def test_a_filtered_list_rewrites_correctly(self, tmp_path):
        # Filtering produces a plain list of rows, which the writer must be able
        # to re-encode without help from the view it came from.
        rows = [(SCENE_A, c) for c in range(20)] + [(SCENE_B, c) for c in range(20)]
        source = identified(root=tmp_path, rows=rows).write(tmp_path / "all.json")
        narrowed = load_data_list(source).filtered(scene_dirs=[SCENE_B])
        out = narrowed.write(tmp_path / "some.json")
        assert list(load_data_list(out).rows) == [(SCENE_B, c) for c in range(20)]


class TestTheGuaranteesNothingElseChecks:
    """The digest and the sampler permutation, pinned across the encoding."""

    def rows(self):
        return [(SCENE_A, c) for c in range(30, 400)] + [(SCENE_B, c) for c in range(30, 300, 5)]

    def test_the_evaluation_digest_is_unchanged_by_the_encoding(self, tmp_path):
        from e2e_devkit.common.artifact_io import fingerprint

        rows = self.rows()
        out = identified(root=tmp_path, rows=rows).write(tmp_path / "l.json")
        assert fingerprint(list(load_data_list(out).rows)) == fingerprint(list(rows))


class TestCenterStrideIsATrainingSideChoice:
    """One stride-1 list serves every stride, so no file per stride.

    A list is the reference for which windows *exist*; which of them a run
    trains on belongs to the run.  Shipping ``-s1`` and ``-s5`` stored the same
    scenes twice to express one integer, and the thinning is a
    multiplication over runs -- it needs no file and no rebuild.
    """

    def built_at(self, tmp_path, stride, name="l.json"):
        """A list whose centres are spaced ``stride`` apart, as the builder writes it."""
        rows = [(SCENE_A, c) for c in range(30, 500, stride)]
        rows += [(SCENE_B, c) for c in range(30, 320, stride)]
        return load_data_list(
            identified(root=tmp_path, rows=rows, manifest=window_manifest(31, 80)).write(
                tmp_path / name
            )
        )

    def test_thinning_a_stride_1_list_equals_building_at_that_stride(self, tmp_path):
        for stride in (2, 3, 5, 10):
            thinned = self.built_at(tmp_path, 1, "one.json").with_center_stride(stride)
            built = self.built_at(tmp_path, stride, f"n{stride}.json")
            assert list(thinned.rows) == list(built.rows), f"stride {stride} diverged"
            assert thinned.scene_table_and_runs()[1] == built.scene_table_and_runs()[1]

    def test_the_digest_matches_the_built_list(self, tmp_path):
        from e2e_devkit.common.artifact_io import fingerprint

        thinned = self.built_at(tmp_path, 1, "one.json").with_center_stride(5)
        built = self.built_at(tmp_path, 5, "five.json")
        assert fingerprint(list(thinned.rows)) == fingerprint(list(built.rows))

    def test_the_stride_is_absolute_not_a_factor(self, tmp_path):
        # Asking a stride-5 list for stride 5 must mean "centres 5 apart", which
        # it already is -- not "thin by 5 again" down to 25.
        five = self.built_at(tmp_path, 5, "five.json")
        assert list(five.with_center_stride(5).rows) == list(five.rows)

    def test_it_composes_to_the_same_answer_from_either_list(self, tmp_path):
        one = self.built_at(tmp_path, 1, "one.json")
        five = self.built_at(tmp_path, 5, "five.json")
        assert list(five.with_center_stride(10).rows) == list(one.with_center_stride(10).rows)

    def test_runs_off_the_history_grid_are_refused_not_dropped(self, tmp_path):
        # A list that records no build stride, with one scene's centres 2 rows off the
        # grid the stride anchors on: thinning would keep none of them, and the
        # scene would vanish from the list without a word.
        rows = [(SCENE_A, c) for c in range(32, 132, 5)]
        rows += [(SCENE_B, c) for c in range(30, 130, 5)]
        listing = load_data_list(
            identified(root=tmp_path, rows=rows, manifest=window_manifest(31, 80)).write(
                tmp_path / "off.json"
            )
        )
        with pytest.raises(ValueError, match="center grid does not match"):
            listing.with_center_stride(10)

    def test_a_singleton_s_encoded_step_is_not_a_grid(self):
        # [0, 35, 45, 10] holds one centre, 35, on the stride-5 grid from the history
        # origin 30; its step 10 says how it was encoded, not how far apart centres are.
        from e2e_devkit.data.t4.datalists import AnchorDataList

        runs = [[0, 35, 45, 10], [1, 30, 130, 5]]
        rows = RowView(["a", "b"], *expand_runs(runs), runs=runs)
        temporal = {"history_seconds": 3.0, "future_seconds": 8.0, "hz": 10}
        listing = AnchorDataList(rows, {"temporal": temporal}, dataset=None)
        assert list(listing.with_center_stride(5).rows) == list(listing.rows)

    def test_a_stride_the_build_dropped_cannot_be_recovered(self, tmp_path):
        # Silently returning stride 5 here would train a run at a stride it did
        # not ask for and report the one it did.
        five = self.built_at(tmp_path, 5, "five.json")
        with pytest.raises(ValueError, match="cannot re-stride to 1"):
            five.with_center_stride(1)
        with pytest.raises(ValueError, match="cannot re-stride to 7"):
            five.with_center_stride(7)

    def test_stride_1_on_a_stride_1_list_is_a_no_op(self, tmp_path):
        one = self.built_at(tmp_path, 1, "one.json")
        assert list(one.with_center_stride(1).rows) == list(one.rows)

    def test_a_bad_stride_is_refused(self, tmp_path):
        source = self.built_at(tmp_path, 1)
        for stride in (0, True, 2.5):
            with pytest.raises(ValueError, match="center stride must be"):
                source.with_center_stride(stride)

    def test_it_records_what_it_did(self, tmp_path):
        # A run that thins its list must still report what it ran on.
        thinned = self.built_at(tmp_path, 1, "one.json").with_center_stride(5)
        (applied,) = thinned.manifest["runtime_filter"]["center_stride"]["passes"]
        assert applied["center_stride"] == 5
        assert applied["rows_after"] == len(thinned) < applied["rows_before"]

    def test_it_counts_scenes_off_the_table_it_already_has(self, tmp_path):
        # Counting over the output rows is a Python pass over every row, on
        # every dataset construction.  Every run keeps at least its first
        # centre, so the scene table is the answer and is already in hand.
        thinned = self.built_at(tmp_path, 1, "one.json").with_center_stride(5)

        (slot,) = thinned.manifest["runtime_filter"]["center_stride"]["passes"]
        assert slot["scenes_after"] == len(thinned.scene_dirs) == 2
        assert slot["scenes_before"] == 2

    def test_it_survives_a_round_trip_to_disk(self, tmp_path):
        thinned = self.built_at(tmp_path, 1, "one.json").with_center_stride(5)
        out = thinned.write(tmp_path / "thinned.json")
        assert list(load_data_list(out).rows) == list(thinned.rows)
        (reloaded,) = load_data_list(out).manifest["runtime_filter"]["center_stride"]["passes"]
        assert reloaded["center_stride"] == 5

    @pytest.mark.parametrize("max_rows", [None, 1])
    def test_the_identity_is_that_of_the_saved_list(self, tmp_path, max_rows):
        # Thinning and truncating leave runs that `write` would join or shorten.
        rows = [(SCENE_A, c) for c in range(30, 60) if c != 38]
        manifest = window_manifest(31, 80, center_stride=1)
        narrowed = identified(root=tmp_path, rows=rows, manifest=manifest).with_center_stride(8)
        narrowed = narrowed.filtered(max_rows=max_rows)
        saved = load_data_list(narrowed.write(tmp_path / "saved.json"))

        assert list(saved) == list(narrowed)
        assert list_snapshot(saved) == list_snapshot(narrowed)

    def test_a_single_centre_scene_is_not_dropped(self, tmp_path):
        # Its run carries step 1 by convention and must not veto every stride,
        # nor lose its one row to the thinning.
        rows = [(SCENE_A, 30)] + [(SCENE_B, c) for c in range(30, 100)]
        source = load_data_list(
            identified(root=tmp_path, rows=rows, manifest=window_manifest(31, 80)).write(
                tmp_path / "l.json"
            )
        )
        thinned = source.with_center_stride(5)
        assert (SCENE_A, 30) in list(thinned.rows)
        assert thinned.scene_dirs == [SCENE_A, SCENE_B]

    def test_it_works_on_a_plain_row_list_too(self, tmp_path):
        # A filtered list is a plain list of rows, not a view over runs.
        rows = [(SCENE_A, c) for c in range(30, 100)]
        plain = identified(root=tmp_path, rows=rows, manifest=window_manifest(31, 80))
        assert list(plain.with_center_stride(5).rows) == [(SCENE_A, c) for c in range(30, 100, 5)]


class TestExpandRuns:
    def test_it_returns_int32_arrays(self):
        scene_idx, centre = expand_runs([[0, 30, 500, 1]])
        assert scene_idx.dtype == np.int32 and centre.dtype == np.int32
        assert len(centre) == 470

    def test_a_large_list_stays_small_in_memory(self):
        # Rows as list[tuple[str, int]] cost gigabytes and are copied into
        # every forked worker; as arrays they are 48 MB and shared.
        scene_idx, centre = expand_runs([[i, 30, 490, 1] for i in range(13_000)])
        assert len(centre) == 13_000 * 460
        assert (scene_idx.nbytes + centre.nbytes) < 60_000_000


# Two build passes over one scene, the second starting inside the first: this is
# the shape that once put 613 repeats into a rebuilt list.
OVERLAPPING = [(SCENE_A, c) for c in range(10, 16, 2)] + [(SCENE_A, c) for c in range(12, 18, 2)]


class TestARepeatedAddressIsRefused:
    """A window is addressed by ``(scene, centre)``.

    A scoring consumer merges one prediction per address, so across DDP ranks a
    repeated address means two ranks predicting the same key and a merge that
    refuses -- a whole validation epoch scoring nothing, hours after launch and
    looking like a logging fault rather than a data one.
    """

    def test_the_reader_refuses_it(self, tmp_path):
        out = identified(root=tmp_path, rows=OVERLAPPING).write(tmp_path / "l.json")
        with pytest.raises(ValueError, match=r"2 of 6 rows repeat a \(scene, centre\) address"):
            load_data_list(out)

    def test_a_clean_list_is_unaffected(self, tmp_path):
        rows = [(SCENE_A, c) for c in range(30, 90)] + [(SCENE_B, c) for c in range(30, 90, 5)]
        out = identified(root=tmp_path, rows=rows).write(tmp_path / "l.json")
        assert list(load_data_list(out).rows) == rows


class TestAHoleIsNotAStride:
    """A gate that drops centres must not make the list claim a stride.

    Without the build stride, a run takes its step from the first delta it sees,
    so two survivors 112 rows apart encode as one run of step 112.
    ``with_center_stride`` then reads that back as "this list was built at 112"
    and refuses every loader that asks for 5 -- which is how a rebuilt
    a rebuilt validation list took down a training job within a minute. Its
    thinning arithmetic would have been worse than the refusal: it rewrites a
    run's step to the requested stride, so those two centres would have come
    back 5 rows apart with everything between them invented.
    """

    HOLED = [(SCENE_A, 1), (SCENE_A, 113), (SCENE_A, 225), (SCENE_A, 226), (SCENE_A, 227)]

    @staticmethod
    def _built_at(runs):
        """What ``with_center_stride`` reads as the list's build stride."""
        return sorted({int(run[3]) for run in runs if run[2] - run[1] > run[3]})

    def test_without_the_stride_a_hole_reads_back_as_one(self):
        _, runs = encode_runs(self.HOLED)
        assert 112 in self._built_at(runs)

    def test_with_the_stride_every_run_carries_the_real_one(self):
        _, runs = encode_runs(self.HOLED, stride=1)
        assert self._built_at(runs) == [1]

    def test_the_rows_survive_the_split(self):
        """Splitting on holes must not change what the list holds."""
        scenes, runs = encode_runs(self.HOLED, stride=1)
        scene_idx, centre = expand_runs(runs)
        assert [(scenes[i], int(c)) for i, c in zip(scene_idx, centre, strict=True)] == self.HOLED

    def test_a_holed_list_can_still_be_thinned(self, tmp_path):
        rows = [(SCENE_A, c) for c in list(range(40)) + list(range(400, 440))]
        built = identified(
            root=tmp_path, rows=rows, manifest=window_manifest(31, 80, center_stride=1)
        )
        loaded = load_data_list(built.write(tmp_path / "holed.json"))
        thinned = loaded.with_center_stride(5)
        assert all(centre % 5 == 0 for _, centre in thinned.rows)

    def test_a_deliberate_stride_is_still_encoded_as_that_stride(self):
        """``stride`` states what the build asked for, so a list genuinely built
        at 5 keeps 5 -- it does not collapse to a run per centre."""
        _, runs = encode_runs([(SCENE_A, c) for c in range(0, 50, 5)], stride=5)
        assert self._built_at(runs) == [5]


def test_center_grid_can_remove_an_entire_recording(tmp_path):
    rows = [(SCENE_A, 31), (SCENE_B, 30), (SCENE_B, 32), (SCENE_B, 35)]
    source = identified(root=tmp_path, rows=rows, manifest=window_manifest(31, 80, center_stride=1))
    # Store known build spacing so missing centers are holes, not inferred strides.
    source = load_data_list(source.write(tmp_path / "source.json"))
    result = source.with_center_stride(5)
    assert list(result.rows) == [(SCENE_B, 30), (SCENE_B, 35)]
    assert result.scene_dirs == [SCENE_B]
    assert result.manifest["runtime_filter"]["center_stride"]["passes"][-1]["scenes_after"] == 1
    reloaded = load_data_list(result.write(tmp_path / "result.json"))
    assert list(reloaded.with_center_stride(5).rows) == list(result.rows)
    with pytest.raises(ValueError, match="cannot re-stride to 1"):
        reloaded.with_center_stride(1)


def test_existing_offset_grid_is_unchanged_at_its_recorded_stride(tmp_path):
    source = identified(
        root=tmp_path,
        rows=[(SCENE_A, center) for center in (3, 8, 13)],
        manifest=window_manifest(3, 80, center_stride=5),
    )
    for data_list in (source, load_data_list(source.write(tmp_path / "offset.json"))):
        assert data_list.with_center_stride(5) is data_list
        with pytest.raises(ValueError, match="grid does not match"):
            data_list.with_center_stride(10)


@pytest.mark.parametrize(
    "representation", ["plain", "filtered", "lazy_view", "inferred_view", "disk"]
)
def test_sparse_known_stride_does_not_depend_on_row_representation(tmp_path, representation):
    centers = [30, 32, 35]
    source = identified(
        root=tmp_path,
        rows=[(SCENE_A, center) for center in centers],
        manifest=window_manifest(31, 80, center_stride=1),
    )
    if representation == "filtered":
        source = source.filtered(scene_dirs=[SCENE_A])
    elif representation in {"lazy_view", "inferred_view"}:
        source.rows = RowView([SCENE_A], np.zeros(3, dtype=np.int32), np.array(centers))
        if representation == "inferred_view":
            assert source.rows.runs[0][3] == 2
    elif representation == "disk":
        source = load_data_list(source.write(tmp_path / "sparse.json"))
    result = source.with_center_stride(5)
    assert list(result.rows) == [(SCENE_A, 30), (SCENE_A, 35)]


@pytest.mark.parametrize("stop", [36, 40])
def test_restriding_singleton_runs_never_adds_centers(tmp_path, stop):
    runs = [[0, 30, stop, 10]]
    source = identified(
        root=tmp_path,
        rows=RowView([SCENE_A], *expand_runs(runs), runs=runs),
        manifest=window_manifest(31, 80),
    )
    for data_list in (source, load_data_list(source.write(tmp_path / "singleton.json"))):
        assert list(data_list.with_center_stride(5)) == [(SCENE_A, 30)]


def test_sparse_runtime_stride_is_preserved_after_filter_and_save(tmp_path):
    source = identified(
        root=tmp_path,
        rows=[(SCENE_A, center) for center in (30, 36, 38, 42)],
        manifest=window_manifest(31, 80, center_stride=1),
    )
    # After two stride selections, the effective spacing lives in runtime passes.
    narrowed = source.with_center_stride(2).with_center_stride(4).filtered(scene_dirs=[SCENE_A])
    assert [center for _, center in narrowed] == [30, 38, 42]
    saved = load_data_list(narrowed.write(tmp_path / "runtime.json"))
    for current in (narrowed, saved):
        assert list(current.with_center_stride(8)) == [(SCENE_A, 30), (SCENE_A, 38)]
        with pytest.raises(ValueError, match="cannot re-stride to 2"):
            current.with_center_stride(2)
    # The writer keeps the runtime stride (4), rather than the initial build
    # stride (1) or the gap from 30 to 38 (8).
    assert saved.rows.runs[-1][3] == 4


def _written(listing, path):
    document = json.loads(listing.write(path).read_text())
    document.pop("provenance")  # the stamp names the run, not the rows
    return document


@pytest.mark.parametrize(
    ("runs", "stride", "reuses"),
    [
        ([[0, 30, 130, 5], [1, 30, 60, 5]], 5, True),  # as the encoder writes them
        ([[0, 30, 130, 5], [0, 140, 180, 5], [1, 30, 31, 1]], 5, True),  # holes, a lone row
        ([[0, 30, 130, 5], [1, 30, 60, 5]], None, True),  # no recorded stride
        ([[0, 30, 40, 10], [1, 30, 70, 10]], 5, False),  # a lone row with step 10
        ([[0, 30, 130, 2], [1, 30, 60, 5]], 5, False),  # a step that is not the stride
        ([[0, 30, 36, 5], [1, 30, 60, 5]], 5, False),  # a stop past the last centre's step
        ([[0, 30, 50, 5], [0, 50, 70, 5], [1, 30, 60, 5]], 5, False),  # two runs the encoder joins
        ([[0, 30, 31, 1], [0, 35, 36, 1], [1, 30, 31, 1]], 5, False),  # lone rows that form a run
        (
            [[0, 30, 31, 1], [0, 35, 36, 1], [1, 30, 31, 1]],
            7,
            True,
        ),  # ... unless the stride differs
        ([[1, 30, 60, 5], [0, 30, 130, 5]], 5, False),  # a scene table not in first appearance
        ([[0, 30, 60, 5], [1, 30, 60, 5], [0, 60, 90, 5]], 5, True),  # not adjacent, not joined
        ([[0, 30, 60, 5], [1, 30, 60, 5], [0, 30, 60, 5]], 5, True),  # a scene reappearing
        ([], 5, True),
    ],
)
@pytest.mark.parametrize("known", [True, False])
def test_write_reuses_the_runs_only_when_encoding_would_give_the_same(
    tmp_path, monkeypatch, runs, stride, reuses, known
):
    from e2e_devkit.data.t4 import datalists

    scenes = [SCENE_A, SCENE_B]
    if runs and runs[0][0] == 1:  # the table lists B first, the rows start with A
        scenes = [SCENE_B, SCENE_A]
    manifest = window_manifest(31, 80, center_stride=stride) if stride else window_manifest(31, 80)
    rows = RowView(
        scenes[: 1 + max([r[0] for r in runs], default=0)],
        *expand_runs(runs),
        runs=runs if known else None,
    )
    if not runs:
        rows = []
    listing = identified(root=tmp_path, rows=rows, manifest=manifest)
    encoded = []
    real = datalists.encode_runs
    monkeypatch.setattr(
        datalists, "encode_runs", lambda *a, **k: encoded.append(1) or real(*a, **k)
    )
    new = _written(listing, tmp_path / "new.json")
    assert bool(encoded) != (known and reuses) or not runs
    # The writer as it was: always encode every row.
    monkeypatch.setattr(datalists, "is_encoding", lambda *_: False)
    assert new == _written(listing, tmp_path / "old.json")


def test_a_plain_row_list_still_encodes(tmp_path):
    rows = [(SCENE_A, c) for c in range(30, 100, 5)]
    listing = identified(
        root=tmp_path, rows=rows, manifest=window_manifest(31, 80, center_stride=5)
    )
    assert _written(listing, tmp_path / "a.json")["runs"] == [[0, 30, 100, 5]]


def test_runs_judged_to_be_an_encoding_are_what_the_encoder_makes_of_their_rows():
    from e2e_devkit.data.t4.runs import is_encoding

    rng = np.random.default_rng(0)
    accepted = rejected = 0
    for _ in range(3000):
        runs = []
        for _ in range(int(rng.integers(0, 6))):
            start, step = int(rng.integers(0, 30)), int(rng.integers(1, 4))
            runs.append([int(rng.integers(0, 3)), start, start + int(rng.integers(1, 12)), step])
        first = {scene: i for i, scene in enumerate(dict.fromkeys(r[0] for r in runs))}
        runs = [[first[r[0]], *r[1:]] for r in runs]  # the table in first-appearance order
        scene_idx, centre = expand_runs(runs)
        rows = RowView([f"s{i}" for i in first.values()], scene_idx, centre, runs=runs)
        for stride in (None, 1, 2, 3):
            if is_encoding(rows, stride):
                accepted += 1
                assert (rows.scene_dirs, rows.runs) == encode_runs(rows, stride=stride)
            else:
                rejected += 1
        # what the encoder writes is always accepted
        scenes, encoded = encode_runs(rows, stride=2)
        assert is_encoding(RowView(scenes, *expand_runs(encoded), runs=encoded), 2)
    assert accepted > 500 and rejected > 500


SCENES = [f"fleet/vehicle-a/2025-12-24/scene-{i}" for i in range(5)]
FILTER_RUNS = [
    [0, 30, 130, 5],
    [1, 30, 31, 1],
    [2, 30, 70, 2],
    [0, 140, 180, 5],  # scene 0 again, after others
    [3, 30, 60, 3],
    [2, 100, 140, 2],
    [4, 30, 90, 5],
]


@pytest.mark.parametrize("known", [True, False])
@pytest.mark.parametrize("max_rows", [None, 0, 1, 15, 22, 36, 10_000])
@pytest.mark.parametrize(
    "wanted",
    [
        [],  # an empty selection
        SCENES,  # every scene
        ["not/a/scene"],
        [SCENES[2]],
        [SCENES[3], SCENES[0], SCENES[4]],  # not contiguous, not in list order
        [SCENES[1], SCENES[2]],
    ],
)
def test_filtering_a_view_by_scene_equals_filtering_its_rows_one_by_one(
    tmp_path, wanted, max_rows, known
):
    import dataclasses

    manifest = window_manifest(31, 80, center_stride=5)
    runs = FILTER_RUNS
    rows = RowView(SCENES, *expand_runs(runs), runs=runs if known else None)
    listing = identified(root=tmp_path, rows=rows, manifest=manifest)
    # The one-by-one filter, as it was: over plain rows.
    old = dataclasses.replace(listing, rows=list(listing.rows)).filtered(
        scene_dirs=wanted, max_rows=max_rows
    )
    new = listing.filtered(scene_dirs=wanted, max_rows=max_rows)
    assert isinstance(new.rows, RowView) and isinstance(old.rows, list)
    assert list(new.rows) == old.rows
    assert new.scene_dirs == old.scene_dirs
    assert new.manifest == old.manifest
    assert (new.rows.known_runs is None) == (not known)
    if known:  # the runs it keeps are exactly its rows
        assert list(RowView(new.rows.scene_dirs, *expand_runs(new.rows.runs))) == old.rows
    # ... and what is written is the same
    assert _written(new, tmp_path / "new.json") == _written(old, tmp_path / "old.json")
    # only max_rows narrows too
    assert list(listing.filtered(max_rows=max_rows).rows) == list(
        dataclasses.replace(listing, rows=list(listing.rows)).filtered(max_rows=max_rows).rows
    )
