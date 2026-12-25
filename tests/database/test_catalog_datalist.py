"""A data list built from a catalog: the catalog picks the scenes and resolves the tag
spans; each scene's windows are selected from its stored Scene on disk."""

from __future__ import annotations

import shutil

import pytest

from e2e_devkit.common.errors import DevkitError

pytest.importorskip("pyarrow", reason="the catalog is Parquet")
pytest.importorskip("duckdb", reason="the catalog is read with DuckDB")

from e2e_devkit.data.t4.temporal import DEFAULT_TEMPORAL_SPEC, TemporalSpec
from e2e_devkit.database.catalog.build import build
from e2e_devkit.database.catalog.centers import accepted_centers
from e2e_devkit.database.catalog.datalist import build_catalog_data_list
from e2e_devkit.database.catalog.query import open_catalog
from e2e_devkit.database.catalog.selection import (
    DataListBuildConfig,
    DataListBuildError,
    select_scene,
)
from tests.fixtures.catalog import clone_catalog
from tests.fixtures.scene import (
    FIXTURE_CAMERAS,
    N_FRAMES,
    edit_recording,
    make_scene,
    store_the_map,
)


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    """:return: shared read-only ``(root, catalog)`` over three fabricated scenes."""

    tmp_path = tmp_path_factory.mktemp("catalog-datalist")
    root = tmp_path / "root"
    for name in ("scene-000", "scene-001", "scene-002"):
        make_scene(root, name=name)
    out = tmp_path / "catalog"
    build(root, out, workers=1, globs=("fleet/*/*/*",))
    return root, out


def _from_catalog(catalog, *, where=None, **settings):
    """The rows a catalog build selects at the default window shape, no camera contract."""
    config = DataListBuildConfig(camera_names=["none"], temporal=DEFAULT_TEMPORAL_SPEC, **settings)
    return build_catalog_data_list(catalog, config, where=where).rows


class TestTheCatalogBuild:
    def test_it_produces_rows_at_all(self, built):
        """A guard against the comparison passing because both are empty."""

        _, catalog = built
        rows = _from_catalog(catalog)
        assert rows and len({row[0] for row in rows}) == 3

    def test_a_catalog_without_dataset_registration_requires_rebuilding(self, built, tmp_path):
        import json

        from e2e_devkit.database.catalog.publish import MANIFEST_NAME

        _, catalog = clone_catalog(*built, tmp_path)
        path = catalog / MANIFEST_NAME
        document = json.loads(path.read_text())
        del document["dataset_index"]
        path.write_text(json.dumps(document))
        with pytest.raises(DataListBuildError, match="no Dataset index; rebuild"):
            _from_catalog(catalog)

    def test_max_scenes_stops_early(self, built):
        _, catalog = built
        assert len({row[0] for row in _from_catalog(catalog, max_scenes=1)}) == 1

    def test_a_where_that_matches_no_scene_gives_an_empty_list(self, built):
        _, catalog = built
        config = DataListBuildConfig(camera_names=["none"], temporal=DEFAULT_TEMPORAL_SPEC)
        listing = build_catalog_data_list(catalog, config, where="vehicle_id = 'none'", workers=2)
        assert listing.rows == []

    def test_a_where_narrows_the_scenes(self, built):
        _, catalog = built
        rows = _from_catalog(catalog, where="scene_dir LIKE '%scene-001'")
        assert {row[0] for row in rows} == {"fleet/vehicle-a/2026-01-01/scene-001"}

    def test_a_scene_missing_on_disk_is_unreadable_rather_than_empty_silently(
        self, built, tmp_path
    ):
        """The catalog only picks scenes; the windows come from the scene on disk."""

        root, catalog = built
        moved = tmp_path / "elsewhere"
        clone_catalog(root, catalog, moved)  # same scene table, a different root
        (moved / "root" / "fleet/vehicle-a/2026-01-01/scene-001/t4scene/scene.pb").unlink()
        listing = build_catalog_data_list(
            moved / "catalog",
            DataListBuildConfig(camera_names=["none"], temporal=DEFAULT_TEMPORAL_SPEC),
        )
        assert {row[0] for row in listing.rows} == {
            f"fleet/vehicle-a/2026-01-01/scene-00{index}" for index in (0, 2)
        }
        assert set(listing.manifest["filter"]["scenes_with_errors"]) == {
            "fleet/vehicle-a/2026-01-01/scene-001"
        }


class TestTagFilteringNeedsATagProduct:
    """A catalog built without ``--tags`` holds no tags, and says so."""

    def test_it_says_so_rather_than_returning_nothing(self, built):
        _, catalog = built
        with open_catalog(catalog) as opened, pytest.raises(RuntimeError, match="--tags"):
            opened.list_scenes(tag_filter={"include": ["curation_status:whitelist"]})

    def test_a_build_says_which_flag_needs_one(self, built):
        _, catalog = built
        config = DataListBuildConfig(
            camera_names=["none"],
            temporal=DEFAULT_TEMPORAL_SPEC,
            include_tags=["curation_status:whitelist"],
        )
        with pytest.raises(DataListBuildError, match="--tags"):
            build_catalog_data_list(catalog, config)


#: A window shape small enough to state a tag against: nine rows, centre 3,
#: history 0..2, future 4..8.  The fixture scenes are longer, so the scope tests
#: pin one centre (3) rather than argue about which of 111 survive.
_TINY = TemporalSpec(history_seconds=0.3, future_seconds=0.5, hz=10)
_CENTRES = range(_TINY.history_span, N_FRAMES - _TINY.future_span)

#: ``(scene, first_frame, last_frame)`` per fabricated scene: one tag each,
#: placed so that no two scopes select the same set of scenes; the last covers
#: the whole scene.
_TAGGED = (
    ("fleet/vehicle-a/2026-01-01/future-only", 5, 8),
    ("fleet/vehicle-a/2026-01-01/history-only", 0, 2),
    ("fleet/vehicle-a/2026-01-01/whole-scene", 0, N_FRAMES),
)


@pytest.fixture(scope="module")
def _tagged_world(tmp_path_factory):
    """A catalog holding one tag per scene, over fabricated scenes, and an empty store.

    The catalog tables are written by hand rather than derived from the scenes:
    the frames a tag covers are what the scope arithmetic reads, and writing
    them here states the case in the same numbers the assertions do, instead of
    leaving it to depend on how a fixture's timestamps happen to land on the
    frame grid.  The scenes are real, because a list build reads each one.

    :return: ``(catalog pointer, store path)``, built once: the catalog is only read, the store is
        what `tagged` copies.
    """

    import sqlite3

    import pyarrow as pa
    import pyarrow.parquet as pq

    from e2e_devkit.data.t4.datalists import scene_identity
    from e2e_devkit.database.audits.schema import apply_schema
    from e2e_devkit.database.catalog.publish import publish
    from e2e_devkit.database.catalog.schema import (
        SCENE,
        SCENE_TAG,
        TAG_INTERVAL,
        TAG_VALUE,
    )
    from tests.fixtures.datalist import identified

    tmp_path = tmp_path_factory.mktemp("tagged")
    root = tmp_path / "root"
    for scene_dir, _, _ in _TAGGED:
        make_scene(root, name=scene_dir.rsplit("/", 1)[1])
    staged = tmp_path / ".staged"
    for name, schema, rows in (
        (
            "scene",
            SCENE,
            [
                {
                    "scene_id": index,
                    "scene_dir": scene_dir,
                    "n_frames": N_FRAMES,
                    "content_digest": scene_identity(root / scene_dir),
                    "readable": True,
                }
                for index, (scene_dir, _, _) in enumerate(_TAGGED, start=1)
            ],
        ),
        (
            "scene_tag",
            SCENE_TAG,
            [
                {
                    "scene_id": index,
                    "tag_id": index,
                    "first_frame": first,
                    "last_frame": last,
                }
                for index, (_, first, last) in enumerate(_TAGGED, start=1)
            ],
        ),
        (
            "tag_interval",
            TAG_INTERVAL,
            [{"tag_id": index, "start_us": 0, "end_us": 1} for index in range(1, len(_TAGGED) + 1)],
        ),
        (
            "tag_value",
            TAG_VALUE,
            [
                {"tag_id": index, "key": "curation_status", "value": "whitelist"}
                for index in range(1, len(_TAGGED) + 1)
            ],
        ),
    ):
        (staged / name).mkdir(parents=True)
        # Named columns only, which is what a partly-populated build writes too.
        pq.write_table(
            pa.Table.from_pylist(
                [dict.fromkeys(schema.names) | row for row in rows], schema=schema
            ),
            staged / name / "00000.parquet",
        )
    store = tmp_path / "audits.sqlite"
    connection = sqlite3.connect(store)
    try:
        apply_schema(connection)
        connection.execute("INSERT INTO meta_source (source_id, tool) VALUES (1, 'hand')")
        connection.commit()
    finally:
        connection.close()

    import os

    dataset = identified(root, [(scene, 0) for scene, _, _ in _TAGGED]).dataset
    catalog = publish(
        staged,
        tmp_path / "catalog",
        {
            "root": str(root),
            "dataset_index": os.path.relpath(dataset.path, staged),
            "tags": ["tags/v1"],
        },
    )
    return catalog, store


@pytest.fixture
def tagged(_tagged_world, tmp_path):
    """:return: ``(catalog pointer, store path)``, the store a private copy a test may import into."""
    catalog, store = _tagged_world
    return catalog, shutil.copy(store, tmp_path / "audits.sqlite")


class TestTagScope:
    """Which part of the window a tag has to fall in, per ``--tag-scope``.

    One tag per scene, one centre (3), so each scope names the set of scenes
    whose tag it can see.  The four sets are all different, which is the
    property that makes the flag worth having: a test where two scopes agreed
    would pass with the scope ignored entirely.  The catalog resolves the tags to
    frame spans (``list_scenes``) and ``accepted_centers`` applies the scope.
    """

    @staticmethod
    def _scenes(catalog, scope):
        """:return: the scene names a whitelist filter keeps at ``scope``."""

        with open_catalog(catalog) as opened:
            scenes = opened.list_scenes(tag_filter={"include": ["curation_status:whitelist"]})
        kept = set()
        for scene_dir, include, exclude in scenes:
            centres = accepted_centers(
                [_TINY.history_span],
                history_frames=_TINY.history_span + 1,
                future_frames=_TINY.future_span,
                include_tag_spans=include,
                exclude_tag_spans=exclude,
                tag_scope=scope,
            )
            if centres:
                kept.add(scene_dir.rsplit("/", 1)[1])
        return kept

    @pytest.mark.parametrize(
        "scope,expected",
        [
            ("current", {"whole-scene"}),
            ("history", {"history-only", "whole-scene"}),
            ("future", {"future-only", "whole-scene"}),
            ("window", {"future-only", "history-only", "whole-scene"}),
        ],
    )
    def test_each_scope_selects_its_own_part_of_the_window(self, tagged, scope, expected):
        catalog, _ = tagged
        assert self._scenes(catalog, scope) == expected

    def test_an_unknown_scope_says_so_rather_than_gating_on_nothing(self, tagged):
        catalog, _ = tagged
        with pytest.raises(ValueError, match="unsupported tag scope"):
            self._scenes(catalog, "planning")


#: The command line a tag build takes, minus the source and the gate: the window
#: shape ``_TINY`` describes, at stride 1, with no camera contract to satisfy --
#: the fabricated scenes carry no rig.
_TINY_ARGV = (
    "--camera-names",
    "none",
    "--history-seconds",
    "0.3",
    "--future-seconds",
    "0.5",
    "--hz",
    "10",
    "--center-stride",
    "1",
)


_NAMES = [scene_dir.rsplit("/", 1)[1] for scene_dir, _, _ in _TAGGED]


def _centres_by_scene(data_list):
    """:return: ``{scene leaf: its centres}`` in list order."""
    out: dict = {}
    for scene, centre in data_list.rows:
        out.setdefault(scene.rsplit("/", 1)[1], []).append(centre)
    return out


def _built(tmp_path, catalog, *extra):
    """:return: the data list ``t4e2e datalist`` builds from ``argv``."""

    from e2e_devkit.cli import datalist
    from tests.fixtures.cli import datalist_args

    return datalist.build(
        datalist_args(
            [
                "--catalog",
                str(catalog),
                "--output",
                str(tmp_path / "list.json"),
                *_TINY_ARGV,
                *extra,
            ]
        )
    )


def test_library_preserves_tag_scope_and_store_provenance(tagged, tmp_path):
    from e2e_devkit.database.catalog.datalist import build_catalog_data_list
    from e2e_devkit.database.catalog.selection import DataListBuildConfig

    catalog, store = tagged
    config = DataListBuildConfig(
        camera_names=["none"],
        temporal=_TINY,
        center_stride=1,
        include_tags=["curation_status:whitelist"],
        tag_scope="history",
    )
    actual = build_catalog_data_list(catalog, config, store=str(store))
    expected = _built(
        tmp_path,
        catalog,
        "--store",
        str(store),
        "--include-tag",
        "curation_status:whitelist",
        "--tag-scope",
        "history",
    )
    assert list(actual) == list(expected)
    assert actual.manifest == expected.manifest


class TestTheCommandLineReachesTheTagGate:
    """A tag flag on the command line narrows the list."""

    def test_a_tag_gate_narrows_the_list(self, tagged, tmp_path):
        catalog, store = tagged
        unfiltered = _built(tmp_path, catalog)
        filtered = _built(
            tmp_path,
            catalog,
            "--include-tag",
            "curation_status:whitelist",
            "--tag-scope",
            "current",
        )
        assert _centres_by_scene(unfiltered) == dict.fromkeys(_NAMES, list(_CENTRES))
        # ``current`` keeps the centres a tag covers: all of them for the tag that covers
        # no particular frame, 5..7 for the one at [5, 8) (spans are half-open), and
        # none for the tag at [0, 2), before the first centre.  See TestTagScope.
        assert _centres_by_scene(filtered) == {
            "future-only": [5, 6, 7],
            "whole-scene": list(_CENTRES),
        }

    def test_the_stamp_names_the_store_the_list_depended_on(self, tagged, tmp_path):
        catalog, store = tagged
        filtered = _built(
            tmp_path, catalog, "--store", str(store), "--include-tag", "curation_status:whitelist"
        )
        (slot,) = filtered.manifest["runtime_filter"]["catalog"]["passes"]
        assert slot["store"] == str(store.resolve())
        assert (
            _built(tmp_path, catalog).manifest["runtime_filter"]["catalog"]["passes"][0]["store"]
            is None
        )


class TestAVerdictSelectsOnlyThroughWhere:
    """Attaching the store makes its verdicts readable and changes nothing else."""

    #: The predicate that drops what the newest derive verdict excluded.
    WHERE = (
        "scene_dir NOT IN (SELECT scene_dir FROM verdict "
        "WHERE kind = 'derive' AND verdict = 'excluded')"
    )

    @staticmethod
    def _exclude(store, scene_dir):
        """Mark one scene excluded by a derive verdict."""

        import sqlite3

        connection = sqlite3.connect(store)
        try:
            connection.execute(
                "INSERT INTO scene_audit (scene_dir, kind, verdict, source_id) "
                "VALUES (?, 'derive', 'excluded', 1)",
                (scene_dir,),
            )
            connection.commit()
        finally:
            connection.close()

    def test_attaching_the_store_alone_keeps_every_scene(self, tagged, tmp_path):
        catalog, store = tagged
        self._exclude(store, _TAGGED[0][0])
        rows = _built(tmp_path, catalog, "--store", str(store))
        assert list(_centres_by_scene(rows)) == _NAMES

    def test_a_where_reading_the_verdict_drops_it(self, tagged, tmp_path):
        catalog, store = tagged
        self._exclude(store, _TAGGED[0][0])
        rows = _built(tmp_path, catalog, "--store", str(store), "--where", self.WHERE)
        assert list(_centres_by_scene(rows)) == _NAMES[1:]


class TestTheVerdictViewReadsOneGenerationPerScene:
    """A re-import files its verdicts beside the previous run's, not over them.

    ``scene_audit`` is keyed on ``(scene_dir, kind, source_id)`` so that two
    runs of one tool coexist, which means "the scene's derive verdict" is a
    question about the newest generation and every older row is history.  Read
    without that, the join multiplies a scene by its generations and clears the
    gate on any one of them -- so a scene the current run excludes walks through
    on the strength of a run that predates it.
    """

    @staticmethod
    def _audit(store, rows):
        """File derive verdicts: ``(scene_dir, verdict, source_id, produced_at)``."""

        import sqlite3

        connection = sqlite3.connect(store)
        try:
            connection.executemany(
                "INSERT OR IGNORE INTO meta_source (source_id, tool) VALUES (?, 'derive')",
                [(row[2],) for row in rows],
            )
            connection.executemany(
                "INSERT INTO scene_audit (scene_dir, kind, verdict, source_id, produced_at) "
                "VALUES (?, 'derive', ?, ?, ?)",
                rows,
            )
            connection.commit()
        finally:
            connection.close()

    @staticmethod
    def _kept(catalog, store):
        """:return: the scene dirs ``trainable()`` selects without the excluded ones."""

        with open_catalog(catalog) as opened:
            opened.attach_store(store)
            where = TestAVerdictSelectsOnlyThroughWhere.WHERE
            return sorted(row[0] for row in opened.trainable(where=where))

    def test_one_generation_still_decides_alone(self, tagged):
        catalog, store = tagged
        self._audit(store, [(_TAGGED[0][0], "excluded", 2, "2026-01-01T00:00:00Z")])
        assert self._kept(catalog, store) == [name for name, _, _ in _TAGGED[1:]]

    def test_a_newer_exclusion_beats_the_older_verdict_that_allowed_it(self, tagged):
        """The rescue path: the fix's whole reason to exist."""

        catalog, store = tagged
        self._audit(
            store,
            [
                (_TAGGED[0][0], "unexplained", 2, "2026-01-01T00:00:00Z"),
                (_TAGGED[0][0], "excluded", 3, "2026-06-01T00:00:00Z"),
            ],
        )
        assert self._kept(catalog, store) == [name for name, _, _ in _TAGGED[1:]]

    def test_a_superseded_exclusion_is_history_rather_than_a_standing_verdict(self, tagged):
        catalog, store = tagged
        self._audit(
            store,
            [
                (_TAGGED[0][0], "excluded", 2, "2026-01-01T00:00:00Z"),
                (_TAGGED[0][0], "unexplained", 3, "2026-06-01T00:00:00Z"),
            ],
        )
        assert self._kept(catalog, store) == [name for name, _, _ in _TAGGED]

    def test_an_undated_verdict_cannot_supersede_a_dated_one(self, tagged):
        """NULL loses however late its ``source_id`` says it was written."""

        catalog, store = tagged
        self._audit(
            store,
            [
                (_TAGGED[0][0], "excluded", 2, "2026-01-01T00:00:00Z"),
                (_TAGGED[0][0], "unexplained", 3, None),
            ],
        )
        assert self._kept(catalog, store) == [name for name, _, _ in _TAGGED[1:]]

    def test_a_same_stamp_tie_goes_to_the_later_import(self, tagged):
        """Two rows can share a stamp, and the answer may not depend on scan order."""

        catalog, store = tagged
        self._audit(
            store,
            [
                (_TAGGED[0][0], "excluded", 2, "2026-06-01T00:00:00Z"),
                (_TAGGED[0][0], "unexplained", 3, "2026-06-01T00:00:00Z"),
            ],
        )
        assert self._kept(catalog, store) == [name for name, _, _ in _TAGGED]

    def test_a_scene_is_selected_once_however_many_generations_it_carries(self, tagged):
        catalog, store = tagged
        self._audit(
            store,
            [
                (scene_dir, "unexplained", source_id, f"2026-0{source_id}-01T00:00:00Z")
                for source_id in (2, 3, 4)
                for scene_dir, _, _ in _TAGGED
            ],
        )
        kept = self._kept(catalog, store)
        assert kept == [name for name, _, _ in _TAGGED]


class TestAMisspeltStoreSaysWhichPath:
    def test_it_names_the_file_rather_than_failing_to_open_something(self, tagged, tmp_path):
        catalog, _ = tagged
        with pytest.raises(DevkitError, match="nowhere.sqlite"):
            _built(tmp_path, catalog, "--store", str(tmp_path / "nowhere.sqlite"))


#: The window shape the fixture scenes are long enough for, at stride 1 so every
#: gate has a centre to reject.  Same shape both ways: the source is the only
#: thing under test here.
_SHAPE = (
    "--history-seconds",
    "0.3",
    "--future-seconds",
    "0.5",
    "--hz",
    "10",
    "--center-stride",
    "1",
)


def _camera_holes(scene, camera):
    """Drop a camera from some frames, so the presence gate has work to do.

    ``make_scene`` writes a full ``cam_presence``, and a comparison over it
    passes whether or not the gate ever runs.

    :param scene: the fixture scene.
    :param camera: ``(frame, column)`` pairs to mark absent.
    """

    from t4scene.data.camera import Cameras

    holes = {(frame, FIXTURE_CAMERAS[column]) for frame, column in camera}

    def edit(recorded):
        recorded.cameras = [
            Cameras({n: c for n, c in cams.cameras.items() if (row, n) not in holes})
            for row, cams in enumerate(recorded.cameras)
        ]
        return recorded

    edit_recording(scene, edit)


def _stand_still(recorded):
    """The ego waits at the origin for the first half of the Scene, then drives off."""
    from dataclasses import replace

    import numpy as np

    n, half = len(recorded.timestamps_ns), len(recorded.timestamps_ns) // 2
    poses = np.array(recorded.ego.poses_3d)
    poses[:half, 0, 3] = 0.0
    poses[half:, 0, 3] = (np.arange(half, n) - half) * 0.5
    velocities = np.array(recorded.ego.velocities_3d)
    velocities[:half] = 0.0
    return replace(recorded, ego=replace(recorded.ego, poses_3d=poses, velocities_3d=velocities))


def _at(x, count):
    import numpy as np

    pose = np.eye(4)
    pose[0, 3] = x
    return np.tile(pose, (count, 1, 1))


def _start_standing(recorded):
    """A route that starts where the ego waits (``route_start`` needs the start pose)."""
    from dataclasses import replace

    return replace(_stand_still(recorded), start_poses_3d=_at(0.0, len(recorded.timestamps_ns)))


def _goal_on_the_path(recorded):
    """A goal 10 m along the route, which the ego passes."""
    from dataclasses import replace

    return replace(recorded, goal_poses_3d=_at(10.0, len(recorded.timestamps_ns)))


def _green_light_ahead(scene, root):
    """The ego waits at a green light on its route lanelet (101), with nobody around."""
    from dataclasses import replace

    import numpy as np
    from t4scene.data.traffic_light import (
        SignalShape,
        SignalState,
        SignalStatus,
        TrafficLights,
        TrafficLightSequence,
    )

    # lanelet 101 is controlled by signal group 5
    store_the_map(scene, root, lights={101: 5})

    def edit(recorded):
        green = [
            TrafficLights(
                group_ids=np.array([5], dtype=np.int64),
                element_offsets=np.array([0, 1]),
                element_colors=np.array([SignalState.GREEN]),
                element_shapes=np.array([SignalShape.CIRCLE]),
                element_statuses=np.array([SignalStatus.ON]),
                element_confidences=np.array([1.0]),
                element_timestamps_ns=np.array([t], dtype=np.int64),
                timestamp_ns=int(t),
            )
            for t in recorded.timestamps_ns
        ]
        return replace(
            _stand_still(recorded),
            annotations=None,
            traffic_lights=TrafficLightSequence.from_frames(green),
        )

    edit_recording(scene, edit)


@pytest.fixture(scope="module")
def both_sources(tmp_path_factory):
    """:return: ``(root, catalog)`` a data list can be built from either way.

    The camera storage is the point of the layout: ``CAM_FRONT`` is exported as
    a JPEG directory and ``CAM_BACK`` as HEVC, the split real scenes have.
    """

    tmp_path = tmp_path_factory.mktemp("catalog-sources")
    root = tmp_path / "root"
    for index in range(3):
        scene = make_scene(root, name=f"scene-{index:03d}")
        (scene / "data" / "CAM_FRONT").mkdir()
        (scene / "data" / "CAM_BACK.mp4").touch()
    _camera_holes(root / "fleet/vehicle-a/2026-01-01/scene-001", ((40, 0), (41, 0)))
    catalog = tmp_path / "catalog"
    build(root, catalog, workers=1, globs=("fleet/*/*/*",))
    return root, catalog


@pytest.fixture
def mutable_sources(both_sources, tmp_path):
    return clone_catalog(*both_sources, tmp_path)


def _list(tmp_path, both, *extra):
    """:return: the list ``t4e2e datalist`` builds for one command line."""

    from e2e_devkit.cli import datalist
    from tests.fixtures.cli import datalist_args

    _, catalog = both
    args = datalist_args(
        ["--catalog", str(catalog), "--output", str(tmp_path / "list.json"), *_SHAPE, *extra]
    )
    return datalist.build(args)


class TestTheCommandLine:
    """Exercise both CLI paths, including sensor registration and selection limits."""

    @pytest.mark.parametrize(
        "extra",
        [
            pytest.param(("--camera-names", "none"), id="no-camera-contract"),
            pytest.param(("--camera-names", "CAM_FRONT"), id="jpeg-register"),
            pytest.param(
                ("--camera-names", "CAM_FRONT", "--require-camera-steps", "history"),
                id="camera-at-every-history-step",
            ),
            pytest.param(
                ("--camera-names", "none", "--limit-per-scene", "5", "--center-pair-period", "3"),
                id="per-scene-limits",
            ),
            pytest.param(("--camera-names", "none", "--max-scenes", "2"), id="max-scenes"),
        ],
    )
    def test_the_rows_follow_the_scene_order(self, both_sources, tmp_path, extra):
        built = _list(tmp_path, both_sources, *extra)
        assert built.rows, "the list must not be empty"
        assert built.scene_dirs == list(dict.fromkeys(row[0] for row in built.rows))

    def test_the_route_start_wait_gate_agrees_and_fires(self, mutable_sources, tmp_path) -> None:
        """Both sources drop the same windows; the gate must cost rows, or the
        agreement is about nothing."""
        root, _ = mutable_sources
        for scene in sorted(root.glob("fleet/*/*/*")):
            edit_recording(scene, _start_standing)
        ungated = _list(tmp_path, mutable_sources, "--camera-names", "none")
        gated = _list(
            tmp_path, mutable_sources, "--camera-names", "none", "--drop-route-start-waits"
        )
        assert len(gated.rows) < len(ungated.rows)

    def test_the_post_goal_gate_agrees_and_fires(self, mutable_sources, tmp_path) -> None:
        """Both sources drop the same windows after the goal, and some are dropped."""
        root, _ = mutable_sources
        for scene in sorted(root.glob("fleet/*/*/*")):
            store_the_map(scene, root)
            edit_recording(scene, _goal_on_the_path)
        ungated = _list(tmp_path, mutable_sources, "--camera-names", "none")
        gated = _list(tmp_path, mutable_sources, "--camera-names", "none", "--drop-post-goal")
        assert len(gated.rows) < len(ungated.rows)

    def test_the_green_light_wait_gate_agrees_and_fires(self, mutable_sources, tmp_path) -> None:
        """Both sources drop the same green-light waits, and some are dropped."""
        root, catalog = mutable_sources
        for scene in sorted(root.glob("fleet/*/*/*")):
            _green_light_ahead(scene, root)
        from e2e_devkit.database.catalog.build import build

        build(root, catalog, workers=1, globs=("fleet/*/*/*",))
        ungated = _list(tmp_path, mutable_sources, "--camera-names", "none")
        gated = _list(
            tmp_path, mutable_sources, "--camera-names", "none", "--drop-green-light-waits"
        )
        assert len(gated.rows) < len(ungated.rows)
        parallel = _list(
            tmp_path,
            mutable_sources,
            "--camera-names",
            "none",
            "--drop-green-light-waits",
            "--workers",
            "2",
        )
        assert list(parallel.rows) == list(gated.rows)

    def test_the_gate_is_what_the_rows_are_being_compared_through(self, both_sources, tmp_path):
        """The camera holes above have to cost rows, or the parametrisation
        proves nothing: two sources agreeing on a gate that never fires is two
        sources agreeing about nothing."""

        ungated = _list(tmp_path, both_sources, "--camera-names", "none")
        gated = _list(tmp_path, both_sources, "--camera-names", "CAM_FRONT")
        assert len(gated.rows) < len(ungated.rows)

    def test_a_channel_the_scene_only_stores_as_video_is_no_register(self, both_sources, tmp_path):
        """Calibrated is not readable: ``CAM_BACK`` has a ``scene_camera`` row like any other
        channel, but its frames are only an unmapped video, so no window has an image."""

        built = _list(tmp_path, both_sources, "--camera-names", "CAM_FRONT", "CAM_BACK")
        assert not built.rows


def test_trimmed_recording_and_gapped_lists_keep_one_center_grid(tmp_path):

    from e2e_devkit.cli import datalist
    from e2e_devkit.data.t4.datalists import load_data_list
    from tests.fixtures.cli import datalist_args
    from tests.fixtures.scene import N_FRAMES

    root = tmp_path / "root"
    recording = make_scene(root)
    (recording / "data" / "CAM_FRONT").mkdir()
    # Missing the first eligible stride-1 center must not change the origin;
    # later holes must not restart it either.
    _camera_holes(recording, ((2, 0), (9, 0), (17, 0)))
    catalog = tmp_path / "catalog"
    build(root, catalog, workers=1, globs=("fleet/*/*/*",))

    def selected(stride, *source):
        args = datalist_args(
            [
                *source,
                "--output",
                str(tmp_path / "unused.json"),
                "--camera-names",
                "CAM_FRONT",
                "--history-seconds",
                "0.2",
                "--future-seconds",
                "0.2",
                "--hz",
                "10",
                "--center-stride",
                str(stride),
            ]
        )
        return datalist.build(args)

    indexed = selected(5, "--catalog", str(catalog))
    expected = [center for center in range(2, N_FRAMES - 2, 5) if center not in (2, 17)]
    assert [center for _, center in indexed.rows] == expected

    dense = selected(1, "--catalog", str(catalog))
    saved = dense.write(tmp_path / "dense.json")
    for data_list in (dense, load_data_list(saved)):
        assert list(data_list.with_center_stride(5).rows) == list(indexed.rows)


def _select(recording, root, sensors, required):
    """One scene through the selection both list builds share, at a two-row history and one
    row of future, stride 1, no camera contract beyond ``required``."""
    rows, error = select_scene(
        recording,
        recording.relative_to(root).as_posix(),
        DataListBuildConfig(camera_names=["none"], center_stride=1),
        sensors,
        required,
        2,
        1,
    )
    assert error is None
    return rows


@pytest.mark.parametrize(
    "required,cameras,expected_centers",
    [
        (["cam_front"], {}, [5]),
        (None, {"CAM_FRONT": [0]}, [5]),
        ([], {"CAM_FRONT": [0]}, list(range(1, N_FRAMES - 1))),
        (["CAM_FRONT"], {"CAM_FRONT": [0], "CAM_BACK": [0]}, [5]),
        (["CAM_FRONT"], {"CAM_FRONT": [-1]}, [6]),
        (["CAM_FRONT_WIDE"], {}, []),
    ],
)
def test_camera_requirements_select_the_centres_that_carry_them(
    tmp_path, required, cameras, expected_centers
):
    from e2e_devkit.data.t4.stored import SensorRequest

    root = tmp_path / "root"
    recording = make_scene(root)
    for name in ("CAM_FRONT", "CAM_BACK"):
        (recording / "data" / name).mkdir()
    every = [(f, c) for f in range(N_FRAMES) for c in range(len(FIXTURE_CAMERAS))]
    # A camera's calibration is its first record, so CAM_BACK keeps frame 0.
    _camera_holes(recording, [hole for hole in every if hole not in ((5, 0), (0, 2))])
    # The list builder checks the cameras of its sensor request; a required camera the
    # request does not name is checked at the centre, as the catalog build's register is.
    named = {name.upper(): [0] for name in required or ()} | cameras
    selected = _select(
        recording, root, SensorRequest(cameras=named), list(named) if required is None else required
    )
    assert [center for _, center in selected] == expected_centers


@pytest.mark.parametrize(
    "storage,video_readable,required,eligible",
    [
        pytest.param("missing", False, ["CAM_FRONT"], False),
        ("jpeg", False, ["cam_front"], True),
        pytest.param("mp4", False, ["CAM_FRONT"], False),
        ("mp4", True, ["CAM_FRONT"], True),
        pytest.param("unmapped_mp4", True, ["CAM_FRONT"], False),
        ("missing", False, [], True),
    ],
)
def test_required_camera_storage_is_judged_without_decoding(
    tmp_path, monkeypatch, storage, video_readable, required, eligible
):
    import json

    from e2e_devkit.data.t4.sensors import camera_source
    from e2e_devkit.data.t4.stored import SensorRequest

    root = tmp_path / "root"
    recording = make_scene(root)  # Registered cameras; presence is true at every frame.
    if storage == "jpeg":
        (recording / "data/CAM_FRONT").mkdir()
    elif storage in ("mp4", "unmapped_mp4"):
        (recording / "data/CAM_FRONT.mp4").touch()
        if storage != "unmapped_mp4":
            frames = [f"{index:05d}.jpg" for index in range(N_FRAMES)]
            (recording / "compression_manifest.json").write_text(
                json.dumps({"cameras": {"CAM_FRONT": {"frames": frames}}})
            )
    monkeypatch.setattr(camera_source, "_video_readable", lambda: video_readable)

    def refuse_decoding(*args, **kwargs):
        pytest.fail("Camera eligibility must not open an image decoder")

    monkeypatch.setattr(camera_source, "open_camera_source", refuse_decoding)
    selected = _select(
        recording, root, SensorRequest(cameras={name.upper(): [0] for name in required}), required
    )
    assert [center for _, center in selected] == (list(range(1, N_FRAMES - 1)) if eligible else [])


def test_the_stamp_names_the_catalog_version_read_not_where_the_pointer_leads_later(
    tmp_path, monkeypatch
):
    """A refresh may publish while the list's scenes are read: the stamp must name the
    version the rows came from, which the run id and build time beside it describe."""
    from e2e_devkit.database.catalog import datalist as builder

    root = tmp_path / "root"
    make_scene(root, name="scene-000")
    catalog = tmp_path / "catalog"
    build(root, catalog, workers=1, globs=("fleet/*/*/*",))
    read = catalog.resolve()
    counts = builder.initial_drop_counts

    def publish_meanwhile():
        newer = read.parent / "newer"
        if not newer.exists():
            shutil.copytree(read, newer)
            link = tmp_path / "link"
            link.symlink_to(newer)
            link.replace(catalog)
        return counts()

    monkeypatch.setattr(builder, "initial_drop_counts", publish_meanwhile)
    built = _built(tmp_path, catalog)
    assert catalog.resolve() != read
    (slot,) = built.manifest["runtime_filter"]["catalog"]["passes"]
    assert slot["catalog"] == str(read)
