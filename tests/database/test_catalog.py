"""The catalog: build writes, publishing guarantees, and what a catalog row says about its scene."""

from __future__ import annotations

import json
import os
import stat
from dataclasses import replace
from pathlib import Path

import pytest

from e2e_devkit.database.catalog.build import build
from e2e_devkit.database.catalog.publish import (
    MANIFEST_NAME,
    prune,
    publish,
    resolve,
    version_dirs,
)
from e2e_devkit.database.catalog.query import open_catalog
from e2e_devkit.database.catalog.scan import enumerate_scenes, scan_scene
from e2e_devkit.database.catalog.schema import TABLES
from tests.fixtures.catalog import clone_catalog
from tests.fixtures.scene import edit_recording, make_scene, store_the_map

pytest.importorskip("pyarrow", reason="the catalog is Parquet")


pytest.importorskip("duckdb", reason="the catalog is read with DuckDB")


@pytest.fixture(scope="module")
def catalog(tmp_path_factory):
    """A shared read-only catalog built from two fabricated scenes."""

    tmp_path = tmp_path_factory.mktemp("catalog")
    root = tmp_path / "root"
    for name in ("scene-000", "scene-001"):
        make_scene(root, name=name)
    out = tmp_path / "catalog"
    build(root, out, workers=1, globs=("fleet/*/*/*",))
    return out


@pytest.fixture
def mutable_catalog(catalog, tmp_path):
    return clone_catalog(catalog.parent / "root", catalog, tmp_path)[1]


def test_writable_catalog_copy_does_not_mutate_the_shared_source(catalog, mutable_catalog):
    shared = json.loads((resolve(catalog) / MANIFEST_NAME).read_text())
    private = json.loads((resolve(mutable_catalog) / MANIFEST_NAME).read_text())
    assert private["root"] != shared["root"]
    relative = "fleet/vehicle-a/2026-01-01/scene-000/t4scene/manifest.json"
    original = Path(shared["root"]).joinpath(relative)
    before = original.read_bytes()
    Path(private["root"]).joinpath(relative).write_text("{}")
    assert original.read_bytes() == before
    assert mutable_catalog.is_symlink()
    assert resolve(mutable_catalog) != resolve(catalog)


class TestPublishing:
    """A catalog is replaced whole, and rename(2) cannot replace a directory."""

    def _version(self, base, tag):
        staged = base / f"staged-{tag}"
        staged.mkdir()
        (staged / "marker.txt").write_text(tag)
        return staged

    def test_the_pointer_is_a_symlink_to_a_version(self, tmp_path):
        link = tmp_path / "catalog"
        version = publish(self._version(tmp_path, "a"), link, {"root": "x"})
        assert link.is_symlink()
        assert link.readlink().name == version.name
        assert resolve(link) == version

    def test_a_second_publish_swaps_the_pointer_and_keeps_the_old_version(self, tmp_path):
        link = tmp_path / "catalog"
        first = publish(self._version(tmp_path, "a"), link, {})
        second = publish(self._version(tmp_path, "b"), link, {})
        assert first != second
        assert first.is_dir(), "the superseded version must survive an open reader"
        assert (resolve(link) / "marker.txt").read_text() == "b"

    def test_a_reader_that_resolved_first_is_unaffected_by_a_publish(self, tmp_path):
        link = tmp_path / "catalog"
        publish(self._version(tmp_path, "a"), link, {})
        held = resolve(link)  # what a reader binds to
        publish(self._version(tmp_path, "b"), link, {})
        assert (held / "marker.txt").read_text() == "a"

    def test_the_manifest_names_its_own_directory(self, tmp_path):
        link = tmp_path / "catalog"
        version = publish(self._version(tmp_path, "a"), link, {"root": "/x"})
        manifest = json.loads((version / MANIFEST_NAME).read_text())
        assert manifest["name"] == version.name
        assert manifest["format"] == "t4-e2e-scene-index"

    @pytest.mark.parametrize("mask,directory,file", [(0o022, 0o755, 0o644), (0o002, 0o775, 0o664)])
    def test_a_built_version_follows_the_umask(self, tmp_path, mask, directory, file):
        root = tmp_path / "root"
        make_scene(root)
        previous = os.umask(mask)
        try:
            build(root, tmp_path / "catalog", workers=1, globs=("fleet/*/*/*",))
        finally:
            os.umask(previous)
        version = resolve(tmp_path / "catalog")
        # The version itself is the staging directory build() made with mkdtemp.
        assert stat.S_IMODE(version.stat().st_mode) == directory
        paths = list(version.rglob("*"))
        assert any(path.is_dir() for path in paths) and any(path.is_file() for path in paths)
        for path in paths:
            expected = directory if path.is_dir() else file
            assert stat.S_IMODE(path.stat().st_mode) == expected, path

    def test_published_files_are_readable_by_more_than_their_writer(self, tmp_path):
        link = tmp_path / "catalog"
        version = publish(self._version(tmp_path, "a"), link, {})
        assert (version / "marker.txt").stat().st_mode & 0o044

    def test_nothing_to_resolve_says_how_to_build_one(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="database catalog build"):
            resolve(tmp_path / "catalog")


class TestBuildStaging:
    def test_build_creates_output_parent_and_removes_staging(self, tmp_path):
        root = tmp_path / "root"
        make_scene(root)
        out = tmp_path / "nested" / "catalog"

        build(root, out, globs=("fleet/*/*/*",))

        with open_catalog(out) as catalog:
            assert catalog.manifest["rows"]["scene"] == 1
        assert not list(out.parent.glob(".catalog.staging.*"))

    def test_failed_rebuild_removes_staging_and_preserves_published_catalog(
        self, mutable_catalog, tmp_path, monkeypatch
    ):
        catalog = mutable_catalog
        previous = resolve(catalog)

        def fail_publish(staged, *_):
            assert list(staged.rglob("*.parquet"))
            raise OSError("publication unavailable")

        monkeypatch.setattr("e2e_devkit.database.catalog.build.publish", fail_publish)
        with pytest.raises(OSError, match="publication unavailable"):
            build(tmp_path / "root", catalog, globs=("fleet/*/*/*",))

        assert resolve(catalog) == previous
        with open_catalog(catalog) as saved:
            assert saved.manifest["rows"]["scene"] == 2
        assert not list(catalog.parent.glob(".catalog.staging.*"))


class TestPruning:
    """The one job here that can break a run that was working."""

    def test_it_keeps_the_current_version_whatever_its_age(self, tmp_path):
        link = tmp_path / "catalog"
        for tag in "abc":
            staged = tmp_path / f"s{tag}"
            staged.mkdir()
            publish(staged, link, {})
        removed = prune(link, keep_days=-1, keep=0)
        assert resolve(link).is_dir()
        assert resolve(link) not in removed

    def test_prune_checks_snapshot_identity_and_protects_relative_pointer(
        self, tmp_path, monkeypatch
    ):
        monkeypatch.chdir(tmp_path)
        link = Path("catalog[1]")
        for name in ("first", "second", "other"):
            Path(name).mkdir()
        superseded = publish(Path("first"), link, {})
        active = publish(Path("second"), link, {})
        nested_index = publish(Path("other"), Path("catalog[1].secondary"), {})
        notes = Path("catalog[1].notes")
        incomplete = Path("catalog[1].20000101T000000Z")
        notes.mkdir()
        incomplete.mkdir()
        (notes / "keep.txt").write_text("notes")
        (incomplete / MANIFEST_NAME).write_text(
            '{"format": "t4-e2e-scene-index", "version": "elsewhere"}'
        )

        assert prune(link, keep_days=0, keep=0) == [superseded]
        assert resolve(link) == active.resolve()
        assert (notes / "keep.txt").is_file()
        assert incomplete.is_dir()
        assert nested_index.is_dir()

    def test_prune_waits_until_publication_switches_the_pointer(self, tmp_path, monkeypatch):
        import fcntl
        from concurrent.futures import ThreadPoolExecutor
        from threading import Event

        link = tmp_path / "index"
        first, second = tmp_path / "first", tmp_path / "second"
        first.mkdir()
        second.mkdir()
        superseded = publish(first, link, {})
        ready, prune_requested_lock, release = Event(), Event(), Event()
        rename, flock = Path.rename, fcntl.flock

        def pause_rename(path, target):
            if target == link:
                ready.set()
                assert release.wait(10)
            return rename(path, target)

        def notify_flock(handle, operation):
            if ready.is_set():
                prune_requested_lock.set()
            return flock(handle, operation)

        monkeypatch.setattr(Path, "rename", pause_rename)
        monkeypatch.setattr(fcntl, "flock", notify_flock)
        with ThreadPoolExecutor(max_workers=2) as pool:
            publisher = pool.submit(publish, second, link, {})
            try:
                assert ready.wait(10)
                pruner = pool.submit(prune, link, keep_days=0, keep=0)
                assert prune_requested_lock.wait(10)
            finally:
                release.set()
            assert pruner.result(timeout=10) == [superseded]
            assert resolve(link) == publisher.result(timeout=10)

    def test_it_keeps_the_newest_by_default(self, tmp_path):
        link = tmp_path / "catalog"
        for tag in "abc":
            staged = tmp_path / f"s{tag}"
            staged.mkdir()
            publish(staged, link, {})
        prune(link, keep_days=-1, keep=2)
        assert len(version_dirs(link)) >= 2

    def test_keep_does_not_override_the_age_guard(self, tmp_path):
        """``--keep`` and the age guard are separate.

        ``--keep 1`` on versions published today removes nothing -- they are all
        inside the retention window -- and reports "0 version(s) removed", which
        reads as "there was nothing to remove". Age has to be waived explicitly.
        """
        link = tmp_path / "catalog"
        for tag in "abc":
            staged = tmp_path / f"s{tag}"
            staged.mkdir()
            publish(staged, link, {})

        assert prune(link, keep_days=14, keep=1) == []
        assert len(version_dirs(link)) == 3

        removed = prune(link, keep_days=0, keep=1)
        assert len(removed) == 2
        assert len(version_dirs(link)) == 1
        assert resolve(link).is_dir()


class TestWhatABuildWrites:
    def test_every_declared_table_lands_or_is_empty(self, catalog):
        with open_catalog(catalog) as cat:
            counts = cat.counts()
        assert set(counts) <= set(TABLES)
        assert counts["scene"] == 2

    def test_the_manifest_records_the_engines_that_wrote_it(self, catalog):
        with open_catalog(catalog) as cat:
            engines = cat.manifest["engines"]
        assert {"pyarrow", "duckdb"} <= set(engines)

    def test_scene_ids_are_dense_and_ordered(self, catalog):
        with open_catalog(catalog) as cat:
            ids = [r[0] for r in cat.scenes(columns="scene_id")]
        assert ids == list(range(len(ids)))

    def test_frames_belong_to_their_scene_and_are_in_order(self, catalog):
        with open_catalog(catalog) as cat:
            frames = cat.frames(0, columns="frame_index")
        assert [f[0] for f in frames] == sorted(f[0] for f in frames)

    def test_boxes_are_partitioned_by_source(self, catalog):
        version = resolve(catalog)
        partitions = (
            {p.name for p in (version / "agent_box").iterdir()}
            if (version / "agent_box").is_dir()
            else set()
        )
        assert all(p.startswith("source=") for p in partitions), partitions

    def test_a_full_listing_states_its_order_too(self, catalog, monkeypatch):
        with open_catalog(catalog) as cat:
            statements = []
            sql = cat.sql
            monkeypatch.setattr(
                cat,
                "sql",
                lambda statement, params=(): statements.append(statement) or sql(statement, params),
            )
            ids = [r[0] for r in cat.scenes(columns="scene_id")]
        assert ids == sorted(ids)
        assert statements[0].endswith("ORDER BY scene_id")

    def test_a_limit_states_its_order(self, catalog):
        with open_catalog(catalog) as cat:
            first = cat.scenes(columns="scene_id", limit=1)
        assert first == [(0,)]

    @pytest.mark.parametrize(("limit", "printed"), [("1", 1), ("0", 2)])
    def test_the_scenes_command_prints_every_row_at_limit_zero(
        self, catalog, capsys, limit, printed
    ):
        from e2e_devkit.cli import main

        argv = ["database", "catalog", "scenes", "--catalog", str(catalog), "--limit", limit]
        assert main(argv) == 0
        assert len(capsys.readouterr().out.splitlines()) == printed


class TestTheCalibrationTable:
    """One row per distinct calibration, not per scene that used it."""

    def test_a_calibration_is_content_addressed(self, catalog):
        """Many scenes share few of these."""

        with open_catalog(catalog) as opened:
            rows = opened.sql("SELECT count(*), count(DISTINCT digest) FROM calibration")[0]
        assert rows[0] == rows[1]

    def test_every_camera_points_at_a_calibration_that_exists(self, catalog):
        with open_catalog(catalog) as opened:
            orphans = opened.sql(
                "SELECT count(*) FROM scene_camera c LEFT JOIN calibration k "
                "USING (calibration_id) WHERE c.calibration_id IS NOT NULL "
                "AND k.calibration_id IS NULL"
            )[0][0]
        assert orphans == 0


class TestCheck:
    def test_check_finds_no_orphans_in_a_fresh_build(self, catalog):
        with open_catalog(catalog) as opened:
            report = opened.check()
        assert report["problems"] == []

    def test_check_reports_a_child_row_naming_no_scene(self, mutable_catalog):
        """A join finds child rows whose scene is missing, as a foreign-key check would."""

        import pyarrow as pa
        import pyarrow.parquet as pq

        from e2e_devkit.database.catalog.publish import resolve
        from e2e_devkit.database.catalog.schema import TABLES

        catalog = mutable_catalog
        version = resolve(catalog)
        orphan = pa.table(
            {
                f.name: pa.array([None if f.name != "scene_id" else 9999], type=f.type)
                for f in TABLES["frame"]
            }
        )
        pq.write_table(orphan, version / "frame" / "99999.parquet")
        with open_catalog(catalog) as opened:
            report = opened.check()
        assert any("name no scene" in p["problem"] for p in report["problems"])


class TestReading:
    def test_the_escape_hatch_runs_arbitrary_select(self, catalog):
        with open_catalog(catalog) as cat:
            assert cat.sql("SELECT count(*) FROM scene")[0][0] == 2

    def test_it_binds_parameters(self, catalog):
        with open_catalog(catalog) as cat:
            rows = cat.sql("SELECT scene_id FROM scene WHERE scene_id = ?", (1,))
        assert rows == [(1,)]

    def test_a_version_directory_can_be_opened_directly(self, catalog):
        with open_catalog(resolve(catalog)) as cat:
            assert cat.counts()["scene"] == 2

    def test_summary_says_what_this_catalog_is(self, catalog):
        with open_catalog(catalog) as cat:
            summary = cat.summary()
        assert summary["root"] and summary["rows"]["scene"] == 2


class TestSqlCommand:
    """``catalog sql`` and ``--where`` run one statement that reads, once."""

    @pytest.mark.parametrize(
        "statement",
        [
            "COPY (SELECT 1) TO '{out}'",
            "EXPLAIN ANALYZE COPY (SELECT 1) TO '{out}'",
            "SELECT 1; COPY (SELECT 1) TO '{out}'",
            "CREATE TABLE t AS SELECT 1; SELECT * FROM t",
            "ATTACH '{out}'",
            "INSTALL '{out}'",
            "SET memory_limit = '1GB'",
            "",
        ],
    )
    def test_a_statement_that_does_more_than_read_is_refused(
        self, catalog, tmp_path, capsys, statement
    ):
        from e2e_devkit.cli import main

        out = tmp_path / "written"
        argv = ["database", "catalog", "sql", statement.format(out=out), "--catalog", str(catalog)]
        assert main(argv) == 2
        assert (
            capsys.readouterr()
            .err.splitlines()[-1]
            .startswith("t4e2e: error: a catalog runs only one ")
        )
        assert not out.exists()

    def test_a_where_predicate_cannot_add_a_statement(self, catalog, tmp_path, capsys):
        from e2e_devkit.cli import main

        out = tmp_path / "written"
        where = f"true; COPY (SELECT 1) TO '{out}' --"
        argv = ["database", "catalog", "scenes", "--catalog", str(catalog), "--where", where]
        assert main(argv) == 2
        assert not out.exists()

    @pytest.mark.parametrize(
        ("statement", "params", "header"),
        [
            ("SELECT scene_id AS a, scene_id AS a FROM scene WHERE scene_id = ?", ["1"], "a\ta"),
            ("WITH s AS (SELECT scene_id FROM scene) FROM s", [], "scene_id"),
            ("DESCRIBE scene", [], "column_name\tcolumn_type\tnull\tkey\tdefault\textra"),
            ("PRAGMA version", [], "library_version\tsource_id\tcodename"),
        ],
    )
    def test_a_statement_that_reads_prints_its_column_names_and_rows(
        self, catalog, capsys, statement, params, header
    ):
        from e2e_devkit.cli import main

        argv = ["database", "catalog", "sql", statement, *params, "--catalog", str(catalog)]
        assert main(argv) == 0
        lines = capsys.readouterr().out.splitlines()
        assert lines[0] == header and len(lines) > 1

    def test_the_statement_runs_once(self, catalog, monkeypatch):
        import duckdb

        from e2e_devkit.cli import main

        runs = []
        execute = duckdb.DuckDBPyConnection.execute

        def counted(connection, *args):
            runs.append(args)
            return execute(connection, *args)

        monkeypatch.setattr(duckdb.DuckDBPyConnection, "execute", counted)
        argv = ["database", "catalog", "sql", "SELECT 1", "--catalog", str(catalog)]
        assert main(argv) == 0
        assert len(runs) == 1


class TestWhichDirectoriesAreScenes:
    """A scene is a directory holding ``t4scene/manifest.json``; nothing else counts."""

    @staticmethod
    def _scene(path):
        (path / "t4scene").mkdir(parents=True)
        (path / "t4scene" / "manifest.json").write_text("{}")
        return path

    def test_the_walk_finds_scenes_at_any_depth_and_stops_at_one(self, tmp_path):
        shallow = self._scene(tmp_path / "a" / "one")
        deep = self._scene(tmp_path / "b" / "c" / "d" / "two")
        self._scene(shallow / "nested")
        assert enumerate_scenes(tmp_path) == sorted([shallow, deep])

    def test_a_map_store_without_an_index_is_not_a_scene(self, tmp_path):
        (tmp_path / "maps" / "7" / "t4scene").mkdir(parents=True)
        (tmp_path / "maps" / "7" / "t4scene" / "map.pb").write_bytes(b"")
        assert enumerate_scenes(tmp_path) == []

    def test_a_directory_with_only_annotations_is_not_a_scene(self, tmp_path):
        (tmp_path / "x" / "annotation").mkdir(parents=True)
        (tmp_path / "x" / "metadata.json").write_text("{}")
        assert enumerate_scenes(tmp_path) == []

    def test_the_walk_does_not_follow_symlinks(self, tmp_path):
        outside = tmp_path / "outside"
        self._scene(outside / "scene")
        root = tmp_path / "root"
        root.mkdir()
        (root / "link").symlink_to(outside)
        assert enumerate_scenes(root) == []

    def test_globs_narrow_the_walk(self, tmp_path):
        kept = self._scene(tmp_path / "pool-a" / "x")
        self._scene(tmp_path / "pool-b" / "y")
        assert enumerate_scenes(tmp_path, ("pool-a/*",)) == [kept]


class TestFramesAreTheScenesSweepRows:
    """A catalog frame is a Scene row with a sweep of its own, read from public fields."""

    def test_a_frame_carries_its_rows_ego_objects_and_sweep_time(self, tmp_path):
        import numpy as np

        from e2e_devkit.database.catalog.schema import FRAME
        from tests.fixtures.scene import N_FRAMES, SCENE_START_US

        root = tmp_path / "root"
        scene = make_scene(root)
        dropped = {10, 11}

        def drop(stored):
            stored.lidar = [None if i in dropped else s for i, s in enumerate(stored.lidar)]
            has = np.array([sweep is not None for sweep in stored.lidar])
            stored.frame_indices = np.cumsum(has) - 1
            return stored

        edit_recording(scene, drop)
        scanned = scan_scene(scene, root)
        assert scanned["readable"] == 1, scanned["error"]
        rows = [r for r in range(N_FRAMES) if r not in dropped]
        columns = dict(zip(FRAME.names[1:], zip(*scanned["frames"], strict=True), strict=True))
        assert scanned["n_frames"] == len(rows) and columns["frame_index"] == tuple(
            range(len(rows))
        )
        assert columns["timestamp_us"] == tuple(SCENE_START_US + r * 100_000 for r in rows)
        # The fixture's ego heads along +x with a Scene velocity of (0.5, 0.5).
        np.testing.assert_allclose(columns["vx"], 0.5)
        np.testing.assert_allclose(columns["vy"], 0.5)
        np.testing.assert_allclose(columns["speed"], np.hypot(0.5, 0.5))
        assert columns["turn"] == tuple(r % 3 for r in rows)
        # The car is unlabelled on every 17th row.
        assert columns["n_agents"] == tuple(int(r % 17 != 0) for r in rows)
        # No lights are recorded: no signal on the route.
        assert set(columns["tl_route"]) == {None}
        assert (scanned["goal_x"], scanned["goal_y"]) == (180.0, 3.0)
        assert scanned["route"] and scanned["ego_width"] == pytest.approx(1.9)

    def test_frac_stopped_counts_the_rows_under_the_devkits_standstill_speed(self, tmp_path):
        from dataclasses import replace

        import numpy as np

        from e2e_devkit.data.standstill import STANDSTILL_MPS
        from tests.fixtures.scene import N_FRAMES

        root = tmp_path / "root"
        scene = make_scene(root)
        crawl = np.tile([0.5 * STANDSTILL_MPS, 0.0, 0.0], (N_FRAMES, 1))

        def slow(stored):
            return replace(stored, ego=replace(stored.ego, velocities_3d=crawl))

        edit_recording(scene, slow)
        scanned = scan_scene(scene, root)
        assert scanned["readable"] == 1, scanned["error"]
        assert scanned["frac_stopped"] == 1.0


class TestLocalisationQualityReachesTheTable:
    """The EKF's own uncertainty, carried to where a query can see them.

    A Scene stores it as ``ego.position_covariances_3d``; one without it is the absent
    case, and that is the one this has to get right.
    """

    @staticmethod
    def _build(tmp_path, variances=None):
        import numpy as np

        root = tmp_path / "root"
        scene = make_scene(root, name="scene-000")
        if variances is not None:
            covariances = np.ma.zeros((len(variances[0]), 3, 3))
            covariances[:, 0, 0], covariances[:, 1, 1] = variances
            # A Scene marks a row without an estimate as masked, never as NaN.
            unmeasured = ~np.isfinite(variances[0]) | ~np.isfinite(variances[1])
            covariances[unmeasured] = np.ma.masked
            edit_recording(
                scene,
                lambda s: replace(s, ego=replace(s.ego, position_covariances_3d=covariances)),
            )
        out = tmp_path / "catalog"
        build(root, out, workers=1, globs=("fleet/*/*/*",))
        return out

    def test_a_scene_without_them_reads_null_not_zero(self, tmp_path):
        catalog = self._build(tmp_path)
        with open_catalog(catalog) as cat:
            rows = cat.frames(0, columns="cov_xx, cov_yy")
        assert rows and all(row == (None, None) for row in rows)

    def test_a_scene_with_them_lands_its_values(self, tmp_path):
        import numpy as np

        from tests.fixtures.scene import N_FRAMES

        catalog = self._build(
            tmp_path, (np.full(N_FRAMES, 0.0021, np.float64), np.full(N_FRAMES, 0.0080, np.float64))
        )
        with open_catalog(catalog) as cat:
            rows = cat.frames(0, columns="cov_xx, cov_yy")
        assert len(rows) == N_FRAMES
        cov_xx, cov_yy = rows[0]
        assert abs(cov_xx - 0.0021) < 1e-6 and abs(cov_yy - 0.0080) < 1e-6

    def test_an_unmeasured_variance_becomes_null(self, tmp_path):
        """A row without an estimate is NULL, not NaN, which would poison an aggregate."""
        import numpy as np

        from tests.fixtures.scene import N_FRAMES

        cov = np.full(N_FRAMES, np.nan, np.float64)
        cov[0] = 0.004
        catalog = self._build(tmp_path, (cov, cov))
        with open_catalog(catalog) as cat:
            rows = cat.frames(0, columns="cov_xx")
        assert abs(rows[0][0] - 0.004) < 1e-6
        assert all(row == (None,) for row in rows[1:])


class TestTheVerdictsAScenePicksUpFromTheStore:
    """``--where`` can name a verdict through the ``verdict`` view; no verdict gates
    on its own, because the catalog does not know which model is asking."""

    @staticmethod
    def _catalog_and_store(tmp_path, audits):
        """A catalog of two scenes, and a store holding ``audits``.

        :param audits: ``(scene_dir, kind, verdict, produced_at, source_id)`` rows.
            One source per import, because that is what the store's primary key
            means: a re-import is a new source, not an overwrite.
        """
        import sqlite3

        from e2e_devkit.database.audits.schema import apply_schema

        root = tmp_path / "root"
        names = ("scene-000", "scene-001")
        for name in names:
            make_scene(root, name=name)
        out = tmp_path / "catalog"
        build(root, out, workers=1, globs=("fleet/*/*/*",))

        store = tmp_path / "audits.sqlite"
        connection = sqlite3.connect(store)
        try:
            apply_schema(connection)
            for source_id in sorted({audit[4] for audit in audits}):
                connection.execute(
                    "INSERT INTO meta_source (source_id, tool) VALUES (?, 'hand')", (source_id,)
                )
            for scene_dir, kind, verdict, produced_at, source_id in audits:
                connection.execute(
                    "INSERT INTO scene_audit (scene_dir, kind, verdict, source_id, produced_at) "
                    "VALUES (?, ?, ?, ?, ?)",
                    (scene_dir, kind, verdict, source_id, produced_at),
                )
            connection.commit()
        finally:
            connection.close()
        return out, store, [f"fleet/vehicle-a/2026-01-01/{name}" for name in names]

    #: The scenes whose newest route verdict is a wrong one.
    WRONG = (
        "SELECT scene_dir FROM verdict WHERE kind = 'route_integrity' AND verdict LIKE 'wrong_%'"
    )

    def test_a_route_verdict_is_selectable(self, tmp_path):
        catalog, store, scenes = self._catalog_and_store(
            tmp_path,
            [
                (
                    "fleet/vehicle-a/2026-01-01/scene-000",
                    "route_integrity",
                    "clean",
                    "2026-08-29",
                    1,
                ),
                (
                    "fleet/vehicle-a/2026-01-01/scene-001",
                    "route_integrity",
                    "wrong_departure",
                    "2026-08-29",
                    1,
                ),
            ],
        )
        with open_catalog(catalog) as opened:
            opened.attach_store(store)
            kept = [row[0] for row in opened.trainable(where=f"scene_dir NOT IN ({self.WRONG})")]
            wrong = [row[0] for row in opened.trainable(where=f"scene_dir IN ({self.WRONG})")]
        assert kept == [scenes[0]]
        assert wrong == [scenes[1]]

    def test_it_does_not_gate_on_its_own(self, tmp_path):
        """A wrong route stays trainable unless a caller says otherwise."""
        catalog, store, scenes = self._catalog_and_store(
            tmp_path,
            [
                (
                    "fleet/vehicle-a/2026-01-01/scene-000",
                    "route_integrity",
                    "wrong_never_on",
                    "2026",
                    1,
                )
            ],
        )
        with open_catalog(catalog) as opened:
            opened.attach_store(store)
            assert sorted(row[0] for row in opened.trainable()) == sorted(scenes)

    def test_only_the_newest_generation_of_each_kind_answers(self, tmp_path):
        """Re-imports file beside the previous run, so a scene carries one row
        per generation; an ungated join would both duplicate the scene and let
        the most permissive verdict it ever had stand in for the current one."""
        scene = "fleet/vehicle-a/2026-01-01/scene-000"
        catalog, store, _ = self._catalog_and_store(
            tmp_path,
            [
                (scene, "route_integrity", "clean", "2026-08-01", 1),
                (scene, "route_integrity", "wrong_departure", "2026-08-29", 2),
            ],
        )
        with open_catalog(catalog) as opened:
            opened.attach_store(store)
            rows = opened.sql("SELECT scene_dir, kind, verdict FROM verdict")
        assert rows == [(scene, "route_integrity", "wrong_departure")]


class TestWhatABuildRefusesToDescribe:
    """``--exclude`` is for data that should not be in a catalog at all.

    Distinct from a data list's ``--where``, which selects among scenes the
    catalog describes. A recording left on the server by mistake is not a scene
    anyone should have to remember to exclude in every later query.
    """

    def test_an_excluded_pattern_is_not_scanned(self, tmp_path):
        root = tmp_path / "root"
        for name in ("scene-000", "scene-001"):
            make_scene(root, name=name)
        kept = enumerate_scenes(root, ("fleet/*/*/*",), exclude=("fleet/*/*/scene-001",))
        assert [p.name for p in kept] == ["scene-000"]

    def test_a_pattern_matching_nothing_changes_nothing(self, tmp_path):
        root = tmp_path / "root"
        make_scene(root, name="scene-000")
        assert enumerate_scenes(root, ("fleet/*/*/*",), exclude=("other/*/*/*",)) == (
            enumerate_scenes(root, ("fleet/*/*/*",))
        )

    def test_the_manifest_says_what_was_left_out(self, tmp_path):
        """A catalog that cannot say what it excluded is a catalog whose gaps
        look like missing data."""
        root = tmp_path / "root"
        for name in ("scene-000", "scene-001"):
            make_scene(root, name=name)
        out = tmp_path / "catalog"
        excluded = "fleet/*/*/scene-001"
        build(root, out, workers=1, globs=("fleet/*/*/*",), exclude=(excluded,))
        with open_catalog(out) as cat:
            assert cat.manifest["exclude"] == [excluded]
            assert cat.counts()["scene"] == 1


class TestTheSchemaIsPinned:
    """Changing a catalog column must be a visible, deliberate diff.

    The catalog is derived and rebuilds in minutes, so the risk is not losing
    data -- it is a contributor adding, dropping or retyping a column without
    knowing what else has to move with it (the scan that fills it, the build
    that writes it, the queries that read it, and the schema doc). Nothing else
    says so: a column added to ``frame`` would leave the rest of the suite green.

    A checked-in column list is the signal. It is text, not a database: a
    binary slice would go stale on the first schema change and would only ever
    exercise the read path, while every catalog here is BUILT by the tests from
    fabricated scenes, which covers the scan and the build as well.
    """

    COLUMNS = Path(__file__).with_name("catalog_columns.txt")

    @staticmethod
    def _declared() -> list[str]:
        from e2e_devkit.database.catalog.schema import TABLES

        return [
            f"{table}.{field.name}:{field.type}"
            for table in sorted(TABLES)
            for field in TABLES[table]
        ]

    def test_no_column_changes_without_updating_this_list(self):
        recorded = self.COLUMNS.read_text(encoding="utf-8").splitlines()
        declared = self._declared()

        added = [c for c in declared if c not in set(recorded)]
        dropped = [c for c in recorded if c not in set(declared)]
        assert not (added or dropped), (
            f"catalog columns changed: added {added}, dropped {dropped}.\n"
            "If the change is intentional, review the schema, scan, build, query and "
            "storage guide. Regenerate the fixture with this command.\n"
            '  python -c "from e2e_devkit.database.catalog.schema import TABLES; '
            "print('\\n'.join(f'{t}.{f.name}:{f.type}' for t in sorted(TABLES) "
            'for f in TABLES[t]))" > tests/database/catalog_columns.txt'
        )

    def test_the_order_is_pinned_too(self):
        """Column ORDER is part of the Parquet files already written.

        A reordering reads clean in a diff and rewrites every file in the next
        build, so it is worth failing on separately from an add or a drop.
        """
        assert self._declared() == self.COLUMNS.read_text(encoding="utf-8").splitlines()

    def test_every_declared_column_survives_a_real_build(self, catalog):
        """The list is only worth pinning if a build actually produces it.

        Fabricated scenes, built through ``catalog build`` -- so a column that
        the schema declares but nothing fills shows up here rather than as an
        all-NULL column someone finds months later.
        """
        from e2e_devkit.database.catalog.schema import TABLES

        with open_catalog(catalog) as opened:
            for table in sorted(opened.tables & set(TABLES)):
                present = {row[0] for row in opened.sql(f"DESCRIBE {table}")}
                declared = {field.name for field in TABLES[table]}
                assert declared <= present, (
                    f"{table} is missing {sorted(declared - present)} after a real build"
                )


class TestBoundedBuild:
    def test_scan_window_is_bounded_while_the_first_scene_is_slow(self, monkeypatch):
        import threading
        from concurrent.futures import ThreadPoolExecutor

        from e2e_devkit.database.catalog import build as build_module

        workers, total = 2, 1000
        window = workers * build_module._WINDOW_PER_WORKER
        release = threading.Event()
        started: list[str] = []
        pulled: list[int] = []

        def slow_first(task):
            started.append(task[0])
            if task[0] == "0":
                release.wait(10)
            return {"scene": task[0]}

        def scenes():
            for i in range(total):
                pulled.append(i)
                yield i

        monkeypatch.setattr(build_module, "_scan_task", slow_first)
        monkeypatch.setattr(
            build_module, "process_pool", lambda workers: ThreadPoolExecutor(workers)
        )
        stream = build_module._scan_all(
            scenes(), Path(), workers=workers, with_sync=False, boxes="none"
        )
        results = []
        consumer = threading.Thread(target=lambda: results.extend(stream))
        consumer.start()
        consumer.join(1.0)
        # Task 0 is blocked: nothing may be submitted beyond the window.
        assert len(pulled) <= window + 1
        release.set()
        consumer.join(10)
        assert [r["scene"] for r in results] == [str(i) for i in range(total)]

    def test_an_oversized_iterable_flushes_incrementally(self, tmp_path, monkeypatch):
        import pyarrow as pa

        from e2e_devkit.database.catalog import build as build_module

        monkeypatch.setattr(build_module, "ROWS_PER_FILE", 10)
        writer = build_module._Writer("t", pa.schema([("a", pa.int64())]), tmp_path)
        peak = 0

        def rows():
            nonlocal peak
            for i in range(35):
                peak = max(peak, len(writer._rows))
                yield (i,)

        writer.add(rows())
        writer.flush()
        assert peak <= 2 * 10
        assert writer.total == 35
        files = sorted((tmp_path / "t").glob("*.parquet"))
        assert len(files) == 4
        import pyarrow.parquet as pq

        assert [v for f in files for v in pq.read_table(f).column("a").to_pylist()] == list(
            range(35)
        )


def test_the_index_records_the_format_version_a_scene_states(tmp_path):
    """``format_version`` is the conversion conventions' number as the Scene's manifest
    states it; a Scene that states none has none, so a list built with
    ``--where 'format_version >= N'`` leaves it out."""
    root = tmp_path / "root"
    stated, _ = make_scene(root, name="stated"), make_scene(root, name="unstated")
    header = stated / "t4scene" / "manifest.json"
    header.write_text(json.dumps({**json.loads(header.read_text()), "format_version": 13}))
    build(root, tmp_path / "index")
    with open_catalog(tmp_path / "index") as opened:
        rows = opened.sql("SELECT scene_dir, format_version FROM scene ORDER BY scene_dir")
    assert [(d.rsplit("/", 1)[1], v) for d, v in rows] == [("stated", 13), ("unstated", None)]


class TestRouteSignalsReadTheMapOnly:
    """A map that cannot be read leaves ``tl_route`` NULL; a bug or a missing dependency
    does not."""

    @staticmethod
    def _stored(error):
        from types import SimpleNamespace

        def read(*args, **kwargs):
            raise error

        return SimpleNamespace(rows=3, read=read), SimpleNamespace(sweep_rows=[0, 1, 2])

    def test_an_unreadable_map_is_null(self):
        from e2e_devkit.database.catalog.scan import _route_signals

        stored, facts = self._stored(FileNotFoundError("map.pb"))
        assert _route_signals(stored, facts) == [None, None, None]

    @pytest.mark.parametrize("error", [ImportError("lanelet2"), IndexError("bug")])
    def test_a_missing_dependency_or_a_bug_raises(self, error):
        from e2e_devkit.database.catalog.scan import _route_signals

        stored, facts = self._stored(error)
        with pytest.raises(type(error)):
            _route_signals(stored, facts)


def test_the_scene_row_states_what_the_scene_states(tmp_path):
    root = tmp_path / "root"
    scene = make_scene(root)
    store_the_map(scene, root)
    scanned = scan_scene(scene, root)
    assert scanned["readable"] == 1, scanned["error"]
    assert scanned["vehicle_id"] == "vehicle-a"
    assert scanned["annotation_source"] == "online"
    assert len(scanned["map_sha256"]) == 64
    assert scanned["has_lidar_pack"] == 1


def test_a_scene_without_a_map_has_no_map_sha(tmp_path):
    root = tmp_path / "root"
    scanned = scan_scene(make_scene(root), root)
    assert scanned["map_sha256"] is None


def test_boxes_follow_the_annotation_source(tmp_path):
    """``human`` stores the boxes of human-labelled scenes only; the fixture's are online."""
    root = tmp_path / "root"
    scene = make_scene(root)
    assert scan_scene(scene, root)["boxes"] == []
    assert scan_scene(scene, root, boxes="none")["boxes"] == []
    scanned = scan_scene(scene, root, boxes="all")
    # One car on every row except each 17th, 0.5 m of ego motion a row, no label name.
    assert scanned["boxes"] and len(scanned["tracks"]) == 1
    (key, label, class_name, first, last, n_boxes, max_speed, distance) = scanned["tracks"][0]
    assert (key, label, class_name) == ("car", 2, "car")
    assert first == 1 and n_boxes == len(scanned["boxes"])
    # The ego drives past the standing car at x=18, 4 m to its side.
    assert max_speed == 0.0 and distance == pytest.approx(4.0)
    assert last > first


def test_a_built_catalog_partitions_boxes_by_the_scenes_source(tmp_path):
    root = tmp_path / "root"
    make_scene(root)
    build(root, tmp_path / "catalog", boxes="all")
    with open_catalog(tmp_path / "catalog") as opened:
        assert opened.box_sources() == {"online": opened.counts()["agent_box"]}
        scene_id = opened.scenes(columns="scene_id")[0][0]
        assert len(opened.boxes(scene_id, source="online")) == opened.counts()["agent_box"]
        with pytest.raises(TypeError, match="source"):
            opened.boxes(scene_id)  # no default source: none is in every catalog
        tracks = opened.sql("SELECT track_key, label FROM track")
        assert tracks == [("car", 2)]
        assert opened.sql("SELECT count(*) FROM agent_box WHERE track_id IS NULL")[0][0] == 0


def test_a_scene_whose_index_states_no_digest_is_unreadable_not_unidentified(tmp_path):
    import json

    root = tmp_path / "root"
    scene = make_scene(root)
    index_path = scene / "t4scene" / "manifest.json"
    index = json.loads(index_path.read_text())
    index["scene_sha256"] = ""
    index_path.write_text(json.dumps(index))
    scanned = scan_scene(scene, root)
    assert scanned["readable"] == 0
    assert "scene_sha256" in scanned["error"]
