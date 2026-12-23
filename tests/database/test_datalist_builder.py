"""Library builds preserve the CLI's selection and manifest contract; what a build accepts and records.

What a data-list build accepts and records: the camera and tag settings, the presence
gate of one scene, centre pairs and the window's temporal surface."""

from __future__ import annotations

import hashlib
from dataclasses import replace

import numpy as np
import pytest

from e2e_devkit.cli.datalist import build
from e2e_devkit.data.t4.stored import StoredScene
from e2e_devkit.data.t4.temporal import TemporalSpec
from e2e_devkit.database.catalog import gates
from e2e_devkit.database.catalog import selection as datalist_builder
from e2e_devkit.database.catalog.build import build as build_catalog
from e2e_devkit.database.catalog.centers import camera_step_offsets
from e2e_devkit.database.catalog.datalist import _tag_filter, build_catalog_data_list
from e2e_devkit.database.catalog.selection import (
    DataListBuildConfig,
    DataListBuildError,
    camera_requirements,
)
from tests.fixtures.cli import datalist_args
from tests.fixtures.cli import datalist_args as parse_args
from tests.fixtures.scene import N_FRAMES, edit_recording, make_scene, store_the_map


def _goal_at_frame(frame: int):
    """An ``edit_recording`` edit moving the goal onto the route at the ego's place."""

    def edit(scene):
        goal = np.eye(4)
        goal[:2, 3] = (0.5 * frame, 0.0)
        scene.goal_poses_3d = np.tile(goal, (N_FRAMES, 1, 1))
        # A route started far behind: route_start exists and is false on every frame.
        start = np.eye(4)
        start[0, 3] = -1000.0
        scene.start_poses_3d = np.tile(start, (N_FRAMES, 1, 1))
        return scene

    return edit


@pytest.mark.parametrize(
    "settings, flags",
    [
        ({}, []),
        (
            {"max_scenes": 1, "limit_per_scene": 5, "center_pair_period": 4, "center_stride": 2},
            [
                "--max-scenes",
                "1",
                "--limit-per-scene",
                "5",
                "--center-pair-period",
                "4",
                "--center-stride",
                "2",
            ],
        ),
        (
            {"annotations": "future", "require_lidar_steps": [-1, -6, -11]},
            ["--annotations", "future", "--require-lidar-steps", "-1", "-6", "-11"],
        ),
        (
            {
                "require_camera_steps": "history",
                "require_cameras": [],
                "drop_route_start_waits": True,
                "drop_green_light_waits": True,
                "drop_post_goal": True,
                "max_ego_accel": 10.0,
            },
            [
                "--require-camera-steps",
                "history",
                "--require-cameras",
                "none",
                "--drop-route-start-waits",
                "--drop-green-light-waits",
                "--drop-post-goal",
                "--max-ego-accel",
                "10",
            ],
        ),
    ],
)
def test_library_and_command_builds_agree(tmp_path, settings, flags):
    root = tmp_path / "root"
    scenes = [make_scene(root, name=name) for name in ("scene-z", "scene-a")]
    for scene in scenes:
        # A goal the ego reaches 15 frames before the end, so post_goal is part-true
        # and the drop flags have something to drop.
        store_the_map(scene, root)
        edit_recording(scene, _goal_at_frame(N_FRAMES - 15))
        stored = StoredScene(scene, scene.relative_to(root).as_posix())
        facts = gates.scene_facts(stored)
        assert 0 < gates.post_goal(facts).sum() < N_FRAMES
        route_start = gates.route_start(facts)
        assert route_start is None or not route_start.any()
        stored.close()

    catalog = tmp_path / "catalog"
    build_catalog(root, catalog, workers=1, globs=["fleet/*/*/*"])
    config = DataListBuildConfig(
        camera_names=("none",),
        temporal=TemporalSpec(history_seconds=1, future_seconds=0.3),
        purpose="validation",
        **settings,
    )
    common = [
        "--output",
        str(tmp_path / "unused.json"),
        "--camera-names",
        "none",
        "--history-seconds",
        "1",
        "--future-seconds",
        ".3",
        "--purpose",
        "validation",
        "--catalog",
        str(catalog),
        *flags,
    ]
    indexed = build_catalog_data_list(str(catalog), config, workers=1)
    assert indexed.scene_dirs[0].endswith("scene-a")
    expected = build(parse_args(common))
    assert list(indexed) == list(expected)
    assert indexed.manifest == expected.manifest
    assert not (tmp_path / "unused.json").exists()


SEQUENCE_VALUES = {
    "camera_names": ("none",),
    "require_cameras": ("CAM_FRONT",),
    "require_lidar_steps": (-1,),
    "include_tags": ("event:cut_in",),
    "exclude_tags": ("event:park",),
}


@pytest.mark.parametrize("field", SEQUENCE_VALUES)
@pytest.mark.parametrize("value", ["scalar", b"scalar"])
def test_sequence_options_reject_strings(field, value):
    options = {"camera_names": ["none"], field: value}
    with pytest.raises(ValueError, match=f"{field} must be a sequence, not a string"):
        DataListBuildConfig(**options)


@pytest.mark.parametrize("field, values", SEQUENCE_VALUES.items())
def test_sequence_options_store_tuples_as_lists(field, values):
    config = DataListBuildConfig(**{"camera_names": ["none"], field: values})

    assert isinstance(getattr(config, field), list)
    assert getattr(config, field) == list(values)


@pytest.mark.parametrize("field", ["purpose", "require_camera_steps", "annotations", "tag_scope"])
def test_library_validates_choices_previously_checked_by_argparse(field):
    config = DataListBuildConfig(camera_names=["none"])
    with pytest.raises(ValueError, match=field):
        replace(config, **{field: "invalid"})


def test_a_hold_out_list_drops_its_scenes_and_is_recorded(tmp_path):
    root = tmp_path / "root"
    for name in ("scene-a", "scene-b"):
        make_scene(root, name=name)
    catalog = tmp_path / "catalog"
    build_catalog(root, catalog, workers=1, globs=["fleet/*/*/*"])
    config = DataListBuildConfig(camera_names=["none"])
    everything = build_catalog_data_list(str(catalog), config)
    assert len(everything.scene_dirs) == 2
    held = tmp_path / "validation.json"
    everything.filtered(scene_dirs=everything.scene_dirs[:1]).write(held, tool="test")

    rest = build_catalog_data_list(str(catalog), config, hold_out=[held])

    assert rest.scene_dirs == everything.scene_dirs[1:]
    (slot,) = rest.manifest["runtime_filter"]["catalog"]["passes"]
    assert slot["hold_out"] == [
        {"path": str(held.resolve()), "sha256": hashlib.sha256(held.read_bytes()).hexdigest()}
    ]


def test_a_camera_no_scene_records_is_refused_before_the_scan(tmp_path):
    root = tmp_path / "root"
    make_scene(root)
    catalog = tmp_path / "catalog"
    build_catalog(root, catalog, workers=1, globs=["fleet/*/*/*"])
    config = DataListBuildConfig(camera_names=["CAM_FRONT", "CAM_NOWHERE"])
    with pytest.raises(DataListBuildError, match="CAM_NOWHERE"):
        build_catalog_data_list(str(catalog), config)
    assert len(
        build_catalog_data_list(
            str(catalog), replace(config, camera_names=["CAM_FRONT"], require_cameras=["none"])
        )
    )


def test_candidate_rows_carry_their_own_sweep_and_the_required_ones(tmp_path):
    import numpy as np

    from e2e_devkit.data.t4.stored import StoredScene
    from e2e_devkit.database.catalog.selection import candidate_rows
    from tests.fixtures.scene import edit_recording, make_scene

    scene = make_scene(tmp_path)

    def drop(stored):
        stored.lidar = [None if i in (10, 11) else s for i, s in enumerate(stored.lidar)]
        stored.frame_indices = np.cumsum([s is not None for s in stored.lidar]) - 1
        return stored

    edit_recording(scene, drop)
    stored = StoredScene(scene, "scene")
    rows = candidate_rows(stored, history=3, future=2)
    assert rows[0] == 2 and 9 in rows and 10 not in rows and 11 not in rows and 12 in rows
    stepped = candidate_rows(stored, history=3, future=2, lidar_steps=(-1, -2))
    assert 12 not in stepped and 13 in stepped  # row 12's previous row has no sweep


def test_a_centre_without_recorded_ego_dynamics_is_not_listed(tmp_path):
    """A row without velocity, acceleration, yaw rate or steering reads as zeros for a planner,
    so no list holds it; the catalog counts what it dropped."""
    root = tmp_path / "root"
    scene = make_scene(root)
    config = DataListBuildConfig(
        camera_names=("none",), temporal=TemporalSpec(history_seconds=0.3, future_seconds=0.3)
    )

    def listed():
        catalog = tmp_path / f"catalog-{len(list(tmp_path.glob('catalog-*')))}"
        build_catalog(root, catalog, workers=1, globs=["fleet/*/*/*"])
        return build_catalog_data_list(str(catalog), config)

    whole = listed()
    masked = {8, 13, 28}
    assert masked <= {frame for _, frame in whole.rows}

    def mask(recording):
        velocities = np.ma.array(recording.ego.velocities_3d)
        velocities[sorted(masked)] = np.ma.masked
        recording.ego.velocities_3d = velocities
        return recording

    edit_recording(scene, mask)
    rest = listed()

    kept = {frame for _, frame in rest.rows}
    assert not masked & kept
    assert {frame for _, frame in whole.rows} - kept == masked
    assert rest.manifest["filter"]["rows_dropped_by_unrecorded_dynamics"] == len(masked)


def _args(tmp_path, *extra):
    return datalist_args(
        ["--catalog", str(tmp_path / "c"), "--output", str(tmp_path / "o.json"), *extra]
    )


class TestRequiredArguments:
    def test_the_catalog_and_the_register_are_required(self, tmp_path):
        with pytest.raises(SystemExit):
            datalist_args(["--output", "o.json", "--camera-names", "none"])
        with pytest.raises(SystemExit):
            datalist_args(["--catalog", "c", "--output", "o.json"])


class TestCameraNames:
    def test_none_is_the_empty_register_and_names_are_upper_cased_in_order(self):
        assert camera_requirements(DataListBuildConfig(camera_names=["none"])) == ([], [])
        config = DataListBuildConfig(camera_names=["cam_front", "CAM_BACK"])
        assert camera_requirements(config) == (["CAM_FRONT", "CAM_BACK"], ["CAM_FRONT", "CAM_BACK"])

    def test_require_cameras_narrows_or_empties_the_gate(self):
        config = DataListBuildConfig(
            camera_names=["CAM_FRONT", "CAM_BACK"], require_cameras=["CAM_FRONT"]
        )
        assert camera_requirements(config) == (["CAM_FRONT", "CAM_BACK"], ["CAM_FRONT"])
        config = DataListBuildConfig(camera_names=["CAM_FRONT"], require_cameras=["none"])
        assert camera_requirements(config) == (["CAM_FRONT"], [])


class TestTags:
    def test_the_flags_become_the_catalog_filter(self, tmp_path):
        args = _args(
            tmp_path, "--camera-names", "none", "--include-tag", "event:cut_in",
            "--include-tag", "curation_status:whitelist", "--exclude-tag", "event:u_turn",
        )  # fmt: skip
        config = DataListBuildConfig(
            camera_names=args.camera_names,
            include_tags=args.include_tag,
            exclude_tags=args.exclude_tag,
        )
        assert _tag_filter(config) == {
            "include": ["event:cut_in", "curation_status:whitelist"],
            "exclude": ["event:u_turn"],
        }

    def test_no_tag_flags_means_no_filter_at_all(self, tmp_path):
        args = _args(tmp_path, "--camera-names", "none")
        assert _tag_filter(DataListBuildConfig(camera_names=args.camera_names)) is None

    def test_a_tag_must_be_key_value(self):
        with pytest.raises(ValueError, match="KEY:VALUE"):
            DataListBuildConfig(camera_names=["none"], include_tags=["cut_in"])

    def test_the_scope_defaults_to_the_centre_frame(self, tmp_path):
        """``window`` and ``current`` select different lists off one catalog, so a default
        that drifted would change every list built without the flag."""
        assert _args(tmp_path, "--camera-names", "none").tag_scope == "current"

    def test_a_scope_nothing_implements_is_refused_at_the_command_line(self, tmp_path, capsys):
        with pytest.raises(SystemExit):
            _args(tmp_path, "--camera-names", "none", "--tag-scope", "planning")
        assert "invalid choice" in capsys.readouterr().err


class TestPresenceGate:
    """The per-window half of the gate, on a fabricated Scene with constructed holes.

    Real scenes rarely drop a surround frame, so the row-level rule needs a
    constructed case: without one, "no rows dropped" reads the same whether the
    gate works or does nothing at all.
    The window (31 history, 80 future) leaves two stride-5 centres in the
    fixture's 119 rows: 30 and 35.
    """

    RELATIVE = "fleet/vehicle-a/2026-01-01/scene-000"

    @staticmethod
    def _scene(tmp_path, holes):
        """A fixture scene whose ``(row, camera)`` ``holes`` record no image."""
        from t4scene.data.camera import Cameras

        from tests.fixtures.scene import edit_recording, make_scene

        scene = make_scene(tmp_path / "root")
        for name in ("CAM_FRONT", "CAM_BACK"):
            (scene / "data" / name).mkdir()

        def edit(recorded):
            recorded.cameras = [
                Cameras({n: c for n, c in cams.cameras.items() if (row, n) not in holes})
                for row, cams in enumerate(recorded.cameras)
            ]
            return recorded

        edit_recording(scene, edit)
        return scene

    def _select(self, scene, required, *, history=False):
        """:param history: build the list for an agent that reads a camera at
        every history step, rather than at the current frame only.
        :return: ``(rows, dropped)``."""
        from e2e_devkit.data.t4.stored import SensorRequest

        config = DataListBuildConfig(
            camera_names=["none"],
            limit_per_scene=None,
            center_stride=5,
            center_pair_period=None,
            # A hand-made trajectory-free scene tests the CAMERA gate; 0 leaves the
            # ego-discontinuity gate out of the way.
            max_ego_accel=0.0,
        )
        steps = tuple(range(-30, 1)) if history else (0,)
        sensors = SensorRequest(cameras=dict.fromkeys(("CAM_FRONT", "CAM_BACK"), steps))
        dropped = datalist_builder.initial_drop_counts()
        rows, error = datalist_builder.select_scene(
            scene, self.RELATIVE, config, sensors, required, 31, 80, dropped=dropped
        )
        assert error is None
        return rows, dropped

    def test_a_window_missing_a_required_frame_is_dropped(self, tmp_path):
        # CAM_BACK at the first centre; indexed by name, not by its column in the Scene
        scene = self._scene(tmp_path, {(30, "CAM_BACK")})
        rows, dropped = self._select(scene, ["CAM_FRONT", "CAM_BACK"])
        assert rows == [(self.RELATIVE, 35)]
        assert dropped["rows_dropped_by_camera"] == 1

    def test_a_camera_nobody_required_does_not_drop_the_window(self, tmp_path):
        # CAM_BACK absent, but only CAM_FRONT required
        scene = self._scene(tmp_path, {(30, "CAM_BACK")})
        rows, dropped = self._select(scene, ["CAM_FRONT"])
        assert len(rows) == 2
        assert dropped["rows_dropped_by_camera"] == 0

    def test_a_centre_only_list_ignores_a_hole_in_the_history(self, tmp_path):
        # Both centres carry their own image; row 2 does not.  An agent that
        # reads only the current frame never opens row 2, so requiring an
        # image there would drop a window for a file it would not have touched.
        scene = self._scene(tmp_path, {(2, "CAM_FRONT")})
        rows, dropped = self._select(scene, ["CAM_FRONT", "CAM_BACK"])
        assert len(rows) == 2
        assert dropped["rows_dropped_by_camera"] == 0

    def test_a_history_list_drops_the_same_window(self, tmp_path):
        # Same hole, and now it matters: the window centred on 30 spans rows
        # 0..30, ``read_cameras`` is called for every one of them, and row 2
        # would hand the agent image=None.  Centre 35 spans 5..35 and misses the
        # hole, so it survives -- the gate is per window, not per scene.
        scene = self._scene(tmp_path, {(2, "CAM_FRONT")})
        rows, dropped = self._select(scene, ["CAM_FRONT", "CAM_BACK"], history=True)
        assert rows == [(self.RELATIVE, 35)]
        assert dropped["rows_dropped_by_camera"] == 1

    def test_the_offsets_come_from_the_request_not_from_the_window(self):
        from e2e_devkit.data.t4.stored import SensorRequest

        slots = {"CAM_FRONT": 3, "CAM_BACK": 0}
        centre_only = camera_step_offsets(
            SensorRequest(cameras={"CAM_FRONT": [0]}), ["CAM_FRONT"], slots
        )
        assert centre_only == {3: [0]}
        # A request naming its own steps is followed literally, which is what
        # makes the gate track SensorRequest rather than restate it.
        picked = camera_step_offsets(
            SensorRequest(cameras={"CAM_FRONT": [-5, 0]}), ["CAM_FRONT"], slots
        )
        assert picked == {3: [-5, 0]}
        # Required but not decoded: check the current frame without loading its payload.
        assert camera_step_offsets(
            SensorRequest(cameras={"CAM_FRONT": [0]}), ["CAM_BACK"], slots
        ) == {0: [0]}


class TestCenterPairs:
    """``--center-pair-period`` keeps pairs, and reads adjacency off the centres' rows."""

    def test_pairs_shrink_the_list_by_half_the_period(self):
        rows = [5 * index for index in range(20)]
        assert datalist_builder.center_pairs(rows, period=10, stride=5) == [0, 5, 50, 55]

    def test_a_first_centre_whose_successor_was_dropped_stays_unpaired(self):
        # The gap and camera gates leave holes, so the row after a kept centre
        # is not always one stride later; pairing it anyway would hand extended
        # comfort a predecessor from the wrong planning cycle.
        assert datalist_builder.center_pairs([0, 25, 30], period=10, stride=5) == [0]

    def test_a_period_below_two_cannot_hold_a_pair(self):
        with pytest.raises(ValueError):
            datalist_builder.center_pairs([0], period=1, stride=5)

    def test_a_missing_sweep_between_two_centres_does_not_split_their_pair(self, tmp_path):
        """Rows 4 and 5 have no sweep, so the centres at rows 2 and 7 are LiDAR frames 2 and
        5; a list names them by row, one stride (five rows) apart."""
        from e2e_devkit.data.t4.stored import NO_SENSORS
        from tests.fixtures.scene import edit_recording, make_scene

        def drop(stored):
            stored.lidar = [None if i in (4, 5) else s for i, s in enumerate(stored.lidar)]
            stored.frame_indices = np.cumsum([s is not None for s in stored.lidar]) - 1
            return stored

        scene = make_scene(tmp_path)
        edit_recording(scene, drop)
        config = DataListBuildConfig(
            camera_names=["none"],
            limit_per_scene=None,
            center_stride=5,
            center_pair_period=4,
            max_ego_accel=0.0,
        )
        rows, error = datalist_builder.select_scene(scene, "scene", config, NO_SENSORS, [], 3, 2)
        assert error is None
        assert [row for _, row in rows][:4] == [2, 7, 22, 27]

    def test_a_list_restrides_on_scene_rows_when_the_scene_misses_sweeps(self, tmp_path):
        """A Scene without sweeps at rows 1 and 4-5, built at stride 5 and thinned to 10 at
        load time: the centres stay rows of the Scene, ten apart, and the check that the
        list's grid fits its history origin counts rows, not LiDAR frames."""
        from e2e_devkit.database.catalog.build import build as build_catalog
        from e2e_devkit.database.catalog.datalist import build_catalog_data_list
        from tests.fixtures.scene import edit_recording, make_scene

        def drop(stored):
            stored.lidar = [None if i in (1, 4, 5) else s for i, s in enumerate(stored.lidar)]
            stored.frame_indices = np.cumsum([s is not None for s in stored.lidar]) - 1
            return stored

        root = tmp_path / "root"
        edit_recording(make_scene(root), drop)
        build_catalog(root, tmp_path / "cat", workers=1, globs=["fleet/*/*/*"])
        config = DataListBuildConfig(
            camera_names=("none",),
            temporal=TemporalSpec(history_seconds=0.3, future_seconds=0.3),
            center_stride=5,
            limit_per_scene=None,
            max_ego_accel=0.0,
        )
        built = build_catalog_data_list(str(tmp_path / "cat"), config)
        centres = [row for _, row in built]
        assert centres[:3] == [3, 8, 13]  # rows: the LiDAR frames there would be 1, 4, 9
        thinned = [row for _, row in built.with_center_stride(10)]
        assert thinned == centres[::2]
        assert set(np.diff(thinned)) == {10}


class TestScenePolicies:
    """What one scene's selection records, and what it lets fail."""

    HISTORY, FUTURE = 3, 2

    def _select(self, scene, **settings):
        from e2e_devkit.data.t4.stored import NO_SENSORS

        config = DataListBuildConfig(
            camera_names=["none"],
            limit_per_scene=None,
            center_stride=1,
            center_pair_period=None,
            max_ego_accel=0.0,
            **settings,
        )
        dropped = datalist_builder.initial_drop_counts()
        rows, error = datalist_builder.select_scene(
            scene, "scene", config, NO_SENSORS, [], self.HISTORY, self.FUTURE, dropped=dropped
        )
        assert error is None
        return [frame for _, frame in rows], dropped

    def test_a_scene_without_annotations_is_skipped_when_the_list_needs_them(self, tmp_path):
        from tests.fixtures.scene import make_scene

        scene = make_scene(tmp_path, with_gt=False)
        assert self._select(scene)[0]
        for policy in ("current", "future"):
            frames, dropped = self._select(scene, annotations=policy)
            assert frames == []
            assert dropped["scene_without_annotations"] == 1

    def test_a_future_policy_drops_the_windows_whose_future_crosses_an_unrecorded_row(
        self, tmp_path
    ):
        from t4scene.data.objects import ObjectSequence

        from tests.fixtures.scene import edit_recording, make_scene

        scene = make_scene(tmp_path)

        def unrecorded(recorded):
            frames = [
                None if row == 25 else recorded.annotations.at(row)
                for row in range(len(recorded.timestamps_ns))
            ]
            recorded.annotations = ObjectSequence.from_frames(frames)
            return recorded

        edit_recording(scene, unrecorded)
        every = set(self._select(scene)[0])
        assert every - set(self._select(scene, annotations="current")[0]) == {25}
        # The centres at rows 23 and 24 read row 25 in their future.
        assert every - set(self._select(scene, annotations="future")[0]) == {23, 24, 25}

    def test_a_bug_in_a_gate_fails_the_build_instead_of_dropping_the_scene(
        self, tmp_path, monkeypatch
    ):
        from tests.fixtures.scene import make_scene

        def broken(*args, **kwargs):
            raise KeyError("a bug in a gate")

        monkeypatch.setattr(datalist_builder, "bad_transitions", broken)
        scene = make_scene(tmp_path)
        with pytest.raises(KeyError, match="a bug in a gate"):
            self._select(scene)

    def test_a_scene_that_does_not_open_is_counted_unreadable(self, tmp_path):
        from e2e_devkit.data.t4.stored import NO_SENSORS

        dropped = datalist_builder.initial_drop_counts()
        rows, error = datalist_builder.select_scene(
            tmp_path / "missing",
            "missing",
            DataListBuildConfig(camera_names=["none"]),
            NO_SENSORS,
            [],
            3,
            2,
            dropped=dropped,
        )
        assert rows == [] and error is not None
        assert dropped["scene_unreadable"] == 1


class TestRequiredLidarSteps:
    def test_a_step_outside_the_requested_history_is_refused(self):
        spec = TemporalSpec(history_seconds=1, future_seconds=0.3)
        history = spec.history_span + 1
        for step in (0, -history - 1):
            config = DataListBuildConfig(
                camera_names=["none"], temporal=spec, require_lidar_steps=[step]
            )
            with pytest.raises(ValueError, match="inside the requested history"):
                assert config.history_frames
        config = DataListBuildConfig(
            camera_names=["none"], temporal=spec, require_lidar_steps=[-1, -history]
        )
        assert config.history_frames == history


class TestTemporalSurface:
    """The window is specified at the model rate; a source window counts source frames.

    ``TemporalSpec`` owns that conversion, so the CLI cannot describe a window no
    spec produces -- which a raw frame count could.
    """

    @staticmethod
    def _spec(argv_extra):
        from e2e_devkit.data.t4.temporal import TemporalSpec

        args = datalist_args(
            [
                "--catalog",
                "/x",
                "--output",
                "o.json",
                "--camera-names",
                "none",
                *argv_extra,
            ]
        )
        return TemporalSpec(
            history_seconds=args.history_seconds,
            future_seconds=args.future_seconds,
            hz=args.hz,
        )

    def test_the_defaults_are_three_seconds_of_history_and_eight_of_future(self):
        spec = self._spec([])
        assert spec.history_span + 1 == 31
        assert spec.future_span == 80

    def test_a_span_off_the_rate_grid_is_refused(self):
        # At 2 Hz the grid is half a second, so 2.3 s has no whole-sample form.
        # A frame count would have been accepted and the window silently rounded.
        with pytest.raises(ValueError, match="grid"):
            self._spec(["--history-seconds", "2.3", "--hz", "2"])

    def test_the_source_span_does_not_depend_on_the_rate(self):
        # Three seconds of history is thirty source frames however densely the
        # window is read; only the sample count changes.
        assert self._spec(["--hz", "10"]).history_span == self._spec(["--hz", "5"]).history_span
        assert self._spec(["--hz", "10"]).past_frames != self._spec(["--hz", "5"]).past_frames
