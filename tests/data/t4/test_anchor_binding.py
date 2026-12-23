"""Indexed anchor lists preserve and verify the Dataset and recording content they selected."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any, Dict

import pytest

from e2e_devkit.data.t4.datalists import (
    SCENE_IDENTITY_KEY,
    AnchorDataList,
    load_data_list,
    scene_identity,
    verify_scene_identity,
)
from tests.fixtures.datalist import identified
from tests.fixtures.scene import edit_recording, make_scene

#: Two scenes under a real E2E subtree, so the subtree guard in
#: ``load_data_list`` does not reject the synthetic tree.
SCENES = (
    "fleet/vehicle-a/2026-01-01/scene-a",
    "fleet/vehicle-a/2026-01-01/scene-b",
)


def _write_scene(root: Path, scene: str) -> Path:
    """Lay down a fixture scene at ``root / scene``."""
    return make_scene(root, name=Path(scene).name)


def _mutate_index(root: Path, scene: str, **changes: Any) -> None:
    """Change fields of a scene's ``t4scene/manifest.json``, as a regeneration would."""
    path = root / scene / "t4scene" / "manifest.json"
    index = json.loads(path.read_text(encoding="utf-8"))
    for key, value in changes.items():
        if key == "frame_offset":
            index["lidar"]["frame_offset"] = value
        elif key in ("n_frames", "lidar_frames"):
            index["lidar"]["frames"] = value
        else:
            index["map"][key] = value
    path.write_text(json.dumps(index), encoding="utf-8")


def _identities(root: Path, scenes: tuple[str, ...] = SCENES) -> Dict[str, str]:
    return {scene: scene_identity(root / scene) for scene in scenes}


def _build_list(tmp_path: Path) -> AnchorDataList:
    """A two-scene list over a synthetic tree, with its identity recorded."""
    root = tmp_path / "t4_dataset"
    for scene in SCENES:
        _write_scene(root, scene)
    rows = [(scene, centre) for scene in SCENES for centre in (30, 35, 40)]
    return identified(root=root, rows=rows)


class TestWhatIsRecorded:
    """The Dataset binds content identities once for every selection."""

    def test_written_list_binds_the_dataset_without_repeating_scene_digests(self, tmp_path):
        from e2e_devkit.common.artifact_io import file_sha256

        data_list = _build_list(tmp_path)
        path = data_list.write(tmp_path / "list.json")
        document = json.loads(path.read_text())
        assert SCENE_IDENTITY_KEY not in document
        assert "root" not in document
        assert (path.parent / document["dataset_index"]).resolve() == data_list.dataset.path
        assert document["sha256"] == file_sha256(data_list.dataset.path)

    def test_the_file_repeats_no_scene_path(self, tmp_path):
        path = _build_list(tmp_path).write(tmp_path / "list.json")
        body = path.read_text()
        for scene in SCENES:
            assert body.count(f'"{scene}"') == 1

    def test_a_round_trip_resolves_the_same_recorded_identities(self, tmp_path):
        data_list = _build_list(tmp_path)
        path = data_list.write(tmp_path / "list.json")
        loaded = load_data_list(path)
        assert loaded.manifest[SCENE_IDENTITY_KEY] == data_list.manifest[SCENE_IDENTITY_KEY]


class TestVerifyNamesTheDriftedScene:
    """Both halves of the incident, on the tree the list points at."""

    def test_a_re_slice_names_the_scene(self, tmp_path):
        # The incident: same frame counts, 310 frames later.
        data_list = _build_list(tmp_path)
        _mutate_index(data_list.root, SCENES[0], frame_offset=310)

        drift = verify_scene_identity(data_list)
        assert len(drift) == 1
        assert SCENES[0] in drift[0] and "content_digest" in drift[0]

    def test_an_untouched_tree_reports_nothing(self, tmp_path):
        assert verify_scene_identity(_build_list(tmp_path)) == []

    def test_a_vanished_recording_is_reported(self, tmp_path):
        data_list = _build_list(tmp_path)
        shutil.rmtree(data_list.root / SCENES[1] / "t4scene")

        drift = verify_scene_identity(data_list)
        assert len(drift) == 1
        assert SCENES[1] in drift[0]
        assert "t4scene/ recording is gone or unreadable" in drift[0]

    def test_a_rewrite_that_changes_no_number_is_still_caught(self, tmp_path):
        data_list = _build_list(tmp_path)
        _mutate_index(data_list.root, SCENES[0], area_map_id="9999")

        drift = verify_scene_identity(data_list)
        assert len(drift) == 1
        assert "content_digest" in drift[0]

    def test_the_report_is_capped_and_says_how_many_drifted(self, tmp_path):
        data_list = _build_list(tmp_path)
        for scene in SCENES:
            _mutate_index(data_list.root, scene, frame_offset=310)

        drift = verify_scene_identity(data_list, max_report=1)
        assert len(drift) == 2
        assert drift[-1].startswith("... and 1 more")
        assert "2 of 2" in drift[-1]


class TestDatasetBinding:
    @pytest.mark.parametrize("field", ["dataset_index", "sha256"])
    def test_missing_binding_is_rejected(self, tmp_path, field):
        path = _build_list(tmp_path).write(tmp_path / "list.json")
        document = json.loads(path.read_text())
        del document[field]
        path.write_text(json.dumps(document))
        with pytest.raises(ValueError, match="dataset_index|index changed"):
            load_data_list(path)

    def test_changed_dataset_is_rejected_before_any_payload_is_opened(self, tmp_path):
        data_list = _build_list(tmp_path)
        path = data_list.write(tmp_path / "list.json")
        index = data_list.dataset.path
        document = json.loads(index.read_text())
        document["samples"][0]["tags"] = ["changed"]
        index.write_text(json.dumps(document))
        with pytest.raises(ValueError, match="index changed"):
            load_data_list(path)


class TestFilteredLists:
    """A subset carries the identity of the scenes it kept, and no others."""

    def test_a_filtered_list_writes_only_the_surviving_scenes(self, tmp_path):
        data_list = _build_list(tmp_path)
        kept = data_list.filtered(scene_dirs=[SCENES[1]])
        path = kept.write(tmp_path / "subset.json")

        document = json.loads(path.read_text(encoding="utf-8"))
        assert document["scenes"] == [SCENES[1]]
        assert SCENE_IDENTITY_KEY not in document
        assert load_data_list(path).manifest[SCENE_IDENTITY_KEY] == {
            SCENES[1]: data_list.manifest[SCENE_IDENTITY_KEY][SCENES[1]]
        }

    def test_the_subset_is_still_checkable(self, tmp_path):
        data_list = _build_list(tmp_path)
        path = data_list.filtered(scene_dirs=[SCENES[1]]).write(tmp_path / "subset.json")
        _mutate_index(data_list.root, SCENES[1], frame_offset=310)

        drift = verify_scene_identity(load_data_list(path))
        assert len(drift) == 1
        assert SCENES[1] in drift[0]


class TestTheRecordedContent:
    """``scene.pb`` carries the recorded traffic lights and everything else a
    reader trusts; rewriting it leaves ``manifest.json`` alone, so only the digest
    can see it."""

    @staticmethod
    def _rewrite(data_list: AnchorDataList) -> None:
        def shift(scene):
            scene.ego.velocities_3d = scene.ego.velocities_3d + 1.0
            return scene

        edit_recording(data_list.root / SCENES[0], shift)

    def test_rewriting_the_scene_without_touching_its_header_is_drift(self, tmp_path):
        data_list = _build_list(tmp_path)
        assert verify_scene_identity(data_list) == []
        self._rewrite(data_list)

        drift = verify_scene_identity(data_list)
        assert len(drift) == 1
        assert SCENES[0] in drift[0] and "content_digest" in drift[0]

    def test_a_scene_whose_payload_is_gone_is_drift(self, tmp_path):
        # The index states scene.pb's digest, so the digest reads only the index; the
        # Scene it states must still be there.
        data_list = _build_list(tmp_path)
        (data_list.root / SCENES[0] / "t4scene" / "scene.pb").unlink()

        drift = verify_scene_identity(data_list)
        assert len(drift) == 1
        assert SCENES[0] in drift[0] and "gone or unreadable" in drift[0]
