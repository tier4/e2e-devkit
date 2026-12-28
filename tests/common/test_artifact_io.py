"""The one reader and the one writer every report path shares.

These tests pin the properties the atomic writer has to keep, and the leniency the readers owe
a dashboard rendering a run that died mid-write.
"""

from __future__ import annotations

import json
import os
import stat
from datetime import date
from pathlib import Path

import numpy as np
import pytest
import torch

from e2e_devkit.common.artifact_io import (
    atomic_file,
    directory_sha256,
    fingerprint,
    json_value,
    portable_value,
    published_mode,
    read_config,
    read_csv_rows,
    read_mapping,
    write_bytes_atomic,
    write_csv_atomic,
    write_json_atomic,
    write_npz_atomic,
    write_text_atomic,
)
from e2e_devkit.common.errors import DevkitError
from e2e_devkit.data.t4.sensors.pack_writers import write_lidar_pack


class TestWriteJsonAtomic:
    def test_writes_sorted_json_with_a_trailing_newline(self, tmp_path):
        path = write_json_atomic(tmp_path / "nested" / "run.json", {"b": 1, "a": 2})
        text = path.read_text(encoding="utf-8")
        assert text.endswith("\n") and text.index('"a"') < text.index('"b"')
        assert json.loads(text) == {"a": 2, "b": 1}

    def test_leaves_no_temporary_behind(self, tmp_path):
        write_json_atomic(tmp_path / "run.json", {"a": 1})
        assert [p.name for p in tmp_path.iterdir()] == ["run.json"]

    def test_a_failed_write_leaves_neither_file_nor_temporary(self, tmp_path):
        # allow_nan=False is how the rollout artifacts refuse a non-finite
        # number; the failure must not leave a temporary lying next to the
        # destination for a later reader to trip over.
        with pytest.raises(ValueError):
            write_json_atomic(tmp_path / "run.json", {"a": float("nan")}, allow_nan=False)
        assert list(tmp_path.iterdir()) == []

    def test_nan_is_allowed_by_default(self, tmp_path):
        # Metrics legitimately carry NaN for "no value"; only the artifact path
        # treats it as a bug.
        path = write_json_atomic(tmp_path / "metrics.json", {"score": float("nan")})
        assert "NaN" in path.read_text(encoding="utf-8")

    def test_replacing_an_existing_report_is_one_step(self, tmp_path):
        path = tmp_path / "run.json"
        write_json_atomic(path, {"generation": 1})
        write_json_atomic(path, {"generation": 2})
        assert json.loads(path.read_text(encoding="utf-8")) == {"generation": 2}

    def test_two_writers_of_one_path_do_not_share_a_temporary(self, tmp_path, monkeypatch):
        """A temporary named without the pid would be shared by writers of one path.

        Two ranks writing the same report would then use the same temporary
        path, and one could unlink or overwrite the other's half-written file.
        """
        names = []
        real_open = os.open

        def recording_open(path, flags, *args):
            names.append(str(path))
            return real_open(path, flags, *args)

        monkeypatch.setattr(os, "open", recording_open)
        write_json_atomic(tmp_path / "run.json", {"a": 1})
        write_json_atomic(tmp_path / "run.json", {"a": 2})
        assert len(set(names)) == 2


def test_write_bytes_atomic_preserves_binary_payload(tmp_path):
    path = write_bytes_atomic(tmp_path / "nested" / "artifact.bin", b"\x00\xff")
    assert path.read_bytes() == b"\x00\xff"


def test_write_npz_atomic_preserves_arrays_and_leaves_no_temporary(tmp_path):
    import numpy as np

    path = write_npz_atomic(
        tmp_path / "nested" / "features.npz",
        {"values": np.arange(3, dtype=np.float32)},
    )

    with np.load(path, allow_pickle=False) as archive:
        np.testing.assert_array_equal(archive["values"], [0.0, 1.0, 2.0])
    assert list(path.parent.glob(".*")) == []


def test_write_text_atomic_preserves_encoding_and_leaves_no_temporary(tmp_path):
    path = write_text_atomic(tmp_path / "nested" / "report.html", "日本語\n")

    assert path.read_text(encoding="utf-8") == "日本語\n"
    assert list(path.parent.glob(".*")) == []


def test_write_csv_atomic_quotes_values_and_leaves_no_temporary(tmp_path):
    path = write_csv_atomic(
        tmp_path / "nested" / "failures.csv",
        ["token", "error"],
        [("scene@1", 'bad, "input"\nline 2')],
    )
    assert read_csv_rows(path) == [{"token": "scene@1", "error": 'bad, "input"\nline 2'}]
    assert list(path.parent.glob(".*")) == []


class TestReadMapping:
    def test_reads_an_object(self, tmp_path):
        path = tmp_path / "run.json"
        path.write_text(json.dumps({"status": "completed"}), encoding="utf-8")
        assert read_mapping(path) == {"status": "completed"}

    def test_a_missing_file_is_absent_not_fatal(self, tmp_path):
        assert read_mapping(tmp_path / "nothing.json") == {}

    def test_a_truncated_file_is_absent_not_fatal(self, tmp_path):
        # What a run killed mid-write leaves behind.  A dashboard renders the
        # panels that are fine rather than refusing the whole report.
        path = tmp_path / "run.json"
        path.write_text('{"status": "comple', encoding="utf-8")
        assert read_mapping(path) == {}

    def test_a_non_object_is_absent(self, tmp_path):
        path = tmp_path / "run.json"
        path.write_text("[1, 2]", encoding="utf-8")
        assert read_mapping(path) == {}

    def test_invalid_utf8_is_absent(self, tmp_path):
        path = tmp_path / "run.json"
        path.write_bytes(b"\xff")
        assert read_mapping(path) == {}

    def test_the_default_is_returned_instead(self, tmp_path):
        sentinel = {"status": "unknown"}
        assert read_mapping(tmp_path / "nothing.json", default=sentinel) is sentinel


class TestReadCsvRows:
    def test_reads_header_keyed_rows(self, tmp_path):
        path = tmp_path / "per_window.csv"
        path.write_text("token,score\na,1\nb,2\n", encoding="utf-8")
        assert read_csv_rows(path) == [
            {"token": "a", "score": "1"},
            {"token": "b", "score": "2"},
        ]

    def test_a_missing_file_is_no_rows(self, tmp_path):
        assert read_csv_rows(tmp_path / "nothing.csv") == []

    def test_a_header_only_file_is_no_rows(self, tmp_path):
        path = tmp_path / "per_window.csv"
        path.write_text("token,score\n", encoding="utf-8")
        assert read_csv_rows(path) == []

    def test_invalid_utf8_is_no_rows(self, tmp_path):
        path = tmp_path / "per_window.csv"
        path.write_bytes(b"token\xffscore\n")
        assert read_csv_rows(path) == []


class TestPortableValue:
    """The tolerant coercion, for records a run writes about itself."""

    def test_arrays_and_nested_containers_become_data(self):
        import numpy as np

        value = {"poses": np.zeros((2, 2)), "labels": ("a", "b"), "n": 3}
        assert portable_value(value) == {
            "poses": [[0.0, 0.0], [0.0, 0.0]],
            "labels": ["a", "b"],
            "n": 3,
        }

    def test_an_object_with_as_dict_is_asked(self):
        class Report:
            def as_dict(self):
                return {"status": "completed"}

        assert portable_value(Report()) == {"status": "completed"}

    def test_a_plain_object_is_walked(self):
        class State:
            def __init__(self):
                self.x = 1.0

        assert portable_value(State()) == {"x": 1.0}

    def test_an_unknown_type_is_described_not_dropped(self):
        # A set of task ids is the realistic case: JSON has no set, and a record
        # that stringifies the field beats one that omits it.
        assert portable_value({"a"}) == str({"a"})


class TestJsonValue:
    """The strict coercion, for documents a reader parses back."""

    def test_nested_containers_pass_through(self):
        assert json_value({"a": [1, 2]}, what="configuration value") == {"a": [1, 2]}

    def test_an_unknown_type_is_an_error_naming_the_caller(self):
        with pytest.raises(TypeError, match="configuration value is not JSON serializable"):
            json_value(object(), what="configuration value")

    def test_non_finite_floats_pass_unless_refused(self):
        assert json_value(float("inf"), what="metric") == float("inf")
        with pytest.raises(ValueError, match="submission metadata must not"):
            json_value(float("nan"), what="submission metadata", require_finite=True)

    def test_the_refusal_reaches_into_containers(self):
        with pytest.raises(
            ValueError, match="submission metadata.scores must not contain non-finite"
        ):
            json_value(
                {"scores": [1.0, float("nan")]}, what="submission metadata", require_finite=True
            )


class TestFingerprint:
    def test_a_config_of_plain_values_keeps_its_fingerprint(self):
        """Stored run and scoring identities are compared across devkit versions."""
        value = {
            "b": [1, 2.5, "x", None, True],
            "a": {"path": Path("a/b.json"), "day": date(2026, 1, 2)},
        }
        assert (
            fingerprint(value) == "54cc3bc86c1e92696951943b49966b6fff71cd20d6b8d86494b5f633fb97f85b"
        )

    @pytest.mark.parametrize("values", [np.arange(5000.0), torch.arange(5000.0)])
    def test_every_value_of_a_large_array_counts(self, values):
        other = values + 0
        other[2500] = -1
        assert fingerprint({"x": values}) != fingerprint({"x": other})

    def test_numpy_scalars_and_arrays_are_the_values_they_hold(self):
        held = [np.int32(3), np.float32(0.5), np.bool_(True), np.arange(3)]
        assert fingerprint(held) == fingerprint([3, 0.5, True, [0, 1, 2]])

    @pytest.mark.parametrize("value", [{"a", "b"}, object()])
    def test_a_value_without_a_stable_text_is_refused(self, value):
        with pytest.raises(TypeError, match="cannot fingerprint"):
            fingerprint({"x": value})


def test_a_directory_digest_covers_nested_files_and_their_names(tmp_path):
    weights = tmp_path / "shards" / "weights"
    weights.parent.mkdir()
    weights.write_bytes(b"one")
    (tmp_path / "config.json").write_text("{}")
    before = directory_sha256(tmp_path)

    weights.write_bytes(b"two")
    changed = directory_sha256(tmp_path)
    assert changed != before

    weights.rename(weights.with_name("other"))
    assert directory_sha256(tmp_path) != changed


def test_atomic_writes_publish_at_664(tmp_path) -> None:
    previous = os.umask(0o002)
    try:
        with atomic_file(tmp_path / "blob.bin", mode="wb") as handle:
            handle.write(b"x")
        write_text_atomic(tmp_path / "list.json", "{}")
        write_lidar_pack(tmp_path / "frames.pack", [np.zeros((2, 5), np.float32)])
    finally:
        os.umask(previous)
    for name in ("blob.bin", "list.json", "frames.pack"):
        assert stat.S_IMODE((tmp_path / name).stat().st_mode) == 0o664, name


class TestReadConfig:
    @pytest.mark.parametrize(
        ("name", "text", "message"),
        [
            (
                "a.yaml",
                "batch_size: 8\nbatch_size: 64\n",
                r"'batch_size' is given twice \(line 2\)",
            ),
            ("b.yaml", "input:\n  path: a\n  'path': b\n", r"'path' is given twice \(line 3\)"),
            ("c.json", '{"input": {"path": "a", "path": "b"}}', "'path' is given twice"),
        ],
    )
    def test_a_key_given_twice_is_refused(self, tmp_path, name, text, message):
        path = tmp_path / name
        path.write_text(text)
        with pytest.raises(DevkitError, match=f"{name}: key {message}"):
            read_config(path)

    def test_a_merged_key_may_be_overridden(self, tmp_path):
        path = tmp_path / "a.yaml"
        path.write_text("base: &base {a: 1, b: 2}\nrun:\n  <<: *base\n  b: 3\n")
        assert read_config(path)["run"] == {"a": 1, "b": 3}


@pytest.mark.parametrize("mask", [0o002, 0o022, 0o077])
def test_published_mode_reads_the_umask_without_changing_it(monkeypatch, mask) -> None:
    """A umask changed even briefly lets another thread create a world-writable file."""
    previous = os.umask(mask)
    try:
        monkeypatch.setattr(os, "umask", lambda _: pytest.fail("the umask was changed"))
        assert published_mode() == 0o664 & ~mask
        assert published_mode(0o775) == 0o775 & ~mask
    finally:
        monkeypatch.undo()
        os.umask(previous)


def test_published_mode_refuses_a_linux_without_the_umask_line(monkeypatch) -> None:
    """Linux before 4.7 has the file but not the line."""
    monkeypatch.setattr(Path, "read_bytes", lambda _: b"Name:\tpython\n")
    with pytest.raises(DevkitError, match="/proc/self/status has no Umask line"):
        published_mode()


def test_published_mode_names_what_stopped_the_read(monkeypatch) -> None:
    """The file is there, but the process has no file descriptor left to open it."""

    def no_descriptor_left(_):
        raise OSError(24, "Too many open files")

    monkeypatch.setattr(Path, "read_bytes", no_descriptor_left)
    with pytest.raises(DevkitError, match="/proc/self/status.*Too many open files"):
        published_mode()
