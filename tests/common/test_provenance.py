"""What a written artifact says about the devkit that wrote it.

A list records the glob, the gates and what each gate cost -- everything except
which revision produced it, which is the one fact needed to rebuild it.  These
tests hold the stamp to being unconditional: written by the tool, on the ordinary
path, without a flag.
"""

from __future__ import annotations

import json
import subprocess
from pathlib import Path

import pytest

from e2e_devkit.common import provenance
from e2e_devkit.common.errors import DevkitError
from e2e_devkit.data.t4.datalists import load_data_list
from tests.fixtures.datalist import identified

ROWS = [(f"fleet/vehicle-a/2025-12-24/scene-{i}", i) for i in range(3)]


class TestDevkitRevision:
    @pytest.mark.parametrize("status", ["", " M file.py\n", None])
    def test_status_failure_is_unknown_not_clean(self, monkeypatch, status):
        def run(command, **kwargs):
            if "--show-toplevel" in command:
                return subprocess.CompletedProcess(command, 0, str(provenance._DEVKIT_ROOT), "")
            if command[3] == "status":
                if status is None:
                    raise subprocess.TimeoutExpired(command, 10)
                return subprocess.CompletedProcess(command, 0, status, "")
            return subprocess.CompletedProcess(command, 0, "a" * 40, "")

        monkeypatch.setattr(subprocess, "run", run)
        revision = provenance.devkit_revision()
        assert revision["commit"] == "a" * 40
        assert revision["dirty"] is (None if status is None else bool(status))

    def test_it_identifies_the_working_tree_it_runs_from(self):
        # The devkit under test is a git checkout, so the lookup must land on a
        # real commit rather than the not-a-repository fallback.
        revision = provenance.devkit_revision()
        assert revision["commit"] and len(revision["commit"]) == 40
        assert revision["path"] == str(Path(provenance.__file__).resolve().parents[2])
        assert isinstance(revision["dirty"], bool)

    def test_an_archive_inside_another_repository_does_not_name_that_repository(
        self, monkeypatch, tmp_path
    ):
        # git answers with the enclosing repository's HEAD; that is not the devkit's commit.
        def run(command, **kwargs):
            out = str(tmp_path) if "--show-toplevel" in command else "b" * 40
            return subprocess.CompletedProcess(command, 0, out, "")

        monkeypatch.setattr(subprocess, "run", run)
        monkeypatch.delenv("T4E2E_DEVKIT_SHA", raising=False)
        archive = tmp_path / "exp" / "devkit"
        archive.mkdir(parents=True)
        assert provenance.devkit_revision(repository=archive)["commit"] is None
        monkeypatch.setenv("T4E2E_DEVKIT_SHA", "c" * 40)
        stated = provenance.devkit_revision(repository=archive)
        assert stated["commit"] == "c" * 40 and stated["dirty"] is None

    def test_a_tree_that_is_not_a_repository_reports_unknown_not_clean(self, tmp_path):
        # False would claim the code matches its commit.  There is no commit to
        # match, and a wheel install must not be reported as an undirty tree.
        revision = provenance.devkit_revision(repository=tmp_path)
        assert revision["commit"] is None
        assert revision["dirty"] is None
        assert revision["branch"] is None

    def test_a_missing_git_does_not_fail_the_build(self, monkeypatch):
        # Provenance records a build; it must never be what prevents one.
        def explode(*_args, **_kwargs):
            raise FileNotFoundError("git")

        monkeypatch.setattr(subprocess, "run", explode)
        assert provenance.devkit_revision()["commit"] is None

    def test_a_wedged_git_does_not_hang_the_build(self, monkeypatch):
        def timeout(*_args, **_kwargs):
            raise subprocess.TimeoutExpired(cmd="git", timeout=1)

        monkeypatch.setattr(subprocess, "run", timeout)
        assert provenance.devkit_revision()["commit"] is None


class TestBuildProvenance:
    def test_it_records_a_command_that_can_be_pasted_into_a_shell(self):
        record = provenance.build_provenance(
            tool="t4e2e datalist", argv=["t4e2e", "datalist", "--glob", "fleet/*/*/*"]
        )
        # The glob has to survive quoted, or the recorded command reproduces a
        # different build than the one that ran.
        assert record["command"] == "t4e2e datalist --glob 'fleet/*/*/*'"

    def test_the_timestamp_carries_an_offset(self):
        # Two lists built in two timezones have to be orderable against each
        # other, which a bare local timestamp is not.
        record = provenance.build_provenance(tool="t", argv=[])
        assert record["written_at"].endswith("+00:00")

    def test_it_is_json_serialisable(self):
        # It goes into a manifest, so anything unserialisable is a build that
        # dies at the write rather than a field that renders oddly.
        json.dumps(provenance.build_provenance(tool="t", argv=[]))

    def test_format_survives_a_devkit_it_could_not_resolve(self):
        record = provenance.build_provenance(tool="t", argv=[])
        record["devkit"] = {"commit": None, "branch": None, "dirty": None, "path": "/x"}
        assert "unknown" in provenance.format_provenance(record)


class TestEveryWrittenListIsStamped:
    def test_write_stamps_without_being_asked(self, tmp_path):
        out = identified(tmp_path, ROWS).write(tmp_path / "list.json")
        stamp = json.loads(out.read_text(encoding="utf-8"))["provenance"]
        assert stamp["devkit"]["commit"]
        assert stamp["tool"] == "e2e_devkit.T4DataList.write"

    def test_a_stamped_list_still_loads(self, tmp_path):
        # The loader validates the header, and the stamp is a manifest key: it must
        # round-trip.  An artifact that cannot be read back is worse than an
        # unattributable one.
        out = identified(tmp_path, ROWS).write(tmp_path / "list.json")
        assert load_data_list(out).manifest["provenance"]["devkit"]

    def test_a_rewritten_list_claims_this_run_and_keeps_the_parent(self, tmp_path):
        # A sublist that reports its parent's revision is the misattribution the
        # stamp exists to prevent -- but the parent's gates produced these rows,
        # so the chain is kept rather than dropped.
        first = identified(tmp_path, ROWS).write(tmp_path / "a.json")
        parent = json.loads(first.read_text(encoding="utf-8"))["provenance"]

        reloaded = load_data_list(first)
        second = reloaded.write(tmp_path / "b.json", tool="t4e2e slice")
        child = json.loads(second.read_text(encoding="utf-8"))["provenance"]

        assert child["tool"] == "t4e2e slice"
        assert child["derived_from"]["written_at"] == parent["written_at"]
        assert "derived_from" not in child["derived_from"]

    def test_an_explicit_stamp_is_not_overwritten(self, tmp_path):
        # The CLI resolves provenance before the build so the sidecar header can
        # go down first, then hands the same record to the write.  The list and
        # its log must not disagree about when the build started.
        record = provenance.build_provenance(tool="caller", argv=[])
        out = identified(tmp_path, ROWS).write(tmp_path / "l.json", provenance=record)
        assert json.loads(out.read_text(encoding="utf-8"))["provenance"] == record


class TestRefusingADirtyTree:
    """A commit hash is the point of stamping provenance, and a dirty tree is
    the one case where it does not describe the code that ran.

    A warning is not enough: a list built from a dirty tree cannot be rebuilt, and its scores
    compare with nothing.
    """

    def test_a_dirty_tree_is_refused_with_what_to_do(self, monkeypatch) -> None:
        from e2e_devkit.common.provenance import ALLOW_DIRTY_ENV, refuse_dirty_tree

        monkeypatch.delenv(ALLOW_DIRTY_ENV, raising=False)
        with pytest.raises(DevkitError) as caught:
            refuse_dirty_tree(
                {"devkit": {"commit": "abc1234", "dirty": True}}, artifact="lists/x.json"
            )
        message = str(caught.value)
        assert "lists/x.json" in message and "abc1234" in message
        assert "Commit or stash" in message and ALLOW_DIRTY_ENV in message

    def test_a_clean_tree_passes(self) -> None:
        from e2e_devkit.common.provenance import refuse_dirty_tree

        refuse_dirty_tree({"devkit": {"commit": "abc1234", "dirty": False}}, artifact="x")

    def test_no_repository_is_not_a_dirty_one(self) -> None:
        """``dirty`` is None from a wheel: there is no tree to be dirty in."""
        from e2e_devkit.common.provenance import refuse_dirty_tree

        refuse_dirty_tree({"devkit": {"commit": None, "dirty": None}}, artifact="x")

    def test_the_waiver_waives_the_refusal_not_the_fact(self, monkeypatch, caplog) -> None:
        """An override still records ``dirty: true``; it only stops the raise."""
        from e2e_devkit.common.provenance import ALLOW_DIRTY_ENV, refuse_dirty_tree

        monkeypatch.setenv(ALLOW_DIRTY_ENV, "1")
        record = {"devkit": {"commit": "abc1234", "dirty": True}}
        with caplog.at_level("WARNING"):
            refuse_dirty_tree(record, artifact="lists/x.json")
        assert record["devkit"]["dirty"] is True
        assert "dirty working tree" in caplog.text
