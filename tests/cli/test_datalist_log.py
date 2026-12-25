"""`-q` and `-v` choose what `t4e2e datalist` prints; its build log holds the build's INFO lines either way."""

import logging
import sys

import pytest

from e2e_devkit.cli import datalist, main

BUILD = logging.getLogger("e2e_devkit.database.catalog.datalist")


@pytest.mark.parametrize(
    ("flags", "printed", "logged"),
    [([], "iw", "iw"), (["-q"], "w", "iw"), (["-v"], "diw", "diw")],
)
def test_the_flags_choose_what_is_printed_and_the_log_keeps_the_build(
    tmp_path, monkeypatch, flags, printed, logged
) -> None:
    lines = {"d": "a detail", "i": "3 scenes, 40 rows", "w": "a scene was skipped"}

    def build(_args):
        BUILD.debug(lines["d"])
        BUILD.info(lines["i"])
        BUILD.warning(lines["w"])
        raise SystemExit(0)

    monkeypatch.setattr(datalist, "build", build)
    monkeypatch.setattr(datalist, "refuse_dirty_tree", lambda *_, **__: None)
    root = logging.getLogger()
    monkeypatch.setattr(root, "handlers", [])  # as in a process of its own
    monkeypatch.setattr(root, "level", logging.WARNING)
    shown = tmp_path / "stderr.txt"
    log = tmp_path / "build.log"
    argv = ["datalist", "--catalog", "c", "--camera-names", "none", "--output", str(tmp_path / "l")]
    with shown.open("w") as stream, pytest.raises(SystemExit):
        monkeypatch.setattr(sys, "stderr", stream)
        main([*flags, *argv, "--build-log", str(log)])
    for path, expected in ((shown, printed), (log, logged)):
        text = path.read_text()
        assert {key for key, line in lines.items() if line in text} == set(expected), path.name
    assert logging.getLogger("e2e_devkit").level == logging.NOTSET
