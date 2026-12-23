"""The tutorial notebook runs from top to bottom on the pinned CI recording."""

import json
import os
import re
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
NOTEBOOK = REPO / "docs" / "tutorial.ipynb"


def test_the_tutorial_downloads_the_archive_ci_tests():
    workflow = (REPO / ".github/workflows/integration.yml").read_text(encoding="utf-8")
    notebook = NOTEBOOK.read_text(encoding="utf-8")
    for pin in ("DATA_TAG", "DATA_SHA256"):
        assert re.search(rf"{pin}: (\S+)", workflow)[1] in notebook


@pytest.mark.data
def test_the_tutorial_notebook_runs(t4_root):
    cells = json.loads(NOTEBOOK.read_text(encoding="utf-8"))["cells"]
    code = "\n\n".join("".join(cell["source"]) for cell in cells if cell["cell_type"] == "code")
    # A short path: worker processes put a socket there, whose path length is limited.
    with tempfile.TemporaryDirectory() as directory:
        result = subprocess.run(
            [sys.executable, "-c", code],
            cwd=NOTEBOOK.parent,
            env={**os.environ, "TMPDIR": directory, "T4E2E_TEST_ROOT": str(t4_root)},
            capture_output=True,
            text=True,
        )
    assert result.returncode == 0, result.stderr
    score = next(line.split() for line in result.stdout.splitlines() if line.startswith("score"))
    recorded, straight = map(float, score[1:])
    assert recorded > 0.9
    assert straight < 0.6
