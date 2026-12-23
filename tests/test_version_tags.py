"""Fixture release tags must not change SDK versions or package checks."""

import os
import subprocess
from pathlib import Path

import pytest
import yaml
from setuptools_scm import get_version

try:
    import tomllib
except ModuleNotFoundError:
    import tomli as tomllib

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(params=[False, True], ids=["newer-data-tag", "same-commit"])
def tagged_sdk(tmp_path, request):
    repo = tmp_path / "sdk"
    repo.mkdir()

    def git(*args):
        return subprocess.check_output(
            ["git", "-c", "user.name=CI", "-c", "user.email=ci@example.invalid", *args],
            cwd=repo,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()

    git("init", "-b", "main")
    git("commit", "--allow-empty", "-m", "SDK release")
    git("tag", "v0.3.0")
    if not request.param:
        git("commit", "--allow-empty", "-m", "After SDK release")
    git("tag", "-a", "ci-test-data-v1", "-m", "Fixture data")
    assert git("describe", "--tags", "--abbrev=0") == "ci-test-data-v1"
    return repo, request.param


def test_package_baseline_ignores_fixture_tags(tagged_sdk, tmp_path):
    repo, _ = tagged_sdk
    uv = tmp_path / "uv"
    uv.write_text("#!/bin/sh\nexit 0\n")
    uv.chmod(0o700)
    workflow = yaml.safe_load((ROOT / ".github/workflows/quality.yml").read_text())
    build = next(
        step
        for step in workflow["jobs"]["package"]["steps"]
        if step.get("name") == "Build sdist and wheel"
    )
    env_file = tmp_path / "env"
    subprocess.run(
        ["bash", "-e", "-c", build["run"]],
        cwd=repo,
        env={
            **os.environ,
            "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
            "RUNNER_TEMP": str(tmp_path),
            "GITHUB_ENV": str(env_file),
        },
        check=True,
    )
    assert env_file.read_text().strip() == "T4E2E_PACKAGE_BASE_TAG=v0.3.0"


def test_sdk_version_ignores_fixture_tags(tagged_sdk):
    repo, on_release = tagged_sdk
    config = tomllib.loads((ROOT / "pyproject.toml").read_text())["tool"]["setuptools_scm"]
    version = get_version(root=repo, **config)
    if on_release:
        assert version == "0.3.0"
    else:
        assert version.startswith("0.3.1.dev1+g"), version
