"""CI gates reject missing results and releases from unreviewed branches."""

import json
import os
import re
import runpy
import subprocess
import sys
from pathlib import Path

import pytest
import yaml

CHECKER = Path(__file__).resolve().parents[1] / ".github/scripts/check_junit.py"


@pytest.mark.parametrize(
    ("body", "success"),
    [
        ('<testcase name="passed"/>', True),
        ("", False),
        ('<testcase name="skipped"><skipped/></testcase>', False),
        ('<testcase name="failed"><failure/></testcase>', False),
        ('<testcase name="error"><error/></testcase>', False),
        ('<testcase name="passed"/><testcase name="skipped"><skipped/></testcase>', False),
    ],
)
def test_required_report_rejects_missing_results(tmp_path, body, success):
    report = tmp_path / "results.xml"
    report.write_text(f"<testsuites><testsuite>{body}</testsuite></testsuites>")
    result = subprocess.run([sys.executable, str(CHECKER), str(report)], capture_output=True)
    assert (result.returncode == 0) is success, result.stderr


@pytest.mark.parametrize("status", ["success", "failure", "cancelled", "skipped"])
@pytest.mark.parametrize("full", ["true", "false"])
@pytest.mark.parametrize("job", ["plan", "static", "docs", "checks", "data"])
def test_ci_gate_requires_every_selected_prerequisite(status, full, job):
    workflow = yaml.safe_load(CHECKER.parents[1].joinpath("workflows/quality.yml").read_text())
    gate = workflow["jobs"]["ci"]
    assert gate["if"] == "always()"
    assert set(gate["needs"]) == set(workflow["jobs"]) - {"ci"}
    assert job in gate["needs"]
    skipped = {"docs"} if full == "true" else set(gate["needs"]) - {"plan", "static", "docs"}
    results = {
        name: {"result": "skipped" if name in skipped else "success"} for name in gate["needs"]
    }
    results["plan"]["outputs"] = {"full": full}
    results[job]["result"] = status
    result = subprocess.run(
        ["bash", "-e", "-c", gate["steps"][0]["run"]],
        capture_output=True,
        env={**os.environ, "RESULTS": json.dumps(results)},
    )
    expected = "skipped" if job in skipped else "success"
    assert (result.returncode == 0) is (status == expected), result.stderr


@pytest.mark.parametrize("full", [None, "", "invalid"])
def test_ci_gate_rejects_missing_or_invalid_selection(full):
    workflow = yaml.safe_load(CHECKER.parents[1].joinpath("workflows/quality.yml").read_text())
    gate = workflow["jobs"]["ci"]
    results = {name: {"result": "success"} for name in gate["needs"]}
    results["plan"]["outputs"] = {} if full is None else {"full": full}
    result = subprocess.run(
        ["bash", "-e", "-c", gate["steps"][0]["run"]],
        capture_output=True,
        env={**os.environ, "RESULTS": json.dumps(results)},
    )
    assert result.returncode != 0


@pytest.mark.parametrize(
    ("paths", "event", "full"),
    [
        (["README.md", "docs/ci.md", "docs/assets/scene.svg"], "pull_request", False),
        (
            [
                "AGENTS.md",
                "CLAUDE.md",
                "CONTRIBUTING.md",
                "SECURITY.md",
                "CHANGELOG.md",
                "CODE_OF_CONDUCT.md",
            ],
            "pull_request",
            False,
        ),
        (["docs/tool.py"], "pull_request", True),
        (["docs/ci.md", "e2e_devkit/data/t4/stored.py"], "pull_request", True),
        (["tests/fixtures/scene.py"], "pull_request", True),
        (["uv.lock"], "pull_request", True),
        ([".github/workflows/quality.yml"], "pull_request", True),
        (["unknown"], "pull_request", True),
        ([], "pull_request", True),
        (["README.md"], "push", True),
        (["README.md"], "merge_group", True),
        (["README.md"], "schedule", True),
        (["README.md"], "workflow_dispatch", True),
        (["README.md"], "workflow_call", True),
    ],
)
def test_ci_plan_only_skips_known_documentation(paths, event, full):
    planner = runpy.run_path(str(CHECKER.with_name("plan_ci.py")))
    assert planner["needs_full_ci"](paths, event) is full


def test_a_documentation_only_pull_request_runs_the_documentation_tests():
    workflow = yaml.safe_load(CHECKER.parents[1].joinpath("workflows/quality.yml").read_text())
    docs = workflow["jobs"]["docs"]
    assert docs["needs"] == "plan" and docs["if"] == "needs.plan.outputs.full == 'false'"
    assert any("tests/test_doc_imports.py" in step.get("run", "") for step in docs["steps"])


def test_workflow_test_paths_exist():
    root = CHECKER.parents[2]
    for workflow in CHECKER.parents[1].joinpath("workflows").glob("*.yml"):
        for path in re.findall(r"\btests/[\w./-]+", workflow.read_text()):
            assert root.joinpath(path).exists(), f"{workflow.name} selects missing {path}"


@pytest.mark.parametrize("old,new", [("README.md", "source.py"), ("source.py", "README.md")])
def test_ci_plan_checks_both_paths_of_a_rename(tmp_path, old, new):
    def git(*args):
        return subprocess.check_output(
            ["git", "-c", "user.name=CI", "-c", "user.email=ci@example.invalid", *args],
            cwd=tmp_path,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()

    git("init", "-b", "main")
    tmp_path.joinpath(old).write_text("content\n")
    git("add", old)
    git("commit", "-m", "base")
    base = git("rev-parse", "HEAD")
    git("mv", old, new)
    git("commit", "-m", "rename")
    output = tmp_path / "outputs"
    subprocess.run(
        [sys.executable, str(CHECKER.with_name("plan_ci.py"))],
        cwd=tmp_path,
        env={
            **os.environ,
            "GITHUB_EVENT_NAME": "pull_request",
            "BASE_SHA": base,
            "GITHUB_OUTPUT": str(output),
        },
        check=True,
        capture_output=True,
    )
    assert output.read_text() == "full=true\n"


def test_cpu_lock_uses_the_same_torch_release_as_the_default():
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib

    lock = tomllib.loads(CHECKER.parents[2].joinpath("uv.lock").read_text())
    torch = [package for package in lock["package"] if package["name"] == "torch"]
    default = {
        package["version"]
        for package in torch
        if package["source"]["registry"] == "https://pypi.org/simple"
    }
    cpu = {
        package["version"].removesuffix("+cpu")
        for package in torch
        if package["source"]["registry"] == "https://download.pytorch.org/whl/cpu"
    }
    assert default and default == cpu, "Update the CPU and default Torch locks together"


@pytest.mark.parametrize(
    ("tag", "on_main", "success"),
    [("v1.2.3", True, True), ("v1.2.3rc1", True, False), ("v1.2.3", False, False)],
)
def test_release_requires_a_stable_tag_on_main(tmp_path, tag, on_main, success):
    def git(*args):
        return subprocess.check_output(
            ["git", "-c", "user.name=CI", "-c", "user.email=ci@example.invalid", *args],
            cwd=tmp_path,
            text=True,
            stderr=subprocess.DEVNULL,
        ).strip()

    git("init", "-b", "main")
    git("commit", "--allow-empty", "-m", "main")
    git("update-ref", "refs/remotes/origin/main", "HEAD")
    if not on_main:
        git("checkout", "--orphan", "unreviewed")
        git("commit", "--allow-empty", "-m", "unreviewed")
    workflow = yaml.safe_load(CHECKER.parents[1].joinpath("workflows/release.yml").read_text())
    result = subprocess.run(
        ["bash", "-e", "-c", workflow["jobs"]["validate"]["steps"][1]["run"]],
        cwd=tmp_path,
        capture_output=True,
        env={**os.environ, "RELEASE_TAG": tag, "GITHUB_SHA": git("rev-parse", "HEAD")},
    )
    assert (result.returncode == 0) is success, result.stderr


@pytest.mark.parametrize(
    ("tag", "digest"), [("", "0" * 64), ("ci-test-data-v1", ""), ("ci-test-data-v1", "invalid")]
)
def test_real_data_requires_a_version_and_pinned_digest(tmp_path, tag, digest):
    gh = tmp_path / "gh"
    gh.write_text("#!/bin/sh\nexit 99\n")
    gh.chmod(0o700)
    workflow = yaml.safe_load(CHECKER.parents[1].joinpath("workflows/integration.yml").read_text())
    result = subprocess.run(
        ["bash", "-e", "-c", workflow["jobs"]["data"]["steps"][1]["run"]],
        capture_output=True,
        text=True,
        env={
            **os.environ,
            "PATH": str(tmp_path) + os.pathsep + os.environ["PATH"],
            "RUNNER_TEMP": str(tmp_path),
            "GITHUB_ENV": str(tmp_path / "env"),
            "DATA_TAG": tag,
            "DATA_SHA256": digest,
        },
    )
    assert result.returncode == 1
    assert "::error::DATA_TAG and DATA_SHA256 must name the fixture release" in result.stdout


def _collected(env, *paths):
    result = subprocess.run(
        [sys.executable, "-m", "pytest", "--collect-only", "-q", "-p", "no:cacheprovider", *paths],
        cwd=CHECKER.parents[2],
        capture_output=True,
        text=True,
        env={**os.environ, **env},
    )
    return result.returncode, {line for line in result.stdout.splitlines() if "::" in line}


def test_pytest_shards_partition_the_collected_tests():
    paths = (
        "tests/test_ci_reports.py",
        "tests/test_version_tags.py",
        "tests/common/test_launch.py",  # node IDs from a subdirectory, collected in 0.5 s
    )
    code, everything = _collected({"T4E2E_TEST_SHARD": ""}, *paths)
    assert code == 0 and everything
    # Different hash seeds: the deal must not depend on how collection ordered things.
    shards = [
        _collected({"T4E2E_TEST_SHARD": f"{k}/3", "PYTHONHASHSEED": str(k)}, *paths)
        for k in (1, 2, 3)
    ]
    assert all(code == 0 and ids for code, ids in shards)
    ids = [ids for _, ids in shards]
    assert sum(map(len, ids)) == len(everything)
    assert set().union(*ids) == everything


def test_pytest_shards_deal_out_the_tests_left_after_deselection():
    """Dealt before deselection, the first shard here would keep no test at all."""
    path = "tests/test_ci_reports.py"
    _, everything = _collected({"T4E2E_TEST_SHARD": ""}, path)
    deselected = [f"--deselect={test}" for test in sorted(everything)[::3]]
    sizes = [
        len(_collected({"T4E2E_TEST_SHARD": f"{k}/3"}, path, *deselected)[1]) for k in (1, 2, 3)
    ]
    assert sum(sizes) == len(everything) - len(deselected)
    assert max(sizes) - min(sizes) <= 1


@pytest.mark.parametrize("spec", ["0/2", "3/2", "2", "a/b"])
def test_an_invalid_shard_is_a_usage_error(spec):
    code, _ = _collected({"T4E2E_TEST_SHARD": spec}, "tests/test_ci_reports.py")
    assert code == pytest.ExitCode.USAGE_ERROR


def test_every_sharded_job_runs_each_shard_exactly_once():
    """A matrix missing shard K of N drops a share of the suite while CI stays green."""
    sharded = set()
    for workflow in CHECKER.parents[1].joinpath("workflows").glob("*.yml"):
        for name, job in yaml.safe_load(workflow.read_text())["jobs"].items():
            specs = [step.get("env", {}).get("T4E2E_TEST_SHARD") for step in job.get("steps", [])]
            specs = [spec for spec in specs if spec]
            if not specs:
                continue
            (spec,) = specs
            shards = int(re.search(r"/(\d+)\b", spec).group(1))
            matrix = job["strategy"]["matrix"]
            if "shard" in matrix:
                groups = [matrix["shard"]]
            else:
                by_recipe = {}
                for recipe in matrix["recipe"]:
                    if "shard" in recipe:
                        by_recipe.setdefault(recipe["name"], []).append(recipe["shard"])
                groups = list(by_recipe.values())
            assert groups, f"{workflow.name} {name}: {spec!r} but no shard values"
            for values in groups:
                assert sorted(values) == list(range(1, shards + 1)), f"{workflow.name} {name}"
            sharded.add(f"{workflow.name}:{name}")
    assert sharded == {"quality.yml:checks"}
