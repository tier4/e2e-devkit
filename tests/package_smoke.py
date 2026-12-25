"""Explicit wheel-only checks; invoke outside the checkout with importlib mode."""

import os
import subprocess
import sys
from importlib import metadata, resources
from pathlib import Path

import numpy as np
from packaging.version import Version

import e2e_devkit


def test_wheel_identity_and_version():
    assert Path(e2e_devkit.__file__).resolve().is_relative_to(Path(sys.prefix).resolve())
    installed = metadata.version("e2e-devkit")
    assert Version(installed) >= Version(os.environ["T4E2E_PACKAGE_BASE_TAG"].removeprefix("v"))
    if os.environ.get("GITHUB_REF_TYPE") == "tag":
        assert installed == os.environ["GITHUB_REF_NAME"].removeprefix("v")


def test_wheel_configuration_resources():
    import yaml

    # Read as data: the module that applies the rules needs the closed-loop extra.
    text = (
        resources.files("e2e_devkit.evaluation.closed_loop")
        .joinpath("pass_conditions.yaml")
        .read_text(encoding="utf-8")
    )
    groups = yaml.safe_load(text)["pass_conditions"]["groups"]
    assert [check for check, on in groups["lane_follow"].items() if on] == ["road_border"]


def test_wheel_ships_its_type_hints():
    assert resources.files("e2e_devkit").joinpath("py.typed").is_file()


def test_wheel_scene_dataset_roundtrip(tmp_path):
    from t4scene import SceneMetadata, T4Scene

    from e2e_devkit.data.t4.source import SceneSource
    from e2e_devkit.data.t4.writer import SceneDatasetWriter

    timestamps = np.array([0, 100_000_000], dtype=np.int64)
    scene = T4Scene(SceneMetadata("wheel-smoke"), timestamps, 1)
    writer = SceneDatasetWriter(
        tmp_path, profile={"mode": "window", "grid": {"interval_ns": 100000000}}
    )
    writer.write(scene)
    writer.finish()

    source = SceneSource(tmp_path)
    try:
        restored = source.get_scene(0)
    finally:
        source.close()
    assert isinstance(restored, T4Scene)
    assert restored.scene_metadata == scene.scene_metadata
    assert restored.current_index == scene.current_index
    np.testing.assert_array_equal(restored.timestamps_ns, timestamps)


def test_wheel_cli(tmp_path):
    result = subprocess.run(
        [str(Path(sys.executable).with_name("t4e2e")), "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        check=True,
    )
    assert "database" in result.stdout


#: Imports a ROS workspace supplies, not an extra.
ROS = {"rosbag2_py", "rosidl_runtime_py", "rclpy", "t4scene_generation"}


def test_every_module_imports_or_names_the_extra_it_needs():
    """In the wheel without extras, every module imports or fails on an extra's module.

    `t4e2e` answers such a failure with the install command for the extra.
    """
    import importlib
    import pkgutil

    from e2e_devkit.common.extras import extras_by_module

    extras = extras_by_module()
    assert "tdigest" in extras and "av" in extras  # built from the wheel's metadata
    imported = 0
    for found in pkgutil.walk_packages(e2e_devkit.__path__, "e2e_devkit."):
        try:
            importlib.import_module(found.name)
            imported += 1
        except ModuleNotFoundError as missing:
            name = (missing.name or "").split(".")[0]
            assert name in extras or name in ROS, f"{found.name} needs {missing.name}"
    assert imported > 100


def test_every_command_helps_or_names_the_extra_it_needs():
    from e2e_devkit.cli import COMMANDS

    t4e2e = str(Path(sys.executable).with_name("t4e2e"))
    for command in COMMANDS:
        result = subprocess.run([t4e2e, command, "--help"], capture_output=True, text=True)
        assert result.returncode == 0 or "extra" in result.stderr, (command, result.stderr)
