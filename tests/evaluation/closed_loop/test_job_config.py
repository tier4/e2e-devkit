"""The closed-loop job's config: its pass rules and what it refuses."""

import math

import pytest

pytest.importorskip("tdigest", reason="install e2e-devkit[closed-loop]")

from e2e_devkit.evaluation.closed_loop.job import PassRules, build_job
from tests.fixtures.closed_loop import closed_loop_listing


def test_without_pass_conditions_the_packaged_per_group_table_applies() -> None:
    rules = PassRules.read(None)
    assert all(rules.default.values())
    assert rules.of("departure")["collision"] is False and rules.of("departure")["snap"] is True
    assert rules.of("traffic_light_stop")["red_light_violation"] is True
    assert rules.of("intersection_pass") == rules.of("lane_follow")
    assert rules.of("a group nobody listed") is rules.default
    assert [check for check, on in rules.of("lane_follow").items() if on] == ["road_border"]


def test_a_pass_rule_names_only_known_checks() -> None:
    with pytest.raises(ValueError, match="unknown pass checks"):
        PassRules.read({"default": {"speed": True}})
    with pytest.raises(ValueError, match="unknown keys"):
        PassRules.read({"defaults": {}})


@pytest.mark.parametrize(
    ("spec", "key"),
    [
        ({"default": {"collision": "false"}}, "default.collision"),
        ({"groups": {"departure": {"collision": 0}}}, "groups.departure.collision"),
    ],
)
def test_a_pass_rule_is_true_or_false(spec: dict, key: str) -> None:
    """The text "false" is not read as true, and the message names the key."""
    with pytest.raises(ValueError, match=f"pass_conditions {key} must be a boolean"):
        PassRules.read(spec)


@pytest.mark.parametrize(
    ("config", "message"),
    [
        ({"input": {}}, "needs a data_list"),
        ({"input": {"data_list": "l.json"}, "typo": 1}, "unknown job config"),
        ({"input": {"data_list": "l.json"}}, "takes a driver"),
        (
            {"input": {"data_list": "l.json"}, "driver": {"factory": "a:b"}, "draw": {}},
            "unknown job",
        ),
        (
            {"input": {"data_list": "l.json"}, "simulator": {"perception_mode": "replay"}},
            "perception_mode",
        ),
    ],
)
def test_a_job_config_is_checked_before_anything_is_built(config: dict, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        build_job(config, "cpu")


@pytest.mark.parametrize(
    ("block", "values", "message"),
    [
        ("simulator", {"episode_s": 0}, "episode_s must be positive"),
        ("simulator", {"episode_s": -1.0}, "episode_s must be positive"),
        ("simulator", {"episode_s": math.nan}, "episode_s must be finite"),
        ("simulator", {"goal_reach_m": -1}, "goal_reach_m must be at least 0"),
        ("simulator", {"goal_reach_m": math.nan}, "goal_reach_m must be finite"),
        ("mining", {"moving_mps": math.nan}, "moving_mps must be finite"),
    ],
)
def test_an_impossible_number_is_refused_before_the_driver_is_built(
    tmp_path, block: str, values: dict, message: str
) -> None:
    closed_loop_listing(tmp_path, 1).write(tmp_path / "list.json")
    config = {
        "input": {"data_list": str(tmp_path / "list.json")},
        "driver": {"factory": "no_such_package:driver"},
        "simulator": {"episode_s": 0.4},
    }
    config[block] = {**config.get(block, {}), **values}
    with pytest.raises(ValueError, match=message):
        build_job(config, "cpu")


def test_a_perturbation_names_known_fields_and_defaults_to_none() -> None:
    from e2e_devkit.evaluation.closed_loop.rollout import Perturbation

    assert Perturbation().start_lateral_m == 0.0
    assert Perturbation(start_lateral_m=0.5).steering_bias_rad == 0.0
    with pytest.raises(TypeError):
        Perturbation(typo=1)  # type: ignore[call-arg]
