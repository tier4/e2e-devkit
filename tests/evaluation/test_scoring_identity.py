"""A result says which evaluator configuration and devkit produced it."""

import json
from dataclasses import replace

import pytest

from e2e_devkit.common.errors import DevkitError
from e2e_devkit.common.launch import RankInfo, write_rank_record
from e2e_devkit.evaluation.base.result import EvaluationResult
from e2e_devkit.evaluation.open_loop import job
from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig
from e2e_devkit.evaluation.open_loop.results import ResultWriter
from e2e_devkit.evaluation.runtime.scoring_identity import resolved_settings, scoring_identity

DEVKIT = {"commit": "a" * 40, "dirty": False, "version": "1.0", "path": "/x", "branch": "b"}


def test_defaults_are_written_out_and_execution_settings_left_out():
    bare = resolved_settings({"type": "prediction_error"})
    assert bare == {"horizon_s": 8.0, "interval_s": 0.1, "miss_threshold_m": 2.0}
    # Stating a default changes nothing; changing it does.
    stated = {"type": "prediction_error", "miss_threshold_m": 2.0}
    assert resolved_settings(stated) == bare
    assert resolved_settings({"type": "prediction_error", "miss_threshold_m": 1.0}) != bare
    # Where a scorer runs is not what it computes.
    gpu = resolved_settings({"type": "proposal_score", "device": "cuda:1"})
    assert gpu == resolved_settings({"type": "proposal_score"})
    assert "version" in gpu and "device" not in gpu
    with pytest.raises(DevkitError):
        resolved_settings({"type": "prediction_error", "no_such_setting": 1})
    with pytest.raises(DevkitError):
        resolved_settings({"type": "proposal_score", "no_such_setting": 1})
    # An evaluator that resolves its own defaults is built and read back.
    arrival = resolved_settings({"type": "arrival"})
    assert len(arrival) > 1 and arrival == resolved_settings({"type": "arrival", "device": "cpu"})
    key = next(k for k, v in arrival.items() if isinstance(v, float) and k != "map_range_m")
    assert resolved_settings({"type": "arrival", key: arrival[key] + 1.0}) != arrival
    assert len(resolved_settings({"type": "margin"})) > 1
    # A missing type and a type the registry does not know are refused.
    for settings in ({"b": 1}, {"type": "custom", "b": 1}):
        with pytest.raises(ValueError, match="built-in"):
            resolved_settings(settings)


def test_every_sample_configuration_has_an_identity():
    from pathlib import Path

    import yaml

    samples = Path(__file__).parents[2] / "docs" / "examples" / "evaluators"
    for path in sorted(samples.glob("*.yaml")):
        evaluators = yaml.safe_load(path.read_text())["evaluators"]
        identity = scoring_identity(evaluators, devkit=DEVKIT)
        json.dumps(identity)
        for name, spec in evaluators.items():
            entry = identity["evaluators"][name]
            assert entry["type"] == spec["type"]
            # The sample lists every option. Device selection is excluded from scoring identity.
            assert set(entry["settings"]) == set(spec) - {"type", "device"}, path.stem


def test_the_fingerprint_follows_the_configuration_and_the_devkit():
    evaluators = {"error": {"type": "prediction_error"}, "hit": {"type": "trajectory_hit"}}
    identity = scoring_identity(evaluators, devkit=DEVKIT)
    assert identity["devkit"] == {"commit": "a" * 40, "dirty": False, "version": "1.0"}
    assert identity["evaluators"]["hit"]["settings"]["lateral_tolerances_m"] == [1.0, 1.8]
    json.dumps(identity)  # A summary stores it.
    same = scoring_identity(
        {
            "hit": {"type": "trajectory_hit", "longitudinal_ratio": 4.0},
            "error": evaluators["error"],
        },
        devkit={**DEVKIT, "path": "/elsewhere", "branch": "other"},
    )
    assert same == identity

    tighter = scoring_identity(
        {**evaluators, "hit": {"type": "trajectory_hit", "longitudinal_ratio": 2.0}}, devkit=DEVKIT
    )
    assert tighter["fingerprint"] != identity["fingerprint"]
    # Only the changed evaluator's own fingerprint moves.
    assert tighter["evaluators"]["error"] == identity["evaluators"]["error"]
    assert (
        tighter["evaluators"]["hit"]["fingerprint"] != identity["evaluators"]["hit"]["fingerprint"]
    )
    for change in ({"commit": "b" * 40}, {"dirty": True}, {"commit": None, "dirty": None}):
        other = scoring_identity(evaluators, devkit={**DEVKIT, **change})
        assert other["fingerprint"] != identity["fingerprint"]
        assert other["evaluators"] == identity["evaluators"]


def _rank(tmp_path, config, rank, scoring):
    folder = tmp_path / f"rank-{rank}"
    writer = ResultWriter(folder)
    writer.reset()
    writer.write_result(EvaluationResult(case_id=str(rank)), {"source_index": rank})
    writer.flush()
    summary = {"case_ids": [str(rank)], "expected": 1, "scoring_identity": scoring}
    write_rank_record(
        folder / "summary.json",
        RankInfo(rank, config.world_size),
        job.config_fingerprint(config),
        input={"identity": "one-list", "size": config.world_size},
        **summary,
    )


def test_a_refused_merge_writes_no_report_and_a_merge_states_the_scoring_identity(
    tmp_path, monkeypatch
):
    """Ranks of two devkits are refused (`common.launch`), and no report is written."""
    evaluators = {"error": {"type": "prediction_error"}}
    config = SceneOpenLoopConfig(
        source={}, driver={}, output=str(tmp_path), world_size=2, evaluators=evaluators
    )
    here = scoring_identity(evaluators)

    _rank(tmp_path, config, 0, here)
    with monkeypatch.context() as patch:
        patch.setattr(
            "e2e_devkit.common.launch.devkit_stamp", lambda: {**DEVKIT, "commit": "b" * 40}
        )
        _rank(tmp_path, config, 1, here)
    with pytest.raises(ValueError, match="different devkits"):
        job.merge(config)
    assert not (tmp_path / "report.json").exists()

    _rank(tmp_path, config, 1, here)
    report = job.merge(config)
    assert report["scoring_identity"] == here
    assert json.loads((tmp_path / "report.json").read_text())["scoring_identity"] == here


def test_ranks_with_one_setting_spelled_differently_merge(tmp_path):
    """Left out at its default, ``5`` and ``5.0`` are one setting: the ranks' run fingerprints and
    scoring identities agree, so their results merge."""
    spellings = [{"type": "departure"}, {"type": "departure", "horizon_s": 5}]
    configs = [
        SceneOpenLoopConfig(
            source={}, driver={}, output=str(tmp_path), world_size=2, evaluators={"go": spec}
        )
        for spec in spellings
    ]
    for rank, config in enumerate(configs):
        _rank(tmp_path, config, rank, scoring_identity(config.evaluators, devkit=DEVKIT))
    assert job.merge(configs[0])["completed"] == 2
    longer = replace(configs[0], evaluators={"go": {"type": "departure", "horizon_s": 6.0}})
    assert job.config_fingerprint(longer) != job.config_fingerprint(configs[0])


def test_the_fingerprint_keeps_whole_numbers_exact_and_the_shown_settings_typed():
    big = {"type": "yield_crossing", "min_crossing_cells": 2**53}
    identity = scoring_identity({"g": big}, devkit=DEVKIT)
    assert identity["evaluators"]["g"]["settings"]["min_crossing_cells"] == 2**53
    assert type(identity["evaluators"]["g"]["settings"]["min_crossing_cells"]) is int
    bigger = scoring_identity({"g": {**big, "min_crossing_cells": 2**53 + 1}}, devkit=DEVKIT)
    assert bigger["fingerprint"] != identity["fingerprint"]
