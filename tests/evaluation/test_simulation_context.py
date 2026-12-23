"""Execution health and simulator-specific evidence through the shared evaluation API."""

from e2e_devkit.evaluation.base.episode_evaluator import SimulationContext
from e2e_devkit.evaluation.recording import EvaluationCase
from e2e_devkit.evaluation.runner import EvaluationRunner

HEALTH = {"health": {"type": "simulation_health"}}


def test_health_counts_failed_scenarios_as_completed_and_includes_missing_drives():
    """A simulator failure can precede the first observation. A planner failure is a verdict."""
    normal = SimulationContext(simulator="carla")
    crash = SimulationContext(simulator="carla", error_code="timeout", error_message="no response")
    cases = [
        EvaluationCase(case_id="pass", status="passed", simulation_context=normal),
        EvaluationCase(case_id="fail", status="failed", simulation_context=normal),
        EvaluationCase(case_id="crash", status="error", simulation_context=crash),
        EvaluationCase(case_id="window", status="completed"),
    ]
    report = EvaluationRunner(HEALTH).evaluate(cases)
    assert report["summary"]["health"] == {
        "scored": 3,
        "errors": 0,
        "unavailable": 1,
        "aggregate": {
            "attempted": 3,
            "completed": 2,
            "errors": 1,
            "completion_rate": 2 / 3,
            "error_codes": {"timeout": 1},
        },
    }
    assert [c["evaluators"]["health"][0].get("passed") for c in report["cases"]] == [
        True,
        True,
        False,
        None,
    ]


def test_simulation_evidence_round_trip_and_coverage(tmp_path):
    """Health needs only attempt metadata. Dedicated metrics can ask for versioned fields."""
    from dataclasses import replace

    import numpy as np
    import torch

    from e2e_devkit.evaluation.base.episode_evaluator import SimulationContextRequirements
    from e2e_devkit.evaluation.recording import EvaluationRunReader, EvaluationRunWriter

    case = EvaluationCase(
        case_id="drive",
        status="completed",
        simulation_context=SimulationContext(
            simulator="batched_replay",
            termination_reason="goal",
            facts={
                "frame": torch.tensor([1, 1, 2]),
                "teleported": np.array([False, True, False]),
                "expands": 2,
            },
        ),
    )
    failure = EvaluationCase(
        case_id="crash",
        status="error",
        simulation_context=SimulationContext(
            simulator="carla", error_code="timeout", error_message="no response"
        ),
    )
    writer = EvaluationRunWriter(tmp_path / "run")
    writer.append(case)
    writer.append(failure)
    reader = EvaluationRunReader(writer.finish())
    drive, crash = reader
    assert crash.simulation_context == failure.simulation_context
    context = drive.simulation_context
    assert context.termination_reason == "goal"
    assert context.facts["expands"] == 2
    np.testing.assert_array_equal(context.facts["frame"], [1, 1, 2])
    np.testing.assert_array_equal(context.facts["teleported"], [False, True, False])
    request = SimulationContextRequirements(simulator="batched_replay", required_facts={"frame"})
    assert request.exclusion(context) is None
    assert request.exclusion(crash.simulation_context)[0] == "not_applicable"
    assert request.exclusion(replace(context, facts={}))[0] == "unavailable"
    runner = EvaluationRunner(
        {**HEALTH, "carla": {"type": "simulation_health", "simulator": "carla"}}
    )
    report = runner.evaluate(reader)
    assert report["summary"] == runner.evaluate([case, failure])["summary"]
    assert report["summary"]["carla"]["aggregate"]["attempted"] == 1
    assert report["summary"]["carla"]["not_applicable"] == 1
    assert report["summary"]["carla"]["unavailable"] == 0
    assert report["summary"]["health"]["aggregate"]["attempted"] == 2


def test_missing_array_archive_keeps_health_and_invalid_context_does_not_hide_the_drive(tmp_path):
    """Separate I/O errors from simulator errors and preserve independent measurements."""
    import json

    import numpy as np

    from e2e_devkit.evaluation.recording import EvaluationRunReader, EvaluationRunWriter
    from tests.fixtures.open_loop import record

    writer = EvaluationRunWriter(tmp_path / "run")
    for key in ("missing", "invalid"):
        writer.append(
            EvaluationCase(
                case_id=key,
                status="completed",
                executed_scene=record().planning_scene,
                simulation_context=SimulationContext(
                    simulator="replay", facts={"frames": np.array([1, 2])}
                ),
            )
        )
    path = writer.finish()
    data = json.loads(path.read_text())
    first, second = data["cases"]
    (path.parent / first["simulation_context"]["arrays"]).unlink()
    second["simulation_context"]["facts_version"] = False
    path.write_text(json.dumps(data))
    report = EvaluationRunner(
        {**HEALTH, "contact": {"type": "road_user_contact", "device": "cpu"}}
    ).evaluate(EvaluationRunReader(path))
    assert "simulation_facts" in report["cases"][0]["errors"]
    assert "simulation_context" in report["cases"][1]["errors"]
    assert report["summary"]["health"]["aggregate"]["completed"] == 1
    assert report["summary"]["contact"]["scored"] == 2


def test_health_only_batches_index_rows_without_loading_any_files(tmp_path, monkeypatch):
    """Unavailable payloads do not change the count of attempts or force singleton batches."""
    import json

    from e2e_devkit.evaluation.recording import EvaluationRunReader

    path = tmp_path / "run.json"
    path.write_text(
        json.dumps(
            {
                "format_version": 1,
                "cases": [
                    {
                        "id": str(i),
                        "status": "error",
                        "recording": {"scene": "missing.pb"},
                        "simulation_context": {
                            "simulator": "carla",
                            "error_code": "timeout",
                            "facts": [],
                            "arrays": "missing.npz",
                        },
                    }
                    for i in range(5)
                ],
            }
        )
    )
    runner = EvaluationRunner(HEALTH, scoring_batch_size=3)
    evaluator = runner.evaluators["health"]
    score = evaluator.evaluate_batch
    sizes = []

    def batch(inputs):
        sizes.append(len(inputs))
        return score(inputs)

    monkeypatch.setattr(evaluator, "evaluate_batch", batch)
    report = runner.evaluate(EvaluationRunReader(path))
    assert sizes == [3, 2]
    attempts = list(runner.score(EvaluationRunReader(path).attempts()))
    assert all(not row.errors for row in attempts)
    assert runner.aggregate(attempts)["health"] == report["summary"]["health"]["aggregate"]
    assert all(not row["errors"] for row in report["cases"])
    assert report["summary"]["health"]["aggregate"]["errors"] == 5
    case = next(iter(EvaluationRunReader(path)))
    assert "simulation_facts" in case.errors
    assert case.simulation_context.error_code == "timeout"
