"""Re-score real SDK files through the public API and CLI without invoking the model."""

import json
from dataclasses import replace

import pytest
from t4scene import (
    ControlOutput,
    ControlOutputMetadata,
    ControlOutputs,
    PlanningOutputMetadata,
    PlanningOutputs,
)

from e2e_devkit.cli import main
from e2e_devkit.data.t4.references import WindowRef
from e2e_devkit.data.t4.writer import SceneDatasetWriter
from e2e_devkit.evaluation.base.episode_evaluator import SimulationContext
from e2e_devkit.evaluation.open_loop import job
from e2e_devkit.evaluation.open_loop.config import SceneOpenLoopConfig
from e2e_devkit.evaluation.open_loop.datalist import OpenLoopCase, write_data_list
from e2e_devkit.evaluation.open_loop.results import case_records
from e2e_devkit.evaluation.recording import (
    EvaluationCase,
    EvaluationRunReader,
    EvaluationRunWriter,
)
from e2e_devkit.evaluation.runner import EvaluationRunner
from tests.fixtures.open_loop import Driver, record

DISPLACEMENT = {"ade": {"type": "prediction_error", "horizon_s": 4.0}}
CONTACT = {"contact": {"type": "road_user_contact", "device": "cpu"}}


def window():
    """One real T4Scene window and its timestamped prediction."""
    item = record()
    scene = item.planning_scene
    plan = replace(item.planner_output, timestamp_ns=item.timestamp_ns)
    return EvaluationCase(
        case_id="window",
        reference_scene=scene,
        planning_outputs=PlanningOutputs(
            PlanningOutputMetadata(scene.scene_metadata.scene_id), [plan]
        ),
    )


def test_case_tags_group_attempts_before_a_scene_exists(tmp_path):
    """A timeout and a completed drive count once each in the same scenario on replay."""
    scene = window().reference_scene
    scene = replace(
        scene, scene_metadata=replace(scene.scene_metadata, tags=("scenario:cut_in", "road:city"))
    )
    context = SimulationContext(simulator="carla")
    completed = EvaluationCase(
        case_id="drive",
        executed_scene=scene,
        status="completed",
        simulation_context=context,
        tags=("suite:nightly", "scenario:cut_in"),
    )
    timeout = EvaluationCase(
        case_id="timeout",
        status="error",
        simulation_context=replace(context, error_code="timeout"),
        tags=("scenario:cut_in", "scenario:cut_in"),
    )
    runner = EvaluationRunner({"health": {"type": "simulation_health"}})
    prefixes = ("scenario", "suite", "road")
    report = runner.evaluate([completed, timeout], tag_groups=prefixes)
    health = report["groups"]["scenario:cut_in"]["health"]
    assert health["attempted"] == 2
    assert health["completion_rate"] == 0.5
    assert report["groups"]["road:city"]["health"]["completed"] == 1
    assert report["groups"]["suite:nightly"]["health"]["attempted"] == 1
    writer = EvaluationRunWriter(tmp_path / "run")
    writer.append(completed)
    writer.append(timeout)
    path = writer.finish()
    assert json.loads(path.read_text())["cases"][1]["tags"] == ["scenario:cut_in"]
    reader = EvaluationRunReader(path)
    assert runner.evaluate(reader, tag_groups=prefixes) == report
    indexed = runner.evaluate(reader.attempts(), tag_groups=["scenario"])
    assert indexed["groups"]["scenario:cut_in"]["health"] == health


def test_registered_case_tags_are_validated_without_losing_attempts(tmp_path):
    """Reject malformed producer tags and isolate a bad external index row on replay."""
    writer = EvaluationRunWriter(tmp_path / "run")
    row = {"id": "a", "status": "error", "simulation_context": {"simulator": "carla"}}
    with pytest.raises(ValueError, match="tags"):
        writer.append_recording({**row, "tags": "scenario:cut_in"})
    writer.append_recording({**row, "tags": ["scenario:cut_in"]})
    writer.append_recording({**row, "id": "b"})
    path = writer.finish()
    index = json.loads(path.read_text())
    index["cases"][1]["tags"] = ["invalid"]
    path.write_text(json.dumps(index))

    runner = EvaluationRunner({"health": {"type": "simulation_health"}})
    reader = EvaluationRunReader(path)
    first, second = runner.score(reader.attempts())
    assert first.logs["case_tags"] == ("scenario:cut_in",)
    assert "tags" in second.errors
    assert runner.aggregate([first, second])["health"]["attempted"] == 2


@pytest.mark.parametrize("mode", ["portable", "reference"])
def test_open_loop_recording_is_reusable_without_inference(tmp_path, mode):
    """The same Driver runs only once, even when the recorded job is scored again."""
    sample = window()
    writer = SceneDatasetWriter(
        tmp_path / "data", profile={"mode": "window", "grid": {"interval_ns": 100_000_000}}
    )
    writer.write(sample.reference_scene)
    writer.finish()
    data_list = tmp_path / "data_list.json"
    write_data_list(
        data_list,
        {"data": tmp_path / "data/index.json"},
        [OpenLoopCase("window", "data", WindowRef(sample.reference_scene.scene_metadata.scene_id))],
    )
    config = SceneOpenLoopConfig(
        input={"data_list": str(data_list)},
        driver={"factory": "tests.fixtures.open_loop:Driver"},
        evaluators={} if mode == "portable" else DISPLACEMENT,
        output=str(tmp_path / "execution"),
        recording=mode,
        visualize="none",
        device="cpu",
    )
    before = len(Driver.calls)
    job.run(config)
    if mode == "portable":
        assert case_records(tmp_path / "execution/rank-0")["window"]["evaluators"] == {}
    base = tmp_path / "execution/rank-0/recording"
    if mode == "portable":
        base = base.rename(tmp_path / "moved")
        data_list.unlink()
    path = base / "run.json"
    archived = path.read_bytes()
    scores = tmp_path / "scores"
    settings = tmp_path / "metrics.yaml"
    settings.write_text(json.dumps({"evaluators": DISPLACEMENT}))
    assert (
        main(
            ["evaluate", "--run", str(path), "--config", str(settings), "--output-dir", str(scores)]
        )
        == 0
    )
    assert len(Driver.calls) == before + 1
    assert path.read_bytes() == archived
    result = json.loads((scores / "metrics.json").read_text())
    assert result["summary"]["ade"]["scored"] == 1
    assert result["cases"][0]["evaluators"]["ade"][0]["metrics"]["ade_m"] == pytest.approx(0)
    if mode == "reference":
        (live,) = case_records(base.parent).values()
        saved = result["cases"][0]["evaluators"]["ade"][0]
        for key in ("metrics", "passed", "events"):
            assert saved[key] == live["evaluators"]["ade"][key]
        assert not list(base.rglob("reference.pb"))
        data_list.write_text(data_list.read_text().replace('"window"', '"changed"'))
        (rejected,) = EvaluationRunReader(path)
        assert rejected.reference_scene is None
        assert "changed since recording" in rejected.errors["source_index"]


def test_missing_data_list_keeps_independent_and_paired_drive_scores(tmp_path):
    """A missing reference affects only its row, even when every drive can still score."""
    writer = EvaluationRunWriter(tmp_path / "recording")
    drive = EvaluationCase(case_id="drive", executed_scene=window().reference_scene)
    writer.append(replace(drive, case_id="paired"), source_index=0)
    writer.append(drive)
    index = writer.finish(data_list=tmp_path / "missing.json", identity="original")
    config = tmp_path / "metrics.yaml"
    config.write_text(json.dumps({"evaluators": CONTACT}))
    output = tmp_path / "scores"

    args = ["evaluate", "--run", str(index), "--config", str(config), "--output-dir", str(output)]
    assert main(args) == 1
    report = json.loads((output / "metrics.json").read_text())
    paired, independent = report["cases"]
    assert "missing.json" in paired["errors"]["source_index"]
    assert independent["errors"] == {}
    assert report["summary"]["contact"]["scored"] == 2


def test_replay_rejects_an_existing_destination_before_scoring(tmp_path, monkeypatch, capsys):
    """An invalid output path must not consume a replay or overwrite previous scores."""
    writer = EvaluationRunWriter(tmp_path / "recording")
    writer.append(window())
    index = writer.finish()
    config = tmp_path / "metrics.yaml"
    config.write_text(json.dumps({"evaluators": DISPLACEMENT}))
    output = tmp_path / "scores"
    output.mkdir()
    previous = output / "metrics.json"
    previous.write_text("{}")

    def unexpected_scoring(*args):
        """Scoring would waste the entire run when the destination is taken."""
        pytest.fail("scoring started before reserving the output directory")

    monkeypatch.setattr(EvaluationRunner, "evaluate", unexpected_scoring)
    args = ["evaluate", "--run", str(index), "--config", str(config), "--output-dir", str(output)]
    assert main(args) == 2
    assert str(output) in capsys.readouterr().err
    assert previous.read_text() == "{}"


def test_required_indicator_is_checked_before_dispatch(monkeypatch):
    """A missing signal must not force a retry of the other decisions in the batch."""
    runner = EvaluationRunner(
        {**DISPLACEMENT, "signal": {"type": "turn_indicator", "expected": "LEFT"}}
    )
    monkeypatch.setattr(
        runner.evaluators["signal"],
        "evaluate_batch",
        lambda _: pytest.fail("missing signal dispatched"),
    )
    result = runner.evaluate([window()])
    assert result["summary"]["ade"]["scored"] == 1
    signal = result["cases"][0]["evaluators"]["signal"]
    assert "missing predicted turn indicator" in signal[0]["error"]


def test_rejected_stream_cannot_contribute_to_scores():
    """Producer errors take precedence even when the supplied predictions look valid."""
    sample = window()
    scene = sample.reference_scene
    drive = replace(sample, executed_scene=scene, reference_scene=None, planning_scenes=(scene,))
    stale = replace(drive, case_id="stale", errors={"planning_outputs": "stale"})
    result = EvaluationRunner(
        {**CONTACT, "departure": {"type": "departure", "device": "cpu", "horizon_s": 4.0}}
    ).evaluate([stale, drive])
    assert result["cases"][0]["errors"]["planning_outputs"] == "stale"
    assert result["summary"]["departure"]["scored"] == 1
    assert result["summary"]["contact"]["scored"] == 2


def test_contact_does_not_need_plans_and_execution_is_never_ground_truth(tmp_path):
    """Execution-only scoring is valid even if a decision stream cannot be opened."""
    sample = window()
    scene = sample.reference_scene
    stamp = int(scene.current_frame.timestamp_ns)
    controls = ControlOutputs(
        ControlOutputMetadata(scene.scene_metadata.scene_id),
        [
            ControlOutput(stamp, 0.0, 2.0),
            ControlOutput(
                stamp + 30_000_000,
                0.1,
                2.0,
                acceleration_mps2=0.0,
                steering_tire_rotation_rate_radps=0.25,
                jerk_mps3=-0.5,
            ),
        ],
    )
    case = replace(
        sample,
        executed_scene=scene,
        reference_scene=None,
        control_outputs=controls,
        status="failed",
    )
    writer = EvaluationRunWriter(tmp_path / "run")
    writer.append(case)
    path = writer.finish()
    runner = EvaluationRunner({**CONTACT, **DISPLACEMENT})
    original = runner.evaluate([case])
    assert original["cases"][0]["status"] == "failed"
    assert original["summary"]["contact"]["scored"] == 1
    assert original["summary"]["ade"]["unavailable"] == 1
    (loaded,) = EvaluationRunReader(path)
    assert loaded.control_outputs == controls
    assert runner.evaluate([loaded]) == original
    (
        path.parent / json.loads(path.read_text())["cases"][0]["recording"]["control_outputs"]
    ).write_bytes(b"bad")
    result = runner.evaluate(EvaluationRunReader(path))
    assert "control_outputs" in result["cases"][0]["errors"]
    assert result["summary"]["contact"] == original["summary"]["contact"]

    broken = replace(case, control_outputs=ControlOutputs(None, []))
    report = runner.evaluate([broken])
    assert "control_outputs" in report["cases"][0]["errors"]
    assert report["summary"]["contact"] == original["summary"]["contact"]


def test_replay_needs_exact_observations_and_correct_output_identity(tmp_path):
    """An execution row cannot silently stand in for an input view or for a different Scene."""
    sample = window()
    case = replace(sample, executed_scene=sample.reference_scene, reference_scene=None)
    runner = EvaluationRunner(
        {"departure": {"type": "departure", "device": "cpu", "horizon_s": 4.0}}
    )
    assert runner.evaluate([case])["summary"]["departure"]["unavailable"] == 1
    case = replace(case, planning_scenes=(case.executed_scene,))
    writer = EvaluationRunWriter(tmp_path / "drive")
    writer.append(case)
    result = runner.evaluate(EvaluationRunReader(writer.finish()))
    assert result["summary"]["departure"]["scored"] == 1
    wrong = replace(case.planning_outputs, meta=PlanningOutputMetadata("other"))
    failed = runner.evaluate([replace(case, planning_outputs=wrong)])
    assert "scene_id" in failed["cases"][0]["errors"]["planning_outputs"]
    with pytest.raises(ValueError, match="duplicate case"):
        runner.evaluate([case, case])


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_contact_distinguishes_empty_rows_from_gaps_in_tensor_coverage(device):
    """An observed row with no objects is valid, but a gap prevents a contact verdict."""
    import torch

    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    drive = window().reference_scene
    drive.annotations.available = torch.as_tensor(drive.annotations.available, device=device)
    case = EvaluationCase(case_id="empty", executed_scene=drive)
    runner = EvaluationRunner(CONTACT)
    result = runner.evaluate([case])["cases"][0]["evaluators"]["contact"][0]
    assert result["passed"] is True
    assert result["metrics"] == {"contacts": 0, "at_fault_contacts": 0}

    drive.annotations.available[10] = False
    gap = runner.evaluate([case])["cases"][0]["evaluators"]["contact"][0]
    assert "incomplete annotation coverage" in gap["error"]

    drive.annotations.available = drive.annotations.available[:0]
    missing = runner.evaluate([case])["cases"][0]["evaluators"]["contact"][0]
    assert "incomplete annotation coverage" in missing["error"]


def test_reference_join_and_positive_contact_share_the_same_execution():
    """The margin judge gets its labelled reference and contact sees the actual collision."""
    from tests.fixtures.margin import routed_recording

    raw = routed_recording()  # every lane change is judged on its lane goal too
    rows = raw.timestamps_ns
    tags = (
        "label:lane_change",
        "difficulty:lane_change=normal",
        f"episode_start_ns:{rows[0]}",
        f"episode_end_ns:{rows[80]}",
    )
    reference = replace(raw, scene_metadata=replace(raw.scene_metadata, tags=tags))
    case = EvaluationCase(case_id="cut", reference_scene=reference, executed_scene=raw)
    runner = EvaluationRunner(
        {
            **CONTACT,
            "safety": {"type": "margin", "device": "cpu"},
            "goal": {"type": "lane_goal", "device": "cpu"},
        }
    )
    row = runner.evaluate([case])["cases"][0]
    assert row["evaluators"]["contact"][0]["metrics"]["contacts"] > 0
    assert row["evaluators"]["safety"][0]["passed"] is False
    raw.annotations.available[10] = False
    incomplete = EvaluationRunner(CONTACT).evaluate([case])
    assert incomplete["summary"]["contact"]["errors"] == 1
    assert incomplete["summary"]["contact"]["aggregate"] is None


def test_decision_and_drive_metrics_keep_independent_coverage():
    """A missing observation and an incomplete drive affect different metrics."""
    sample = window()
    scene = sample.reference_scene
    complete = replace(sample, executed_scene=scene, reference_scene=None, planning_scenes=(scene,))
    missing = replace(complete, case_id="missing", planning_scenes=())
    incomplete_scene = window().reference_scene
    incomplete_scene.annotations.available[10] = False
    incomplete = replace(complete, case_id="incomplete", executed_scene=incomplete_scene)
    config = {**CONTACT, "departure": {"type": "departure", "device": "cpu", "horizon_s": 4.0}}
    run = [complete, missing, incomplete]
    result = EvaluationRunner(config).evaluate(run)
    assert result == EvaluationRunner(config, scoring_batch_size=1).evaluate(run)
    assert result["summary"]["departure"]["scored"] == 2
    assert result["summary"]["contact"]["scored"] == 2
    good, no_view, partial = [case["evaluators"] for case in result["cases"]]
    assert no_view["contact"] == good["contact"]
    assert "unavailable" in no_view["departure"][0]
    assert partial["departure"] == good["departure"]
    assert "error" in partial["contact"][0]
    assert "timestamp_ns" not in good["contact"][0]
    assert good["departure"][0]["timestamp_ns"] == scene.current_frame.timestamp_ns


@pytest.fixture
def comfort_windows():
    """Two consecutive anchors in a recording and a metric that compares their plans."""
    cases = []
    for offset in (0, 0.1):
        item = record(offset)
        key = item.planning_scene.scene_metadata.scene_id
        cases.append(
            EvaluationCase(
                case_id=key,
                reference_scene=item.planning_scene,
                planning_outputs=PlanningOutputs(
                    PlanningOutputMetadata(key),
                    [replace(item.planner_output, timestamp_ns=item.timestamp_ns)],
                ),
            )
        )
    config = {
        "comfort": {
            "type": "proposal_score",
            "device": "cpu",
            "version": "v2",
            "observation_interval_s": 0.1,
            "metric_names": ["extended_comfort"],
            "human_penalty_filter": False,
        }
    }
    return config, cases


def test_proposal_history_stops_at_the_run_boundary(comfort_windows):
    """Consecutive windows share context across batches but never across replay calls."""
    config, cases = comfort_windows
    runner = EvaluationRunner(config, scoring_batch_size=1)
    run = cases
    result = runner.evaluate(run)
    assert result["summary"]["comfort"]["scored"] == 2
    assert result["summary"]["comfort"]["aggregate"]["extended_comfort"] == 1.0
    assert result == runner.evaluate(run) == EvaluationRunner(config).evaluate(run)

    # Replaying a file between live batches cannot interrupt or seed the live history.
    from e2e_devkit.evaluation.base.evaluator import EvaluatorInput

    def live(case):
        """Submit one live plan from the same recording."""
        inputs = EvaluatorInput(
            planning_scene=case.reference_scene, planner_output=case.planning_outputs.outputs[0]
        )
        (result,) = runner.score_batch([(case.case_id, ["comfort"], inputs)])
        return result.evaluators["comfort"].metrics

    stale = EvaluatorInput(planning_scene=cases[0].reference_scene)
    (failed,) = runner.score_batch([("missing", ["comfort"], stale)])
    assert failed.errors
    with pytest.raises(ValueError, match="evaluate"):
        runner.score_batch(
            [("drive", ["comfort"], replace(stale, executed_scene=stale.planning_scene))]
        )
    assert live(cases[0]) == {}
    runner.evaluate([cases[1]])
    assert live(cases[1])["extended_comfort"] == 1.0

    # A simulated drive is never a predecessor of a human reference window.
    drive = replace(
        cases[0],
        executed_scene=cases[0].reference_scene,
        reference_scene=None,
        planning_scenes=(cases[0].reference_scene,),
    )
    mixed = EvaluationRunner(
        {**config, "departure": {"type": "departure", "device": "cpu", "horizon_s": 4.0}}
    )
    rows = mixed.evaluate([drive, cases[1]])["cases"]
    assert rows[1]["evaluators"]["comfort"][0]["metrics"] == {}
    for key in ("scene", "source_index"):
        broken = EvaluationCase(case_id="corrupt", errors={key: "unreadable"})
        rows = mixed.evaluate([cases[0], broken, cases[1]])["cases"]
        assert rows[-1]["evaluators"]["comfort"][0]["metrics"] == {}


def test_mixed_scopes_cannot_interrupt_planning_history(comfort_windows):
    """Unavailable drive and judge metrics carry no observation of their own."""
    comfort, cases = comfort_windows
    runner = EvaluationRunner(
        {**comfort, **CONTACT, "margin": {"type": "margin"}}, scoring_batch_size=1
    )
    scores = runner.score(cases)
    assert runner.aggregate(scores)["comfort"]["extended_comfort"] == 1.0
    summary = runner.evaluate(cases)["summary"]
    assert summary["comfort"]["aggregate"]["extended_comfort"] == 1.0
    assert summary["contact"]["unavailable"] == summary["margin"]["unavailable"] == 2

    from e2e_devkit.evaluation.base.episode_evaluator import EpisodeEvaluatorInput
    from e2e_devkit.evaluation.base.evaluator import EvaluatorInput

    items = [
        (
            case.case_id,
            ["comfort"],
            EvaluatorInput(
                planning_scene=case.reference_scene, planner_output=case.planning_outputs.outputs[0]
            ),
        )
        for case in cases
    ]
    episode = EpisodeEvaluatorInput(executed_scene=cases[0].reference_scene)
    _, _, last = runner.score_batch([items[0], ("drive", ["contact"], episode), items[1]])
    assert last.evaluators["comfort"].metrics == {}


def test_invalid_windows_cannot_supply_or_bridge_comfort_history(comfort_windows):
    """Validate predecessors per metric and honor recording changes even on failures."""
    config, cases = comfort_windows
    runner = EvaluationRunner(config)
    # A rejected predecessor must not prevent scoring the next valid anchor.
    broken = replace(cases[0], reference_scene=replace(cases[0].reference_scene, ego=None))
    rows = runner.evaluate([broken, cases[1]])["cases"]
    assert "error" in rows[0]["evaluators"]["comfort"][0]
    assert rows[1]["evaluators"]["comfort"][0]["metrics"] == {}

    other = replace(
        broken.reference_scene,
        scene_metadata=replace(broken.reference_scene.scene_metadata, recording_id="other"),
    )
    rows = runner.evaluate(
        [cases[0], replace(broken, case_id="other", reference_scene=other), cases[1]]
    )["cases"]
    assert rows[-1]["evaluators"]["comfort"][0]["metrics"] == {}

    gap = EvaluationCase(case_id="no-prediction", reference_scene=other, status="error")
    rows = runner.evaluate([cases[0], gap, cases[1]])["cases"]
    assert rows[-1]["evaluators"]["comfort"][0]["metrics"] == {}

    plan = cases[0].planning_outputs.outputs[0]
    truncated = replace(
        cases[0],
        planning_outputs=replace(
            cases[0].planning_outputs, outputs=[replace(plan, poses=plan.poses[:, :5])]
        ),
    )
    rows = runner.evaluate([truncated, cases[1]])["cases"]
    assert "plan must cover" in rows[0]["evaluators"]["comfort"][0]["error"]
    assert rows[1]["evaluators"]["comfort"][0]["metrics"] == {}


@pytest.mark.parametrize("component", ["ego", "annotations"])
def test_contacts_reject_misaligned_component_times(component):
    """A shifted observation grid cannot establish collision timing."""
    scene = window().reference_scene
    shifted = scene.timestamps_ns + 15_000_000_000
    if component == "ego":
        scene.ego.odometry_timestamps_ns = shifted
    else:
        scene.annotations.timestamps_ns = shifted
    case = EvaluationCase(case_id="shifted", executed_scene=scene)
    row = EvaluationRunner(CONTACT).evaluate([case])["cases"][0]
    assert "timestamps aligned" in row["evaluators"]["contact"][0]["error"]


def test_offline_report_preserves_unmeasured_proposal_metrics(tmp_path):
    """An unknown route has no lane score. Other results must still reach metrics.json."""
    import numpy as np
    from t4scene.data.route import RouteSequence

    sample = window()
    scene = sample.reference_scene
    scene.routes = RouteSequence([], np.full(len(scene.timestamps_ns), -1, dtype=np.int64))
    writer = EvaluationRunWriter(tmp_path / "run")
    writer.append(sample)
    config = tmp_path / "metrics.yaml"
    config.write_text(
        json.dumps(
            {
                "evaluators": {
                    **DISPLACEMENT,
                    "pdm": {
                        "type": "proposal_score",
                        "version": "v2",
                        "device": "cpu",
                        "metric_names": ["driving_direction_compliance", "lane_keeping"],
                    },
                }
            }
        )
    )
    scores = tmp_path / "scores"
    assert (
        main(
            [
                "evaluate",
                "--run",
                str(writer.finish()),
                "--config",
                str(config),
                "--output-dir",
                str(scores),
            ]
        )
        == 0
    )
    result = json.loads((scores / "metrics.json").read_text())
    assert result["summary"]["ade"]["scored"] == 1
    assert result["cases"][0]["evaluators"]["pdm"][0]["metrics"]["lane_keeping"] is None
    assert "lane_keeping" not in result["summary"]["pdm"]["aggregate"]


def test_invalid_observations_do_not_mask_metrics_that_only_need_the_plan():
    """A duplicate observation has no bearing on a signal-only verdict."""
    from t4scene.data.ego import TurnIndicator

    sample = window()
    scene = sample.reference_scene
    (plan,) = sample.planning_outputs.outputs
    plans = replace(
        sample.planning_outputs, outputs=[replace(plan, turn_indicator=TurnIndicator.LEFT)]
    )
    case = replace(
        sample,
        executed_scene=scene,
        reference_scene=None,
        planning_outputs=plans,
        planning_scenes=(scene, scene),
    )
    result = EvaluationRunner(
        {
            "signal": {"type": "turn_indicator", "expected": "LEFT"},
            "departure": {"type": "departure", "device": "cpu", "horizon_s": 4.0},
        }
    ).evaluate([case])
    assert "observations" in result["cases"][0]["errors"]
    assert result["summary"]["signal"]["scored"] == 1
    assert result["summary"]["departure"]["unavailable"] == 1


def test_a_decision_beyond_sampled_coverage_does_not_erase_earlier_scores():
    """Later uncovered predictions keep the earlier decisions available."""
    sample = window()
    scene = sample.reference_scene
    (plan,) = sample.planning_outputs.outputs
    tail = replace(plan, timestamp_ns=int(scene.timestamps_ns[-1]) + 50_000_000)
    plans = replace(sample.planning_outputs, outputs=[plan, tail])
    case = replace(
        sample,
        executed_scene=scene,
        reference_scene=None,
        planning_outputs=plans,
        planning_scenes=(scene,),
    )
    result = EvaluationRunner(
        {"departure": {"type": "departure", "device": "cpu", "horizon_s": 4.0}}
    ).evaluate([case])
    assert result["summary"]["departure"]["scored"] == 1
    assert result["summary"]["departure"]["unavailable"] == 1
    assert result["cases"][0]["evaluators"]["departure"][-1]["timestamp_ns"] == tail.timestamp_ns


def write_windows(tmp_path, labels):
    """Write one planner input per label and return their ordered data list."""
    writer = SceneDatasetWriter(
        tmp_path / "data", profile={"mode": "window", "grid": {"interval_ns": 100_000_000}}
    )
    cases = []
    for label in labels:
        scene = window().reference_scene
        scene.scene_metadata.scene_id = label
        writer.write(scene)
        cases.append(OpenLoopCase(label, "data", WindowRef(label)))
    writer.finish()
    data_list = tmp_path / "data_list.json"
    write_data_list(data_list, {"data": tmp_path / "data/index.json"}, cases)
    return data_list


@pytest.mark.gpu
def test_cuda_predictions_can_be_drawn_and_recorded(tmp_path, monkeypatch):
    """Host consumers share the same predictions, including optional fields and ragged plans."""
    import torch
    from t4scene.data.ego import TurnIndicator

    if not torch.cuda.is_available():
        pytest.skip("CUDA is unavailable")
    data_list = write_windows(tmp_path, ("short", "long"))
    predict = Driver.plan_batch
    expected = []

    def cuda_plans(driver, scenes, sessions, *, model_batch=None):
        """Return two different horizons and a mix of tensor types."""
        plans = predict(driver, scenes, sessions, model_batch=model_batch)
        for i, plan in enumerate(plans):
            plan.poses = torch.as_tensor(plan.poses, device="cuda")[:, :: 2 - i]
            if i:
                plan.turn_indicator = TurnIndicator.LEFT
                plan.acceleration_mps2 = torch.ones(
                    plan.poses.shape[:2], device="cuda", dtype=torch.bfloat16
                )
            expected.append(plan.to_proto())
        return plans

    monkeypatch.setattr(Driver, "plan_batch", cuda_plans)
    job.run(
        SceneOpenLoopConfig(
            input={"data_list": str(data_list)},
            driver={"factory": "tests.fixtures.open_loop:Driver"},
            evaluators={},
            output=str(tmp_path / "execution"),
            recording="portable",
            visualize="all",
            device="cuda",
        )
    )
    rank = tmp_path / "execution/rank-0"
    cases = EvaluationRunReader(rank / "recording/run.json")
    assert [c.planning_outputs.outputs[0].to_proto() for c in cases] == expected
    assert len(list((rank / "visualization").glob("*.png"))) == 2


@pytest.mark.parametrize("mode", ["portable", "reference"])
def test_one_nonfinite_prediction_keeps_the_rest_of_the_recording(tmp_path, mode, monkeypatch):
    """An invalid model row must not abort the rank or replay inference."""
    data_list = write_windows(tmp_path, ("valid", "invalid"))
    predict = Driver.drive_batch

    def with_invalid_row(driver, scenes):
        """Emulate a model returning NaN for one input."""
        plans = predict(driver, scenes)
        for scene, plan in zip(scenes, plans, strict=True):
            if scene.scene_metadata.scene_id == "invalid":
                plan.planning.poses[0, 0, 0] = float("nan")
        return plans

    monkeypatch.setattr(Driver, "drive_batch", with_invalid_row)
    before = len(Driver.calls)
    config = SceneOpenLoopConfig(
        input={"data_list": str(data_list)},
        driver={"factory": "tests.fixtures.open_loop:Driver"},
        evaluators={} if mode == "portable" else DISPLACEMENT,
        output=str(tmp_path / "execution"),
        recording=mode,
        visualize="none",
        device="cpu",
    )
    job.run(config)
    assert Driver.calls[before:] == [2]
    rank = tmp_path / "execution/rank-0"
    assert "finite" in case_records(rank)["invalid"]["errors"]["runtime.prediction"]
    replay = EvaluationRunReader(rank / "recording/run.json")
    report = EvaluationRunner(DISPLACEMENT).evaluate(replay)
    assert [row["status"] for row in report["cases"]] == ["completed", "error"]
    assert report["summary"]["ade"]["scored"] == 1


def test_signal_and_scoring_identity_survive_a_round_trip(tmp_path):
    """Preserve the turn signal, optional motion targets and scoring settings on replay."""
    import numpy as np
    from t4scene.data.ego import TurnIndicator

    sample = window()
    plans = sample.planning_outputs
    shape = plans.outputs[0].poses.shape[:2]
    signal = replace(
        plans.outputs[0],
        turn_indicator=int(TurnIndicator.LEFT),
        longitudinal_velocity_mps=np.full(shape, 2.5),
        acceleration_mps2=np.zeros(shape),
        front_wheel_angle_rad=np.full(shape, -0.1),
    )
    case = replace(sample, planning_outputs=replace(plans, outputs=[signal]))
    settings = {"signal": {"type": "turn_indicator", "expected": "LEFT"}}
    runner = EvaluationRunner(settings)
    settings["signal"]["expected"] = "RIGHT"
    result = runner.evaluate([case])
    writer = EvaluationRunWriter(tmp_path / "run")
    writer.append(case)
    (loaded,) = EvaluationRunReader(writer.finish())
    assert loaded.planning_outputs.to_proto() == case.planning_outputs.to_proto()
    assert result == runner.evaluate([loaded])
    assert result["cases"][0]["evaluators"]["signal"][0]["passed"] is True
    assert result["scoring_identity"]["evaluators"]["signal"]["settings"]["expected"] == "LEFT"


def test_conflicting_reference_sources_cannot_contribute_scores(tmp_path):
    """Two references make the prediction anchor ambiguous even if one file loads."""
    writer = EvaluationRunWriter(tmp_path / "run")
    writer.append(window())
    path = writer.finish()
    index = json.loads(path.read_text())
    index["cases"][0]["recording"]["source_index"] = 0
    path.write_text(json.dumps(index))
    report = EvaluationRunner(DISPLACEMENT).evaluate(EvaluationRunReader(path))
    assert report["summary"]["ade"]["scored"] == 0
    assert "reference" in report["cases"][0]["errors"]


def test_reader_can_rescore_the_same_run_without_retaining_the_scenes(tmp_path):
    """Each traversal opens the recorded cases again, without requiring another writer."""
    writer = EvaluationRunWriter(tmp_path / "run")
    writer.append(window())
    reader = EvaluationRunReader(writer.finish())
    runner = EvaluationRunner(DISPLACEMENT)
    first = runner.evaluate(reader)
    assert first["summary"]["ade"]["scored"] == 1
    assert runner.evaluate(reader) == first


def test_unresolved_maps_do_not_bias_the_contact_aggregate():
    """Reject missing map geometry equally for clear drives and drives with contacts."""
    from t4scene.protobuf import MapResourceStore, from_proto, to_proto

    from tests.fixtures.margin import recording

    cases = []
    for key, scene in (("clear", window().reference_scene), ("contact", recording())):
        maps = MapResourceStore(map_encoding="simple_lanelet2_snapshot")
        maps.export_map(scene.map)
        unresolved = from_proto(to_proto(scene, map_resources=maps))
        cases.append(EvaluationCase(case_id=key, executed_scene=unresolved))
    result = EvaluationRunner(CONTACT).evaluate(cases)
    assert result["summary"]["contact"]["errors"] == 2
    assert result["summary"]["contact"]["aggregate"] is None


def test_observation_from_another_recording_only_blocks_dependent_metrics(tmp_path):
    """A matching Scene ID and timestamp cannot override conflicting recording IDs."""
    sample = window()
    scene = sample.reference_scene
    other = replace(scene, scene_metadata=replace(scene.scene_metadata, recording_id="other"))
    case = replace(sample, executed_scene=scene, reference_scene=None, planning_scenes=(other,))
    writer = EvaluationRunWriter(tmp_path / "drive")
    writer.append(case)
    runner = EvaluationRunner({**CONTACT, "move": {"type": "departure", "horizon_s": 4.0}})
    report = runner.evaluate(EvaluationRunReader(writer.finish()))
    assert "observations" in report["cases"][0]["errors"]
    assert report["summary"]["move"]["unavailable"] == 1
    assert report["summary"]["contact"]["scored"] == 1


def test_invalid_recording_metadata_keeps_independent_scores_and_later_cases(tmp_path):
    """Malformed case metadata cannot shorten a horizon or discard the following drive."""
    sample = window()
    scene = sample.reference_scene
    drive = replace(sample, executed_scene=scene, reference_scene=None, planning_scenes=(scene,))
    writer = EvaluationRunWriter(tmp_path / "run")
    for key in ("missing", "boolean", "string", "overflow", "valid"):
        writer.append(replace(drive, case_id=key))
    index = writer.finish()
    data = json.loads(index.read_text())
    missing, boolean, string, overflow, valid = data["cases"]
    missing["recording"] = None
    boolean["span_s"] = True
    string["span_s"] = "1"
    overflow["span_s"] = 10**310
    valid["span_s"] = 4
    index.write_text(json.dumps(data))
    runner = EvaluationRunner({**CONTACT, "move": {"type": "departure", "horizon_s": 5.0}})
    result = runner.evaluate(EvaluationRunReader(index))
    assert "recording" in result["cases"][0]["errors"]
    for row in result["cases"][1:-1]:
        assert "span_s" in row["errors"]
    assert result["summary"]["move"]["scored"] == 1
    assert result["summary"]["contact"]["scored"] == 4


def test_replay_scores_the_lane_goal_of_easy_and_normal_lane_changes(tmp_path):
    """Easy and normal lane changes are judged on their lane goal; a hard one (no rule yet) on
    neither.
    """
    from tests.fixtures.margin import ROUTE_ROAD, ego_poses, route, scene

    drive = scene(ego_poses(), map_data=ROUTE_ROAD, routes=route(11, 22))
    writer = EvaluationRunWriter(tmp_path / "run")
    for level in ("normal", "easy", "hard"):
        tags = (
            "label:lane_change",
            f"difficulty:lane_change={level}",
            f"episode_start_ns:{drive.timestamps_ns[0]}",
            f"episode_end_ns:{drive.timestamps_ns[80]}",
        )
        reference = replace(drive, scene_metadata=replace(drive.scene_metadata, tags=tags))
        writer.append(
            EvaluationCase(case_id=level, reference_scene=reference, executed_scene=drive)
        )
    config = tmp_path / "metrics.yaml"
    config.write_text(
        "evaluators:\n  safety: {type: margin, device: cpu}\n  goal: {type: lane_goal, device: cpu}\n"
    )
    output = tmp_path / "scores"
    assert (
        main(
            [
                "evaluate",
                "--run",
                str(writer.finish()),
                "--config",
                str(config),
                "--output-dir",
                str(output),
            ]
        )
        == 0
    )
    report = json.loads((output / "metrics.json").read_text())
    assert report["summary"]["safety"]["scored"] == 2
    assert report["summary"]["goal"]["scored"] == 2
    assert report["summary"]["safety"]["not_applicable"] == 1
    assert report["summary"]["goal"]["not_applicable"] == 1
    assert report["summary"]["goal"]["unavailable"] == 0
    assert "not_applicable" in report["cases"][2]["evaluators"]["goal"][0]  # the hard one

    config.write_text("evaluators:\n  crossing: {type: yield_crossing, device: cpu}\n")
    assert (
        main(
            [
                "evaluate",
                "--run",
                str(tmp_path / "run/run.json"),
                "--config",
                str(config),
                "--output-dir",
                str(tmp_path / "unrelated"),
            ]
        )
        == 1
    )


@pytest.mark.parametrize(
    "extra",
    [
        (),
        ("lead_departure_ns:invalid",),
        ("lead_departure_ns:invalid", "lead_departure_ns:2000000000"),
        ("lead_departure_ns:2000000000", "lead_departure_ns:invalid"),
    ],
)
def test_invalid_departure_keeps_an_independent_margin_failure(extra):
    """The departure time is required only for the judge that reads it."""
    from tests.fixtures.margin import routed_recording

    raw = routed_recording()
    tags = (
        "label:lane_change",
        "difficulty:lane_change=normal",
        "label:departure_with_lead_vehicle",
        "difficulty:departure_with_lead_vehicle=normal",
        f"episode_start_ns:{raw.timestamps_ns[0]}",
        f"episode_end_ns:{raw.timestamps_ns[80]}",
        *extra,
    )
    reference = replace(raw, scene_metadata=replace(raw.scene_metadata, tags=tags))
    case = EvaluationCase(case_id="cut", reference_scene=reference, executed_scene=raw)
    config = {
        "safety": {"type": "margin", "device": "cpu"},
        "goal": {"type": "lane_goal", "device": "cpu"},
    }
    row = EvaluationRunner(config).evaluate([case])["cases"][0]
    assert row["evaluators"]["safety"][0]["passed"] is False
    config["lead"] = {"type": "lead_departure"}
    report = EvaluationRunner(config).evaluate([case])
    assert report["summary"]["safety"]["scored"] == 1
    scores = report["cases"][0]["evaluators"]
    assert scores["safety"] == row["evaluators"]["safety"]
    assert "lead_departure_ns" in scores["lead"][0]["error"]


def test_missing_execution_only_affects_applicable_judges():
    """A missing execution leaves the judges a case's label does not select not applicable."""
    from tests.fixtures.margin import recording

    raw = recording()
    runner = EvaluationRunner(
        {
            "safety": {"type": "margin"},
            "goal": {"type": "lane_goal"},
            "crossing": {"type": "yield_crossing"},
        }
    )
    missing = []
    for label in ("lane_change", "vehicle_yield"):
        tags = (f"label:{label}", f"difficulty:{label}=normal")
        reference = replace(raw, scene_metadata=replace(raw.scene_metadata, tags=tags))
        missing.append(EvaluationCase(case_id=label, reference_scene=reference))
    summary = runner.evaluate(missing)["summary"]
    # The lane change needs margin and its lane goal; the yield needs the crossing judge.
    for judge in ("safety", "goal", "crossing"):
        assert (summary[judge]["unavailable"], summary[judge]["not_applicable"]) == (1, 1)


def test_lane_goal_needs_a_margin_judge_before_reading_any_cases():
    """The replay and multi-model CLIs must both reject an unreachable judge."""
    with pytest.raises(ValueError, match="lane_goal with margin"):
        EvaluationRunner({"goal": {"type": "lane_goal", "device": "cpu"}})


def test_score_streams_raw_decisions_for_independent_reductions(tmp_path):
    """Raw scores can be grouped without a report or a second pass over the evidence."""
    first = window()
    second = replace(first, case_id="next")
    writer = EvaluationRunWriter(tmp_path / "run")
    writer.append(first)
    writer.append(second)
    reader = EvaluationRunReader(writer.finish())
    runner = EvaluationRunner(DISPLACEMENT, scoring_batch_size=1)
    consumed = []

    def source():
        """Track how far scoring advances the input iterator."""
        for case in reader:
            consumed.append(case.case_id)
            yield case

    scores = runner.score(source())
    one = next(scores)
    assert consumed == [first.case_id]
    assert one.case_id == first.case_id
    assert one.logs["timestamp_ns"] == first.reference_scene.current_frame.timestamp_ns
    assert one.logs["scene_metadata"].scene_id == first.reference_scene.scene_metadata.scene_id
    (two,) = scores
    assert two.case_id == "next"
    assert (
        runner.aggregate([one, two])["ade"]
        == runner.evaluate(reader)["summary"]["ade"]["aggregate"]
    )
    assert runner.aggregate([one])["ade"]["fde_m"]["count"] == 1
    assert len(one.evaluators["ade"].diagnostics["trajectory_error"]["errors_m"]) == 40


def test_live_scoring_respects_the_same_batch_limit_as_replay(monkeypatch):
    """A larger inference batch must not increase the evaluator's peak batch size."""
    from e2e_devkit.evaluation.base.evaluator import EvaluatorInput

    sample = window()
    runner = EvaluationRunner(
        {**DISPLACEMENT, **CONTACT, "margin": {"type": "margin"}}, scoring_batch_size=2
    )
    evaluator = runner.evaluators["ade"]
    evaluate = evaluator.evaluate_batch
    sizes = []

    def observe_batch(inputs):
        """Measure the actual input size at the evaluator boundary."""
        sizes.append(len(inputs))
        return evaluate(inputs)

    monkeypatch.setattr(evaluator, "evaluate_batch", observe_batch)
    inputs = EvaluatorInput(
        planning_scene=sample.reference_scene, planner_output=sample.planning_outputs.outputs[0]
    )
    results = runner.score_batch((key, ["ade"], inputs) for key in ("a", "b", "c"))
    assert [item.case_id for item in results] == ["a", "b", "c"]
    assert sizes == [2, 1]
    sizes.clear()
    runner.evaluate(replace(sample, case_id=key) for key in ("a", "b", "c"))
    assert sizes == [2, 1]  # Missing episode evidence must not consume planning batch slots.


@pytest.mark.parametrize("invalid", [True, "1", 10**310])
def test_invalid_live_span_does_not_shorten_a_metric_or_drop_its_sibling(invalid):
    """The public scoring API accepts the same horizon values as replay."""
    from e2e_devkit.evaluation.base.evaluator import EvaluatorInput

    sample = window()
    runner = EvaluationRunner({**DISPLACEMENT, "move": {"type": "departure", "horizon_s": 5.0}})
    inputs = EvaluatorInput(
        planning_scene=sample.reference_scene,
        planner_output=sample.planning_outputs.outputs[0],
        span_s=invalid,
    )
    (result,) = runner.score_batch([("window", ["move", "ade"], inputs)])
    assert "span_s" in result.errors["evaluator.move"]
    assert "ade" in result.evaluators


def test_simulator_failure_after_planning_is_not_an_open_loop_window(tmp_path):
    """An anchored plan without a drive contributes health only, live and on replay."""
    sample = window()
    attempt = replace(
        sample,
        case_id="timeout",
        status="error",
        simulation_context=SimulationContext(simulator="carla", error_code="timeout"),
    )
    writer = EvaluationRunWriter(tmp_path / "run")
    writer.append(attempt)
    writer.append(sample)
    index = writer.finish()
    runner = EvaluationRunner({**DISPLACEMENT, **CONTACT, "health": {"type": "simulation_health"}})
    for cases in ([attempt, sample], EvaluationRunReader(index)):
        report = runner.evaluate(cases)
        failed = report["cases"][0]["evaluators"]
        assert failed["health"][0]["passed"] is False
        assert "unavailable" in failed["ade"][0]
        assert "unavailable" in failed["contact"][0]
        assert report["summary"]["ade"]["scored"] == 1
        assert report["summary"]["health"]["aggregate"]["error_codes"] == {"timeout": 1}

    skipped = runner.evaluate([replace(attempt, excluded_evaluators=("ade",))])["summary"]["ade"]
    assert skipped["not_applicable"] == 1
    assert skipped["unavailable"] == 0


def test_rejected_scenes_only_disable_dependent_scores():
    """An invalid drive cannot fall back to its recorded reference as an open-loop window."""
    sample = window()
    drive = replace(sample, executed_scene=sample.reference_scene)
    cases = [
        replace(sample, case_id="bad-window", errors={"reference": "stale"}),
        replace(drive, case_id="bad-drive", errors={"scene": "stale"}),
        replace(drive, case_id="good-drive", errors={"reference": "stale"}),
    ]
    report = EvaluationRunner({**CONTACT, **DISPLACEMENT}).evaluate(cases)
    assert report["summary"]["contact"]["scored"] == 1
    assert report["summary"]["ade"]["scored"] == 0
    assert report["cases"][2]["evaluators"]["contact"][0]["passed"]


def test_portable_reference_keeps_ego_metrics_without_resolving_a_cached_map(tmp_path):
    """A loaded map in a previous window cannot change an unresolved reference."""
    from t4scene.data.map import MapReference
    from t4scene.protobuf import MapResourceStore, from_proto, to_proto

    sample = window()
    maps = MapResourceStore(map_encoding="simple_lanelet2_snapshot")
    maps.export_map(sample.reference_scene.map)
    unresolved = from_proto(to_proto(sample.reference_scene, map_resources=maps))
    writer = EvaluationRunWriter(tmp_path / "run")
    writer.append(sample)
    writer.append(replace(sample, case_id="reference", reference_scene=unresolved))
    cases = list(EvaluationRunReader(writer.finish()))
    assert isinstance(cases[1].reference_scene.map, MapReference)
    assert EvaluationRunner(DISPLACEMENT).evaluate(cases)["summary"]["ade"]["scored"] == 2


def test_writer_recovers_from_invalid_scene(tmp_path):
    """An encoding failure must leave the case ID and path available for retry."""
    sample = window()
    writer = EvaluationRunWriter(tmp_path / "run")
    broken = window().reference_scene
    broken.current_index = -1
    with pytest.raises(ValueError):
        writer.append(replace(sample, reference_scene=broken))
    writer.append(sample)
    (saved,) = EvaluationRunReader(writer.finish())
    assert saved.reference_scene is not None


def test_live_batch_rejects_one_invalid_plan_even_for_metrics_that_ignore_its_signal():
    """An invalid signal invalidates its plan without affecting neighbouring predictions."""
    from e2e_devkit.evaluation.base.evaluator import EvaluatorInput

    sample = window()
    (plan,) = sample.planning_outputs.outputs
    good = EvaluatorInput(planning_scene=sample.reference_scene, planner_output=plan)
    bad = replace(good, planner_output=replace(plan, turn_indicator=-999))
    rejected, scored = EvaluationRunner(DISPLACEMENT).score_batch(
        [("bad", ["ade"], bad), ("good", ["ade"], good)]
    )
    assert "turn_indicator" in rejected.errors["evaluator.ade"]
    assert not rejected.evaluators
    assert "ade" in scored.evaluators


def test_live_scoring_rejects_a_plan_from_another_anchor():
    """An old plan is not evidence about the decision at the current anchor."""
    from e2e_devkit.evaluation.base.evaluator import EvaluatorInput

    sample = window()
    (plan,) = sample.planning_outputs.outputs
    stale = replace(plan, timestamp_ns=plan.timestamp_ns - 1_000_000_000)
    inputs = EvaluatorInput(planning_scene=sample.reference_scene, planner_output=stale)
    runner = EvaluationRunner(DISPLACEMENT)
    (result,) = runner.score_batch([("stale", ["ade"], inputs)])
    assert "anchor" in result.errors["evaluator.ade"]
    assert not result.evaluators


def test_invalid_config_allows_retry_in_same_output_directory(tmp_path):
    """A failed first invocation leaves the requested destination free."""
    writer = EvaluationRunWriter(tmp_path / "run")
    writer.append(window())
    index = writer.finish()
    config = tmp_path / "metrics.yaml"
    output = tmp_path / "scores"
    args = ["evaluate", "--run", str(index), "--config", str(config), "--output-dir", str(output)]
    for settings in (
        "{bad: {type: no_such_metric}}",
        "[bad]",
        "{bad: [[type, simulation_health]]}",
    ):
        config.write_text(f"evaluators: {settings}")
        assert main(args) == 2
        assert not output.exists()
    config.write_text(json.dumps({"evaluators": DISPLACEMENT}))
    assert main(args) == 0


def test_rejected_observation_stream_cannot_contribute_to_drive_metrics():
    """A producer can reject the snapshots without rejecting the executed drive."""
    sample = window()
    scene = sample.reference_scene
    case = replace(
        sample, executed_scene=scene, planning_scenes=(scene,), errors={"observations": "stale"}
    )
    report = EvaluationRunner(
        {**CONTACT, "dep": {"type": "departure", "device": "cpu", "horizon_s": 4.0}}
    ).evaluate([case])
    assert report["summary"]["dep"]["unavailable"] == 1
    assert report["summary"]["contact"]["scored"] == 1


def test_missing_declared_map_keeps_map_independent_scores(tmp_path):
    """Losing the shared geometry does not break the link to an otherwise valid plan."""
    writer = EvaluationRunWriter(tmp_path / "run")
    writer.append(window())
    path = writer.finish()
    (
        path.parent / json.loads(path.read_text())["cases"][0]["recording"]["reference"]["map"]
    ).unlink()
    report = EvaluationRunner(DISPLACEMENT).evaluate(EvaluationRunReader(path))
    assert report["summary"]["ade"]["scored"] == 1
    assert list(report["cases"][0]["errors"]) == ["reference.map"]


def test_empty_open_loop_work_is_rejected_after_normalizing_mode():
    """Case-insensitive modes cannot disable both scoring and recording."""
    with pytest.raises(ValueError, match="evaluators are required"):
        SceneOpenLoopConfig(
            input={"data_list": "list.json"},
            driver={"factory": "tests.fixtures.open_loop:Driver"},
            output="run",
            evaluators={},
            recording="NONE",
        )


def test_rejected_recording_preserves_only_independent_attempt_metadata():
    """A producer can invalidate all recorded evidence while retaining simulator health."""
    sample = window()
    scene = sample.reference_scene
    case = replace(
        sample,
        executed_scene=scene,
        planning_scenes=(scene,),
        status="completed",
        simulation_context=SimulationContext(simulator="carla"),
        errors={"recording": "stale"},
    )
    runner = EvaluationRunner({**CONTACT, **DISPLACEMENT, "health": {"type": "simulation_health"}})
    report = runner.evaluate([case])
    assert report["summary"]["contact"]["scored"] == 0
    assert report["summary"]["health"]["scored"] == 1
    assert report["cases"][0]["errors"] == {"recording": "stale"}
    assert runner.evaluate([replace(sample, errors=case.errors)])["summary"]["ade"]["scored"] == 0


def test_rejected_maps_disable_only_scores_using_that_geometry():
    """A shared Scene can have independent map failures in different evidence streams."""
    sample = window()
    scene = sample.reference_scene
    drive = replace(sample, executed_scene=scene, planning_scenes=(scene,))
    cases = [
        replace(sample, errors={"reference.map": "stale"}),
        replace(drive, case_id="drive", errors={"scene.map": "stale"}),
        replace(drive, case_id="input", errors={"observations[0].map": "stale"}),
    ]
    runner = EvaluationRunner(
        {
            **CONTACT,
            **DISPLACEMENT,
            "lane": {"type": "lane_follow", "device": "cpu", "horizon_s": 4.0},
        }
    )
    report = runner.evaluate(cases)
    assert report["summary"]["ade"]["scored"] == 1
    assert report["summary"]["contact"]["scored"] == 1
    assert report["summary"]["lane"]["scored"] == 1
    assert report["cases"][1]["evaluators"]["lane"][0]["passed"]
    assert report["cases"][2]["evaluators"]["contact"][0]["passed"]


def test_rejected_simulation_facts_preserve_health_metadata():
    """A damaged fact stream cannot feed a simulator-specific metric."""
    context = SimulationContext(simulator="carla", facts={"steps": 120})
    case = EvaluationCase(
        case_id="run",
        status="completed",
        simulation_context=context,
        errors={"simulation_facts": "unverified"},
    )
    assert case.simulation_context.facts == {}
    assert context.facts == {"steps": 120}
    report = EvaluationRunner({"health": {"type": "simulation_health"}}).evaluate([case])
    assert report["summary"]["health"]["scored"] == 1


def test_missing_observation_does_not_reject_the_next_snapshot(tmp_path):
    """Observation errors refer to their original positions in the recording."""
    sample = window()
    scene = sample.reference_scene
    earlier = replace(scene, current_index=scene.current_index - 1)
    drive = replace(sample, executed_scene=scene, planning_scenes=(earlier, scene))
    writer = EvaluationRunWriter(tmp_path / "run")
    with pytest.raises(ValueError, match="missing Scene"):
        writer.append(replace(drive, planning_scenes=(None, scene)))
    writer.append(drive)
    path = writer.finish()
    first = json.loads(path.read_text())["cases"][0]["recording"]["observations"][0]
    (path.parent / first["scene"]).unlink()
    runner = EvaluationRunner({"move": {"type": "departure", "device": "cpu", "horizon_s": 4.0}})
    report = runner.evaluate(EvaluationRunReader(path))
    assert list(report["cases"][0]["errors"]) == ["observations[0]"]
    assert report["summary"]["move"]["scored"] == 1


def test_streamed_episodes_pool_attempts_across_batches_like_replay():
    """A failed simulation contributes its error code even without a drive."""
    from e2e_devkit.evaluation.base.episode_evaluator import EpisodeEvaluatorInput

    runner = EvaluationRunner({"health": {"type": "simulation_health"}})
    cases = [
        EvaluationCase(
            case_id=status,
            status=status,
            simulation_context=SimulationContext(simulator="carla", error_code=code),
        )
        for status, code in (("error", "timeout"), ("completed", None))
    ]
    results = []
    for case in cases:
        inputs = EpisodeEvaluatorInput(
            status=case.status, simulation_context=case.simulation_context
        )
        results.extend(runner.score_batch([(case.case_id, ["health"], inputs)]))
    assert [result.passed for result in results] == [False, True]
    pooled = runner.aggregate(results)
    assert pooled["health"]["error_codes"] == {"timeout": 1}
    assert pooled["health"] == runner.evaluate(cases)["summary"]["health"]["aggregate"]


def test_tagged_join_error_reaches_every_requested_judge():
    """Both judges need the missing easy lane change route, even under custom names."""
    from tests.fixtures.margin import ROUTE_ROAD, ego_poses, scene

    drive = scene(ego_poses(), map_data=ROUTE_ROAD)
    tags = (
        "label:lane_change",
        "difficulty:lane_change=easy",
        f"episode_start_ns:{drive.timestamps_ns[0]}",
        f"episode_end_ns:{drive.timestamps_ns[-1]}",
    )
    reference = replace(drive, scene_metadata=replace(drive.scene_metadata, tags=tags))
    case = EvaluationCase(case_id="missing-route", reference_scene=reference, executed_scene=drive)
    runner = EvaluationRunner({"safety": {"type": "margin"}, "goal": {"type": "lane_goal"}})
    report = runner.evaluate([case])
    for name in ("safety", "goal"):
        assert "route" in report["cases"][0]["evaluators"][name][0]["error"]
        assert report["summary"][name]["errors"] == 1
        assert report["summary"][name]["unavailable"] == 0


def test_episode_dispatch_isolates_an_incompatible_metric():
    """Bad metric selection cannot discard another model or a valid sibling."""
    from e2e_devkit.evaluation.base.episode_evaluator import EpisodeEvaluatorInput

    runner = EvaluationRunner({**DISPLACEMENT, "health": {"type": "simulation_health"}})
    episode = EpisodeEvaluatorInput(
        status="completed", simulation_context=SimulationContext(simulator="test")
    )
    good, partial = runner.score_batch(
        [("a", ["health"], episode), ("b", ["health", "ade"], episode)]
    )
    assert good.passed is True
    assert partial.evaluators == good.evaluators
    assert "anchored decision" in partial.errors["evaluator.ade"]


def select_second_anchor():
    """Score comfort only on the second window, keeping both for displacement."""
    from e2e_devkit.evaluation.open_loop.policy import CaseOptions

    return lambda metadata: CaseOptions(
        evaluators=("ade",) if metadata.scene_id == "sample-0" else None
    )


def test_bad_recorded_policy_only_blocks_planning_on_that_case(tmp_path):
    """An ambiguous selection must not enable all metrics or discard unrelated evidence."""
    sample = window()
    scene = sample.reference_scene
    drive = replace(
        sample,
        executed_scene=scene,
        planning_scenes=(scene,),
        status="completed",
        simulation_context=SimulationContext(simulator="carla"),
    )
    writer = EvaluationRunWriter(tmp_path / "run")
    with pytest.raises(ValueError, match="excluded_evaluators"):
        writer.append_recording({"id": "invalid", "excluded_evaluators": [None]})
    writer.append(drive)
    writer.append(replace(drive, case_id="next"))
    index = writer.finish()
    data = json.loads(index.read_text())
    data["cases"][0]["excluded_evaluators"] = [None]
    index.write_text(json.dumps(data))
    reader = EvaluationRunReader(index)
    assert all(not attempt.errors for attempt in reader.attempts())
    runner = EvaluationRunner(
        {
            **CONTACT,
            "health": {"type": "simulation_health"},
            "move": {"type": "departure", "device": "cpu", "horizon_s": 4.0},
        }
    )
    report = runner.evaluate(reader)
    first, second = report["cases"]
    assert list(first["errors"]) == ["excluded_evaluators"]
    assert "unavailable" in first["evaluators"]["move"][0]
    assert "metrics" in second["evaluators"]["move"][0]
    assert report["summary"]["health"]["scored"] == report["summary"]["contact"]["scored"] == 2
    errors = {"excluded_evaluators": "invalid"}
    rejected = replace(sample, errors=errors, excluded_evaluators=("ade",))
    window_report = EvaluationRunner(DISPLACEMENT).evaluate([rejected])
    assert window_report["summary"]["ade"]["unavailable"] == 1
    live = runner.evaluate([replace(drive, errors=errors), replace(drive, case_id="next")])
    assert live["summary"] == report["summary"]
    with pytest.raises(ValueError, match="excluded_evaluators"):
        replace(drive, excluded_evaluators="move")


def test_recorded_case_policy_preserves_coverage_history_and_new_metrics(tmp_path, comfort_windows):
    """A policy skip is independent of evidence for the next anchor or a new metric."""
    comfort, _ = comfort_windows
    config = SceneOpenLoopConfig(
        source={"factory": "tests.fixtures.open_loop:Source", "kwargs": {"times": [0, 0.1]}},
        driver={"factory": "tests.fixtures.open_loop:Driver"},
        case_policy={"factory": f"{__name__}:select_second_anchor"},
        evaluators={**DISPLACEMENT, **comfort},
        output=str(tmp_path),
        recording="portable",
        visualize="none",
        device="cpu",
    )
    live = job.run(config)["groups"]["all"]
    reader = EvaluationRunReader(tmp_path / "rank-0/recording/run.json")
    replay = EvaluationRunner({**comfort, "new": DISPLACEMENT["ade"]}, scoring_batch_size=1)
    report = replay.evaluate(reader)
    assert report["summary"]["comfort"]["scored"] == 1
    assert report["summary"]["comfort"]["not_applicable"] == 1
    assert report["summary"]["comfort"]["unavailable"] == 0
    assert report["summary"]["comfort"]["aggregate"] == live["comfort"]
    assert report["summary"]["new"]["scored"] == 2
    assert report["summary"]["new"]["aggregate"] == live["ade"]


def test_files_and_memory_share_a_single_case_index(tmp_path):
    """External producers can register existing files without re-encoding a Scene."""
    writer = EvaluationRunWriter(tmp_path / "run")
    sample = window()
    writer.append(sample)
    row = {"id": "external", "status": "failed", "recording": {"scene": "missing.pb"}}
    writer.append_recording(row)
    with pytest.raises(ValueError, match="duplicate case id"):
        writer.append_recording({"id": sample.case_id})
    with pytest.raises(ValueError, match="duplicate case id"):
        writer.append(replace(sample, case_id="external"))
    first, second = EvaluationRunReader(writer.finish())
    assert first.reference_scene is not None
    assert second.status == "failed"
    assert "scene" in second.errors


def test_mixing_external_and_in_memory_cases_never_overwrites_files(tmp_path):
    """An external producer may already own the next numeric case directory."""
    root = tmp_path / "run"
    writer = EvaluationRunWriter(root)
    path = root / "cases/1/reference.pb"
    path.parent.mkdir(parents=True)
    path.write_bytes(b"external")
    writer.append_recording({"id": "1", "recording": {"scene": "cases/1/reference.pb"}})
    with pytest.raises(FileExistsError):
        writer.append(window())
    assert path.read_bytes() == b"external"
