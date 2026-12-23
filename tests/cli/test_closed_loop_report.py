"""closed-loop-report joins the judges' verdicts with the simulator's."""

import json
from dataclasses import replace

import numpy as np
import pytest
from PIL import Image

from e2e_devkit.cli import main as cli_main
from e2e_devkit.common.launch import RankInfo, write_rank_record
from e2e_devkit.data.rosbag.execution import simulator_result
from e2e_devkit.data.t4.writer import SceneDatasetWriter
from e2e_devkit.viz.render.canvas import rgb
from e2e_devkit.viz.render.style import SERIES
from tests.cli.test_evaluate_executed_scenes import case_tags, stored
from tests.fixtures.margin import RIGHT, ego_poses, routed_recording, scene


def report(argv):
    return cli_main(["closed-loop-report", *argv])


START = 1_700_000_000_000_000_000
SCORING = {"evaluators": {}, "devkit": {}, "fingerprint": "f"}


def rank_results(directory, ranks, *, runs=None, models=("a",)):
    """`results_<r>.json` in `directory` as evaluate-executed-scenes writes them, one per item of
    `ranks` (its judged cases and refused Scenes), of run "r" or of `runs[r]`."""
    for rank, (judged, refused) in enumerate(ranks):
        write_rank_record(
            directory / f"results_{rank}.json",
            RankInfo(rank, len(ranks)),
            "r" if runs is None else runs[rank],
            models=list(models),
            scoring_identity=SCORING,
            judged=judged,
            refused=refused,
        )
    return directory


def dataset(path, tags_by_scene):
    base = scene(ego_poses(lateral=lambda t: np.full_like(t, RIGHT)))
    writer = SceneDatasetWriter(
        path, profile={"mode": "window", "grid": {"interval_ns": 100000000}}
    )
    for name, tags in tags_by_scene.items():
        metadata = replace(base.scene_metadata, scene_id=name, tags=tags)
        writer.write(
            replace(base, scene_metadata=metadata, timestamps_ns=START + base.timestamps_ns),
            name=name,
        )
    writer.finish()
    return path / "index.json"


def test_a_run_passes_when_its_judge_passes_it_and_the_simulator_did_not_fail_it(tmp_path):
    def case(scene_id, label, judge, passed):
        return {
            "scene_id": scene_id,
            "label": label,
            "difficulty": "normal",
            "judge": judge,
            "models": {} if passed == "no run" else {"a": {"passed": passed}},
        }

    judged = [
        case("lc", "lane_change", "margin", False),
        case("cut", "lane_change", "margin", True),
        case("ped", "pedestrian_yield", "yield_crossing", True),
        case("lost", "pull_out", "margin", None),
        case("skipped", "lane_change", "margin", "no run"),
    ]
    results = rank_results(tmp_path / "results", [(judged, {"x": "why"})])
    executed = dataset(
        tmp_path / "a",
        {
            "lc": ("simulator_result:passed",),
            "cut": ("simulator_result:failure",),
            "ped": (),
            "lost": ("simulator_result:passed",),
        },
    )
    argv = ["--results-dir", str(results), "--execution", f"a={executed}"]
    assert report([*argv, "--output-dir", str(tmp_path / "out")]) == 0
    written = json.loads((tmp_path / "out/report.json").read_text())
    assert written["scoring_identity"] == SCORING
    rows = {row["scene_id"]: row for row in written["runs"]}
    assert [(rows[s]["simulator"], rows[s]["judged"], rows[s]["passed"]) for s in rows] == [
        ("passed", "failed", False),
        ("failure", "passed", False),
        ("none given", "passed", True),
        ("passed", "not judged", False),
        ("no run", "not judged", False),
    ]
    summary = (tmp_path / "out/summary.md").read_text()
    assert "## a: 1 of 5 runs passed" in summary and "refused: 1" in summary


@pytest.mark.parametrize(
    ("case", "verdict"),
    [
        ("<testcase name='scenario'/>", "passed"),
        ("<testcase name='scenario'><failure type='x'/></testcase>", "failure"),
        ("<testcase name='scenario'><error type='Timeout'/></testcase>", "error"),
    ],
)
def test_the_simulator_verdict_is_its_one_test_case(tmp_path, case, verdict):
    path = tmp_path / "result.junit.xml"
    path.write_text(f"<testsuites><testsuite>{case}</testsuite></testsuites>")
    assert simulator_result(path) == verdict


def test_a_report_of_two_test_cases_is_not_one_run(tmp_path):
    path = tmp_path / "result.junit.xml"
    path.write_text("<testsuites><testsuite><testcase/><testcase/></testsuite></testsuites>")
    with pytest.raises(ValueError, match="2 test cases"):
        simulator_result(path)


@pytest.mark.parametrize(
    ("content", "named"),
    [
        ({"runs": []}, "not a rank result"),
        ("{cut", "not a rank result"),
        (b"\xff", "not a rank result"),
    ],
)
def test_a_file_of_another_shape_is_refused_with_its_path(tmp_path, capsys, content, named):
    wrong = tmp_path / "results_0.json"
    if isinstance(content, bytes):
        wrong.write_bytes(content)
    else:
        wrong.write_text(content if isinstance(content, str) else json.dumps(content))
    argv = [
        "--execution",
        f"a={dataset(tmp_path / 'a', {'lc': ()})}",
        "--output-dir",
        str(tmp_path),
    ]
    assert report([*argv, "--results-dir", str(tmp_path)]) == 2
    error = capsys.readouterr().err
    assert str(wrong) in error and named in error


def _report_argv(tmp_path, results):
    return [
        "--results-dir",
        str(results),
        "--output-dir",
        str(tmp_path / "out"),
        "--execution",
        f"a={dataset(tmp_path / 'a', {'lc': ()})}",
    ]


CASE = {
    "scene_id": "lc",
    "label": "lane_change",
    "difficulty": "normal",
    "judge": "margin",
    "models": {},
}


def test_a_score_cannot_be_credited_to_another_execution(tmp_path, capsys):
    """A rank without execution snapshots still ties scores to a model and a Scene."""
    case = {**CASE, "models": {"a": {"passed": True}}}
    results = rank_results(tmp_path / "results", [([case], {})])
    executed = dataset(tmp_path / "a", {"other": ()})
    output = tmp_path / "out"
    argv = ["--results-dir", str(results), "--output-dir", str(output), "--execution"]
    assert report([*argv, f"a={executed}"]) == 2
    assert "lc" in capsys.readouterr().err
    assert report([*argv, f"unexpected={executed}"]) == 2
    assert "unexpected" in capsys.readouterr().err
    assert not (output / "report.json").exists()


def test_the_report_requires_the_same_execution_even_with_the_same_scene_id(tmp_path, capsys):
    """A replacement dataset must not change a judged run's simulator verdict."""
    raw = routed_recording()
    tags = case_tags(raw, "lane_change", "normal", window_rows=80)
    assert cli_main(stored(tmp_path, raw, tags, {"a": raw})) == 0
    argv = [
        "--results-dir",
        str(tmp_path / "out"),
        "--output-dir",
        str(tmp_path / "report"),
        "--execution",
    ]
    assert report([*argv, f"a={tmp_path / 'model-a'}"]) == 0
    other = dataset(
        tmp_path / "other", {raw.scene_metadata.scene_id: ("simulator_result:failure",)}
    )
    assert report([*argv, f"a={other}"]) == 2
    assert "snapshot" in capsys.readouterr().err


def test_a_scene_in_two_result_files_is_refused(tmp_path, capsys):
    results = rank_results(tmp_path / "results", [([CASE], {}), ([CASE], {})])
    assert report(_report_argv(tmp_path, results)) == 2
    assert "two files" in capsys.readouterr().err


def test_a_missing_rank_and_ranks_of_two_runs_are_refused(tmp_path, capsys):
    results = rank_results(tmp_path / "results", [([CASE], {}), ([], {})], runs=["r", "s"])
    argv = _report_argv(tmp_path, results)
    assert report(argv) == 2
    assert "different runs" in capsys.readouterr().err
    # A broken rank other than 0 is named by its own path.
    (results / "results_1.json").write_text("{cut")
    assert report(argv) == 2
    assert "results_1.json is not a rank record" in capsys.readouterr().err
    (results / "results_1.json").unlink()
    assert report(argv) == 2
    assert "results_1.json: no such rank result" in capsys.readouterr().err
    (results / "results_0.json").unlink()
    assert report(argv) == 2
    assert "results_0.json: no such rank result" in capsys.readouterr().err


def margin_run(passed, *above):
    """A judged margin run whose counted road users came `above` metres over their 1 m line."""
    records = [{"distance_m": 1.0 + gap, "line_m": 1.0} for gap in above]
    return {"passed": passed, "result": {"diagnostics": {"margin": {"road_users": records}}}}


def margin_report(tmp_path, cases, models, chart):
    results = rank_results(tmp_path / "results", [(cases, {})], models=models)
    scenes = {case["scene_id"]: () for case in cases}
    argv = ["--results-dir", str(results), "--output-dir", str(tmp_path / "out")]
    for model in models:
        argv += ["--execution", f"{model}={dataset(tmp_path / model, scenes)}"]
    return report([*argv, "--margin-chart", str(chart)])


def _columns(image, color):
    """The columns of the pixels of `color`."""
    return np.flatnonzero((image == rgb(color)).all(axis=-1).any(axis=0))


def test_the_margin_chart_places_each_model_at_its_smallest_distance_above_a_line(tmp_path):
    cases = [
        {**CASE, "models": {"a": margin_run(True, 2.0, 0.8), "b": margin_run(False, -0.3)}},
        {**CASE, "scene_id": "far", "models": {"a": margin_run(None, 9.0), "b": margin_run(True)}},
    ]
    chart = tmp_path / "margins.png"
    assert margin_report(tmp_path, cases, ["a", "b"], chart) == 0
    image = np.asarray(Image.open(chart).convert("RGB"))
    legend = image.shape[0] // 4  # the legend's keys sit above the rows
    a, b = (_columns(image[legend:], color) for color in SERIES[:2])
    assert len(a) and len(b) and b.min() < a.min()  # b's -0.3 m is left of a's 0.8 m
    assert a.max() > image.shape[1] * 0.6  # a's 9 m sits at the right edge


@pytest.mark.parametrize(
    ("judge", "models", "chart", "named"),
    [
        ("yield_crossing", "a", "m.png", "no margin case"),
        ("margin", "abcde", "m.png", "at most 4 models"),
        ("margin", "a", "m.svg", "must end in .png"),
    ],
)
def test_a_margin_chart_it_cannot_draw_is_refused(tmp_path, capsys, judge, models, chart, named):
    runs = {model: margin_run(True, 1.0) for model in models}
    cases = [{**CASE, "judge": judge, "models": runs}]
    assert margin_report(tmp_path, cases, list(models), tmp_path / chart) == 2
    assert named in capsys.readouterr().err
