"""A user's mistake ends a command with one line on stderr and exit code 2; a programming error keeps its traceback."""

import contextlib
import datetime
import json
import logging
import math
from pathlib import Path

import pytest
import yaml

from e2e_devkit.cli import main
from e2e_devkit.common.errors import DevkitError, from_settings, refusing
from e2e_devkit.common.launch import LocalDistributedLauncher
from e2e_devkit.data.t4.datalists import AnchorDataList, RangeDataList, load_data_list
from e2e_devkit.data.t4.source import SceneSource
from e2e_devkit.evaluation.closed_loop import job
from e2e_devkit.evaluation.evaluators.builders import build_evaluators
from e2e_devkit.evaluation.open_loop.datalist import FORMAT, OpenLoopDataList
from e2e_devkit.evaluation.runtime.construction import factory
from tests.fixtures.closed_loop import closed_loop_listing

EVALUATORS = Path(__file__).parents[2] / "docs" / "examples" / "evaluators"
DRIVER = "e2e_devkit.drivers.constant_velocity:constant_velocity_driver"
DATE = datetime.date(2026, 12, 1)
SOURCE = {"factory": "e2e_devkit.data.t4.source:SceneSource", "kwargs": {"path": "nowhere.json"}}
OPEN = {
    "source": SOURCE,
    "driver": {"factory": DRIVER},
    "evaluators": {"error": {"type": "prediction_error"}},
}
CLOSED = {"input": {"data_list": "nowhere.json"}, "driver": {"factory": DRIVER}}
LATENCY = {"source": SOURCE, "driver": {"factory": DRIVER}, "scenes": 1}
JOBS = {
    "evaluate-scene-open-loop": (OPEN, "--output-dir"),
    "evaluate-closed-loop": (CLOSED, "--output-dir"),
    "measure-latency": (LATENCY, "--output"),
}


def refusal(capsys, argv: list[str]) -> str:
    """The one line `argv` is refused with."""
    capsys.readouterr()
    assert main(argv) == 2
    (line,) = capsys.readouterr().err.splitlines()
    return line


@pytest.mark.parametrize("command", JOBS)
@pytest.mark.parametrize(
    ("text", "message"),
    [
        (None, "No such file"),
        ("", "must hold an object"),
        ("a: [1\n", "while parsing a flow sequence"),
        (b"a: \xe9\n", "can't decode byte"),
    ],
)
def test_an_unreadable_config_is_one_line_naming_the_file(
    tmp_path, capsys, command, text, message
) -> None:
    path = tmp_path / "job.yaml"
    if text is not None:
        path.write_bytes(text if isinstance(text, bytes) else text.encode())
    line = refusal(capsys, [command, str(path), JOBS[command][1], str(tmp_path / "out")])
    assert line.startswith("t4e2e: error: ") and str(path) in line and message in line


@pytest.mark.parametrize("command", JOBS)
@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"drivr": 1}, "drivr"),
        ({"driver": {"factory": "nowhere:build"}}, "No module named 'nowhere'"),
        ({"driver": {"factory": f"{DRIVER}s"}}, "constant_velocity_drivers"),
        ({"driver": {"factory": "nowhere"}}, "module:callable"),
        ({"driver": {"factory": DRIVER, "kwargs": {"num_posess": 1}}}, "num_posess"),
        ({"driver": {"factory": DRIVER, "kwargs": None}}, "kwargs must be a mapping"),
        ({"driver": {"factory": DRIVER, "identity": 3}}, "driver.identity must be a mapping"),
        (
            {"driver": {"factory": DRIVER, "identity": {"artifacts": {"ckpt": "/no/such.ckpt"}}}},
            "driver.identity: [Errno 2] No such file or directory: '/no/such.ckpt'",
        ),
        # YAML reads an unquoted date as one.
        (
            {"driver": {"factory": DRIVER, "identity": {"preprocessing": {"version": DATE}}}},
            "inference identity.preprocessing.version is not JSON serializable: date",
        ),
        ({"driver": {"factory": DRIVER, "kwargs": {"num_poses": DATE}}}, "kwargs.num_poses is not"),
        (
            {"driver": {"factory": DRIVER, "identity": {"preprocessing": {"mean": math.nan}}}},
            "inference identity.preprocessing.mean must not contain non-finite floats",
        ),
    ],
)
def test_a_mistake_in_a_config_is_one_line_naming_it(
    tmp_path, capsys, command, change, message
) -> None:
    listing = tmp_path / "list.json"
    closed_loop_listing(tmp_path, 1).write(listing)
    config, output = JOBS[command]
    config = {**config, **change}
    if command == "evaluate-closed-loop":
        config["simulator"] = {"episode_s": 0.4}
    text = yaml.safe_dump(config).replace("nowhere.json", str(listing))
    (tmp_path / "job.yaml").write_text(text)
    argv = [command, str(tmp_path / "job.yaml"), output, str(tmp_path / "out"), "--device", "cpu"]
    assert message in refusal(capsys, argv)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"input": {"data_list": None}}, "input.data_list must be a path"),
        ({"executor": {"params": None}}, "executor params must be a mapping"),
        ({"executor": {"name": ["placed"]}}, "executor name must be a string"),
        ({"executor": {"params": {"half_window": "x"}}}, "executor: half_window must be an int"),
        (
            {"executor": {"name": "pure_pursuit", "params": {"lookahead_s": "x"}}},
            "executor: lookahead_s must be a finite number",
        ),
        (
            {"executor": {"name": "pure_pursuit", "params": {"steer_lag_s": -0.1}}},
            "executor: steer_lag_s must be at least 0.0",
        ),
        ({"perturbations": 3}, "perturbations must be a list"),
        ({"pass_conditions": {"groups": {"a": None}}}, "groups.a must be a mapping"),
        ({"mining": {"label": {"horizon_s": 0.33}}}, "mining.label.horizon_s"),
        ({"driver": {"factory": DRIVER, "identity": {"model_revision": 3}}}, "model revision"),
    ],
)
def test_a_closed_loop_config_is_refused_before_the_driver_is_built(
    tmp_path, monkeypatch, change, message
) -> None:
    monkeypatch.setattr(job, "build_driver", lambda *_a, **_k: pytest.fail("built"))
    listing = tmp_path / "list.json"
    closed_loop_listing(tmp_path, 1).write(listing)
    config = {**CLOSED, "input": {"data_list": str(listing)}, "simulator": {"episode_s": 0.4}}
    with pytest.raises(DevkitError, match=message):
        job.build_job({**config, **change}, "cpu")


def test_launch_ranks_reads_the_config_before_any_rank_starts(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(LocalDistributedLauncher, "run", lambda *_a, **_k: pytest.fail("started"))
    argv = ["evaluate-closed-loop", str(tmp_path / "nowhere.yaml"), "--output-dir", str(tmp_path)]
    assert "nowhere.yaml" in refusal(capsys, [*argv, "--device", "cpu", "--launch-ranks", "2"])


@pytest.mark.parametrize("command", JOBS)
def test_a_missing_data_list_is_one_line_naming_the_file(tmp_path, capsys, command) -> None:
    config, output = JOBS[command]
    (tmp_path / "job.yaml").write_text(json.dumps(config))
    argv = [command, str(tmp_path / "job.yaml"), output, str(tmp_path / "out"), "--device", "cpu"]
    assert "nowhere.json" in refusal(capsys, argv)


@pytest.mark.parametrize(
    "read",
    [load_data_list, AnchorDataList.load, RangeDataList.load, SceneSource, OpenLoopDataList],
)
@pytest.mark.parametrize("text", [None, "", "{", "[]", '{"format": "something"}'])
def test_every_reader_of_a_list_refuses_a_file_it_cannot_read(tmp_path, read, text) -> None:
    path = tmp_path / "list.json"
    if text is not None:
        path.write_text(text)
    with pytest.raises(DevkitError, match=str(path)):
        read(path)


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"history": 0}, "history must be at least 1"),
        ({"cases": []}, "nonempty open-loop cases"),
        ({"datasets": None}, "datasets must be a mapping"),
        ({"datasets": {"a": {"path": "gone.json"}}}, "gone.json"),
        ({"datasets": {"a": {"path": "list.json"}}}, "a: dataset index changed"),
        ({}, "unknown dataset a"),
    ],
)
def test_a_mistake_in_an_open_loop_list_is_refused_naming_the_list(
    tmp_path, change, message
) -> None:
    path = tmp_path / "list.json"
    case = {"id": "c", "dataset": "a", "scene_id": "s"}
    path.write_text(json.dumps({"format": FORMAT, "datasets": {}, "cases": [case], **change}))
    with pytest.raises(DevkitError, match=message) as refused:
        OpenLoopDataList(path)
    assert str(tmp_path) in str(refused.value)


@pytest.mark.parametrize(
    ("change", "arguments", "message"),
    [
        ({"samples": "x"}, {}, "requires a samples list"),
        ({"maps": 3}, {}, "map paths"),
        ({"profile_sha256": "0" * 64}, {}, "profile"),
        ({}, {"history": 0}, "history must be at least 1"),
        ({}, {"validate": "yes"}, "validate must be a boolean"),
        ({}, {"sensors": "lidar"}, "sensors must be a SensorRequest, not 'lidar'"),
        ({}, {"scene_tags": "tags/v1"}, "scene_tags must be a sequence of TagSets, not str"),
        ({}, {"scene_tags": ["tags/v1"]}, "scene_tags must be a sequence of TagSets, not of str"),
        ({}, {"scene_tags": 3}, "scene_tags must be a sequence of TagSets, not int"),
    ],
)
def test_a_mistake_in_a_dataset_index_or_a_source_argument_is_refused(
    tmp_path, change, arguments, message
) -> None:
    index = closed_loop_listing(tmp_path, 1).dataset.path
    index.write_text(json.dumps({**json.loads(index.read_text()), **change}))
    with pytest.raises(DevkitError, match=message) as refused:
        SceneSource(index, **arguments)
    assert str(index) in str(refused.value)


def test_a_source_argument_is_refused_without_printing_the_rows_of_the_list(tmp_path) -> None:
    with pytest.raises(DevkitError, match="path must be a path or string"):
        SceneSource(None)
    with pytest.raises(DevkitError, match="^the data list: history must be at least 1$"):
        SceneSource(closed_loop_listing(tmp_path, 1), history=0)


@pytest.mark.parametrize("kind", ["prediction_error", "margin", "proposal_score", "arrival"])
def test_an_unknown_evaluator_option_is_refused(kind) -> None:
    """Whether the evaluator names its settings, passes them to a config class or checks them itself."""
    with pytest.raises(DevkitError, match=f"^evaluators.judge: .*{kind}.*horizn_s"):
        build_evaluators({"judge": {"type": kind, "horizn_s": 3}})


def test_a_device_that_does_not_exist_is_one_line(tmp_path, capsys) -> None:
    for command, (config, output) in JOBS.items():
        (tmp_path / "job.yaml").write_text(json.dumps(config))
        argv = [command, str(tmp_path / "job.yaml"), output, str(tmp_path / "out")]
        assert "'cud' is not a torch device" in refusal(capsys, [*argv, "--device", "cud"])


def test_an_error_inside_the_users_factory_keeps_its_traceback(tmp_path, monkeypatch) -> None:
    """Only the factory's name and arguments are the user's input; what it raises is a bug to see."""
    (tmp_path / "my_model.py").write_text(
        "def build(size=1):\n    return int('no number')\n\ndef typo():\n    return build(sise=1)\n"
    )
    (tmp_path / "my_broken.py").write_text("import nowhere_to_be_found\n")
    monkeypatch.syspath_prepend(tmp_path)
    with pytest.raises(ValueError, match="invalid literal") as bug:
        factory({"factory": "my_model:build"})
    assert not isinstance(bug.value, DevkitError)
    with pytest.raises(TypeError, match="sise"):
        factory({"factory": "my_model:typo"})
    with pytest.raises(ModuleNotFoundError, match="nowhere_to_be_found"):
        factory({"factory": "my_broken:build"})
    with pytest.raises(DevkitError, match="not a callable"):
        factory({"factory": "my_model:__name__"})


def test_a_decorated_factory_takes_the_arguments_of_its_wrapper(tmp_path, monkeypatch) -> None:
    (tmp_path / "my_decorated.py").write_text(
        "import functools\n\ndef sized(function):\n    @functools.wraps(function)\n"
        "    def wrapper(size):\n        return function() * size\n    return wrapper\n\n"
        "@sized\ndef build():\n    return 'x'\n"
    )
    monkeypatch.syspath_prepend(tmp_path)
    assert factory({"factory": "my_decorated:build", "kwargs": {"size": 3}}) == "xxx"
    with pytest.raises(DevkitError, match="size"):
        factory({"factory": "my_decorated:build"})


def test_only_what_reads_the_input_is_refused() -> None:
    class List:
        def __str__(self) -> str:
            pytest.fail("a data list prints every row: name it only in a refusal")

    with refusing(List()):
        pass
    with pytest.raises(DevkitError, match="^job.yaml: two lines$"), refusing("job.yaml"):
        raise ValueError("two\n   lines")
    with pytest.raises(DevkitError, match="^job.yaml is empty$"), refusing("job.yaml"):
        raise ValueError("job.yaml is empty")
    with pytest.raises(TypeError), refusing("job.yaml"):
        raise TypeError("a bug")
    with pytest.raises(DevkitError, match="executor: .*'nam'"):
        from_settings(lambda name="placed": name, {"nam": "placed"}, "executor")


@pytest.mark.parametrize("example", sorted(EVALUATORS.glob("*.yaml")), ids=lambda path: path.stem)
def test_a_setting_of_the_wrong_type_is_refused_by_every_evaluator(example) -> None:
    """Each setting of an example config in turn: another type is taken or refused, never another error."""
    for settings in yaml.safe_load(example.read_text())["evaluators"].values():
        for name in settings.keys() - {"type"}:
            for wrong in (None, "x", 3, [None], {"x": 1}):
                with contextlib.suppress(DevkitError):
                    build_evaluators({"judge": {**settings, name: wrong}})


@pytest.mark.parametrize(
    ("statement", "message"),
    [
        ("SELEC 1", "^Parser Error"),
        ("SELECT CAST(if(i = 900000, 'x', '1') AS INT) FROM range(1000000) t(i)", "^[A-Z]"),
        ("", "a catalog runs only one statement"),
        ("-- a comment", "a catalog runs only one statement"),
    ],
)
@pytest.mark.parametrize("run", ["sql", "rows"])
def test_a_statement_duckdb_refuses_is_a_refusal(run, statement, message) -> None:
    duckdb = pytest.importorskip("duckdb")
    from e2e_devkit.database.catalog.query import Catalog

    catalog = object.__new__(Catalog)
    catalog._db = duckdb.connect()
    with pytest.raises(DevkitError, match=message):
        getattr(catalog, run)(statement)


def test_datalist_options_that_do_not_fit_are_one_line(tmp_path, capsys) -> None:
    argv = ["datalist", "--catalog", str(tmp_path), "--output", str(tmp_path / "list.json")]
    argv += ["--camera-names", "front", "--no-build-log"]
    assert "hz must be a positive divisor" in refusal(capsys, [*argv, "--hz", "3"])


def test_verbose_shows_where_a_refusal_was_raised(capsys, caplog) -> None:
    with caplog.at_level(logging.DEBUG, logger="e2e_devkit"):
        assert main(["evaluate-closed-loop", "nowhere.yaml"]) == 2
    (record,) = [r for r in caplog.records if r.exc_info]
    assert record.levelno == logging.DEBUG and "read_config" in caplog.text
