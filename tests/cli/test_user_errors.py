"""A user's mistake ends a command with one line on stderr and exit code 2; a programming error keeps its traceback."""

import json
import logging

import pytest

from e2e_devkit.cli import main
from e2e_devkit.common.errors import DevkitError, from_settings, refusing
from e2e_devkit.data.t4.datalists import load_data_list
from e2e_devkit.data.t4.source import SceneSource
from e2e_devkit.evaluation.evaluators.builders import build_evaluators
from e2e_devkit.evaluation.open_loop.datalist import OpenLoopDataList
from e2e_devkit.evaluation.runtime.construction import factory
from tests.fixtures.closed_loop import closed_loop_listing

DRIVER = "e2e_devkit.drivers.constant_velocity:constant_velocity_driver"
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
    ],
)
def test_a_mistake_in_a_config_is_one_line_naming_it(
    tmp_path, capsys, command, change, message
) -> None:
    listing = tmp_path / "list.json"
    closed_loop_listing(tmp_path, 1).write(listing)
    job, output = JOBS[command]
    job = json.loads(json.dumps({**job, **change}).replace("nowhere.json", str(listing)))
    if command == "evaluate-closed-loop":
        job["simulator"] = {"episode_s": 0.4}
    (tmp_path / "job.yaml").write_text(json.dumps(job))
    argv = [command, str(tmp_path / "job.yaml"), output, str(tmp_path / "out"), "--device", "cpu"]
    assert message in refusal(capsys, argv)


@pytest.mark.parametrize("command", JOBS)
def test_a_missing_data_list_is_one_line_naming_the_file(tmp_path, capsys, command) -> None:
    job, output = JOBS[command]
    (tmp_path / "job.yaml").write_text(json.dumps(job))
    argv = [command, str(tmp_path / "job.yaml"), output, str(tmp_path / "out"), "--device", "cpu"]
    assert "nowhere.json" in refusal(capsys, argv)


@pytest.mark.parametrize("read", [load_data_list, SceneSource, OpenLoopDataList])
@pytest.mark.parametrize("text", [None, "", "{", "[]", '{"format": "something"}'])
def test_every_reader_of_a_list_refuses_a_file_it_cannot_read(tmp_path, read, text) -> None:
    path = tmp_path / "list.json"
    if text is not None:
        path.write_text(text)
    with pytest.raises(DevkitError, match=str(path)):
        read(path)


@pytest.mark.parametrize("kind", ["prediction_error", "margin", "arrival"])
def test_an_unknown_evaluator_option_is_refused(kind) -> None:
    """Whether the evaluator names its settings, passes them to a config class or checks them itself."""
    with pytest.raises(DevkitError, match="horizn_s"):
        build_evaluators({"judge": {"type": kind, "horizn_s": 3}})


def test_a_device_that_does_not_exist_is_one_line(tmp_path, capsys) -> None:
    for command, (job, output) in JOBS.items():
        (tmp_path / "job.yaml").write_text(json.dumps(job))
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


def test_verbose_shows_where_a_refusal_was_raised(capsys, caplog) -> None:
    with caplog.at_level(logging.DEBUG, logger="e2e_devkit"):
        assert main(["evaluate-closed-loop", "nowhere.yaml"]) == 2
    (record,) = [r for r in caplog.records if r.exc_info]
    assert record.levelno == logging.DEBUG and "read_config" in caplog.text
