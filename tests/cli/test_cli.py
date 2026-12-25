"""Every command in the tree is reachable and says what it does; the helpers every entry point shares."""

from __future__ import annotations

import argparse
import importlib
from pathlib import Path

import pytest

from e2e_devkit.cli import COMMANDS, build_parser, command_module, main
from e2e_devkit.cli.options import (
    CliError,
    add_run_options,
    parse_named_paths,
    rank_of,
)
from e2e_devkit.common.extras import require_extra
from tests.fixtures.cli import datalist_args, parse


def _walk(parser, prefix=()):
    """Yield ``(path, parser)`` for the tree and every subcommand in it."""

    yield prefix, parser
    for action in parser._actions:
        if isinstance(action, argparse._SubParsersAction):
            for name, sub in action.choices.items():
                yield from _walk(sub, (*prefix, name))


ALL = list(_walk(build_parser()))


#: Every command the devkit ships, as the path you type.  The walk below
#: parametrises over whatever the tree happens to hold, so a command that
#: vanishes would take its own test with it and leave the suite green.  This
#: is the list that notices.
SHIPPED = {
    ("database",),
    ("database", "catalog"),
    ("database", "catalog", "build"),
    ("database", "catalog", "check"),
    ("database", "catalog", "prune"),
    ("database", "catalog", "refresh"),
    ("database", "catalog", "scenes"),
    ("database", "catalog", "sql"),
    ("database", "catalog", "stats"),
    ("database", "audits"),
    ("database", "audits", "extent"),
    ("database", "audits", "geometry"),
    ("database", "audits", "backup"),
    ("database", "audits", "init"),
    ("database", "audits", "reconcile"),
    ("database", "audits", "sql"),
    ("database", "audits", "stats"),
    ("datalist",),
    ("evaluate-scene-open-loop",),
    ("evaluate-closed-loop",),
    ("evaluate-executed-scenes",),
    ("closed-loop-report",),
    ("store-executed-scenes",),
    ("measure-latency",),
    ("visualize",),
}


def test_the_tree_has_the_commands_the_design_names():
    assert {path for path, _ in ALL if path} >= SHIPPED


@pytest.mark.parametrize("path", [p for p, _ in ALL if p], ids=lambda p: " ".join(p))
def test_every_command_has_help_and_a_description(path):
    _, parser = next(entry for entry in ALL if entry[0] == path)
    assert parser.format_help()
    # A command with no help text is one nobody can discover.
    assert parser.description or parser.format_usage()


@pytest.mark.parametrize("path", [p for p, _ in ALL if p], ids=lambda p: " ".join(p))
def test_help_exits_zero_or_names_the_missing_extra(path, capsys):
    """A command either helps, or says which extra would let it.

    Never a traceback: a reader who typed ``--help`` has no way to connect
    ``No module named 'pytorch_lightning'`` to ``pip install e2e-devkit[training]``.  Nothing is
    excused from this.
    """

    try:
        code = main([*path, "--help"])
    except SystemExit as exit_info:
        code = exit_info.code
    captured = capsys.readouterr()
    if code == 0:
        assert captured.out
    else:
        assert "extra" in captured.err, f"{path}: exited {code} without naming an extra"


def test_no_command_prints_the_tree(capsys):
    assert main([]) == 0
    assert "COMMAND" in capsys.readouterr().out


def test_an_unknown_command_fails_loudly():
    with pytest.raises(SystemExit) as exit_info:
        main(["definitely-not-a-command"])
    assert exit_info.value.code != 0


def test_every_command_is_an_add_arguments_run_pair_registered_with_its_docstring_help():
    top = next(a for a in build_parser()._actions if isinstance(a, argparse._SubParsersAction))
    helps = {choice.dest: choice.help for choice in top._choices_actions}
    assert set(helps) == set(COMMANDS)
    for name in COMMANDS:
        module = command_module(name)
        command = importlib.import_module(module)
        assert module == f"e2e_devkit.cli.{name.replace('-', '_')}"
        assert callable(command.add_arguments) and callable(command.run)
        assert helps[name] == command.__doc__.strip().splitlines()[0]
        assert not hasattr(command, "main"), f"{module}: one entry point, cli.main"


@pytest.fixture(autouse=True)
def pyproject_extras(monkeypatch):
    """The distribution's metadata as `pyproject.toml` declares it, not as the installed copy was built."""
    from pathlib import Path

    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib

    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    extras = tomllib.loads(pyproject.read_text())["project"]["optional-dependencies"]
    monkeypatch.setattr(
        "e2e_devkit.common.extras.metadata.requires",
        lambda _: [f"{r}; extra == '{e}'" for e, rs in extras.items() for r in rs],
    )


def _patch_run(monkeypatch, command, run):
    monkeypatch.setattr(f"e2e_devkit.cli.{command}.run", run)


def test_a_missing_extra_in_a_command_is_one_line_naming_the_install_and_exit_2(
    monkeypatch, capsys
):
    def run(_args):
        require_extra("tdigest")

    monkeypatch.setattr("e2e_devkit.common.extras.import_module", _raise_missing("tdigest"))
    _patch_run(monkeypatch, "evaluate_closed_loop", run)
    assert main(["evaluate-closed-loop", "job.yaml"]) == 2
    err = capsys.readouterr().err
    assert "pip install 'e2e-devkit[closed-loop]'" in err and err.count("\n") == 1


def test_a_refusal_is_one_line_on_stderr_and_exit_2(monkeypatch, capsys):
    from e2e_devkit.cli.options import fail

    def refuse(_args):
        fail("no such thing")

    _patch_run(monkeypatch, "measure_latency", refuse)
    assert main(["measure-latency", "job.yaml", "--output", "r.json"]) == 2
    assert capsys.readouterr().err == "t4e2e: error: no such thing\n"


@pytest.mark.parametrize(
    ("command", "options"),
    [
        (
            "datalist --catalog c --camera-names none --output l.json",
            "--max-scenes=0 --limit-per-scene=-1 --center-stride=0 --workers=0 --max-ego-accel=nan",
        ),
        ("database catalog build --root r --output-dir c", "--workers=-1"),
        ("database catalog prune --catalog c", "--keep=-1 --older-than=-1 --older-than=nan"),
        ("database catalog scenes --catalog c", "--limit=-1"),
        ("database audits geometry --db s --catalog c", "--max-distance-m=-5 --max-distance-m=inf"),
        ("database audits extent --db s --catalog c", "--max-extent-m=nan --min-extent-m=-1"),
        ("evaluate-closed-loop job.yaml", "--launch-ranks=0"),
        ("evaluate-scene-open-loop job.yaml --output-dir o", "--launch-ranks=-1"),
        ("store-executed-scenes --recorded r --runs j --output-dir o", "--workers=0"),
    ],
)
def test_a_number_below_what_an_option_takes_is_refused_by_the_parser(
    command, options, capsys, tmp_path, monkeypatch
):
    monkeypatch.chdir(tmp_path)  # the paths are relative: an option let through writes here
    for option in options.split():
        with pytest.raises(SystemExit) as refused:
            main([*command.split(), option])
        assert refused.value.code == 2
        error = capsys.readouterr().err.splitlines()[-1]
        assert f"argument {option.partition('=')[0]}: must be at least" in error


def test_zero_keeps_its_meaning_where_an_option_gives_it_one():
    prune = ["prune", "--catalog", "c", "--keep", "0", "--older-than", "0"]
    args = parse("database", ["catalog", *prune])
    assert (args.keep, args.older_than) == (0, 0.0)
    assert parse("database", ["catalog", "scenes", "--catalog", "c", "--limit", "0"]).limit == 0
    assert (
        datalist_args(
            ["--catalog", "c", "--camera-names", "none", "--output", "l", "--max-ego-accel", "0"]
        ).max_ego_accel
        == 0
    )


def test_logging_is_configured_once_for_every_command_by_v_and_q(monkeypatch):
    import logging

    levels = []
    _patch_run(monkeypatch, "measure_latency", lambda _args: levels.append(0))
    monkeypatch.setattr(logging, "basicConfig", lambda **kw: levels.append(kw["level"]))
    for flags, level in (([], logging.INFO), (["-v"], logging.DEBUG), (["-q"], logging.WARNING)):
        levels.clear()
        main([*flags, "measure-latency", "job.yaml", "--output", "r.json"])
        assert levels[0] == level
    levels.clear()
    main(["measure-latency", "job.yaml", "--output", "r.json", "-q"])  # anywhere on the line
    assert levels[0] == logging.WARNING


def test_a_command_gets_its_own_command_line_without_the_logging_flags(monkeypatch):
    seen = []
    _patch_run(monkeypatch, "measure_latency", lambda args: seen.append(args.argv))
    main(["-v", "measure-latency", "job.yaml", "--output", "r.json", "-q"])
    assert seen == [["measure-latency", "job.yaml", "--output", "r.json"]]


def test_an_unmapped_import_failing_inside_a_command_still_propagates(monkeypatch):
    def run(_args):
        raise ModuleNotFoundError("No module named 'nowhere'", name="nowhere")

    _patch_run(monkeypatch, "measure_latency", run)
    with pytest.raises(ModuleNotFoundError, match="nowhere"):
        main(["measure-latency", "job.yaml", "--output", "r.json"])


def _raise_missing(name):
    def fail(module):
        raise ModuleNotFoundError(f"No module named {name!r}", name=name)

    return fail


def test_database_metadata_requires_an_explicit_store(capsys):
    with pytest.raises(SystemExit) as raised:
        main(["database", "audits", "init"])
    assert raised.value.code == 2
    assert "--db" in capsys.readouterr().err


def test_metadata_commands_work_with_a_standalone_parser(tmp_path, monkeypatch, capsys):
    import json
    import shlex
    import sys

    from e2e_devkit.cli.database import add_arguments, run
    from e2e_devkit.database.audits.connection import init_audits

    parser = argparse.ArgumentParser(prog="store-admin")
    add_arguments(parser)
    store = init_audits(tmp_path / "audits.sqlite")
    out = tmp_path / "backup.sqlite"
    raw = ["audits", "backup", "--db", str(store), "--output", str(out)]
    vector = [parser.prog, *raw]
    monkeypatch.setattr(sys, "argv", vector)
    args = parser.parse_args(raw)

    assert run(args) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["provenance"]["command"] == shlex.join(vector)
    assert out.is_file()


@pytest.fixture
def relaunched(monkeypatch):
    """The command lines `--launch-ranks` starts, without starting them."""
    from e2e_devkit.common.launch import DistributedLaunchResult, LocalDistributedLauncher

    commands = []

    def run(self, command, *, merge=None):
        commands.append(list(command))
        return DistributedLaunchResult("run", "completed", self.world_size, ())

    monkeypatch.setattr(LocalDistributedLauncher, "run", run)
    return commands


@pytest.mark.parametrize("option", [["--rank", "0"], ["--world-size=1"]])
def test_launch_ranks_refuses_an_explicit_rank_or_world_size(relaunched, tmp_path, option, capsys):
    args = [
        "evaluate-closed-loop",
        "job.yaml",
        "--output-dir",
        str(tmp_path),
        "--launch-ranks",
        "2",
    ]
    assert main([*args, *option]) == 2
    assert "--rank and --world-size" in capsys.readouterr().err
    assert relaunched == []


@pytest.mark.parametrize(("rows", "code"), [("", 0), ("route-a,RuntimeError('x')\n", 1)])
def test_launched_closed_loop_exits_1_when_the_merged_failures_list_a_route(
    monkeypatch, tmp_path, rows, code
):
    from e2e_devkit.common.launch import DistributedLaunchResult, LocalDistributedLauncher

    def merge_ranks(_ranks, merged):
        merged.mkdir()
        (merged / "failures.csv").write_text("route,error\n" + rows)

    def run(self, command, *, merge=None):
        merge()
        return DistributedLaunchResult("run", "completed", self.world_size, ())

    monkeypatch.setattr(LocalDistributedLauncher, "run", run)
    monkeypatch.setattr("e2e_devkit.evaluation.closed_loop.job.merge_ranks", merge_ranks)
    args = [
        "evaluate-closed-loop",
        "job.yaml",
        "--output-dir",
        str(tmp_path),
        "--launch-ranks",
        "2",
    ]
    assert main(args) == code


@pytest.mark.parametrize("flag", ["-v", "-q"])
def test_launched_ranks_log_at_the_level_the_launcher_was_given(relaunched, tmp_path, flag):
    # The ranks are not started, so stand in for the clean merge the exit code reads.
    (tmp_path / "merged").mkdir()
    (tmp_path / "merged" / "failures.csv").write_text("route,error\n")
    args = [
        "evaluate-closed-loop",
        "job.yaml",
        "--output-dir",
        str(tmp_path),
        "--launch-ranks",
        "2",
    ]
    assert main([flag, *args]) == 0
    (command,) = relaunched
    assert flag in command
    assert "--launch-ranks" not in command


@pytest.mark.parametrize("module", [command_module(name) for name in COMMANDS])
def test_a_command_module_imports_no_torch(module):
    """Building the command tree imports every module, so `t4e2e --help` pays for what they import."""
    import subprocess
    import sys

    code = f"import sys, {module}; assert 'torch' not in sys.modules"
    subprocess.run([sys.executable, "-c", code], check=True)


def test_named_paths_are_unique_name_equals_path():
    assert parse_named_paths(["a=x/index.json", "b=y"], "--execution") == {
        "a": Path("x/index.json"),
        "b": Path("y"),
    }
    for bad in (["a"], ["=p"], ["a="], ["a=p", "a=q"]):
        with pytest.raises(CliError, match="--execution"):
            parse_named_paths(bad, "--execution")


def test_run_options_default_from_the_launcher_environment(monkeypatch):
    monkeypatch.setenv("RANK", "2")
    monkeypatch.setenv("WORLD_SIZE", "4")
    parser = argparse.ArgumentParser()
    add_run_options(parser)
    info = rank_of(parser.parse_args([]))
    assert (info.rank, info.world_size, info.launched) == (2, 4, True)
    explicit = rank_of(parser.parse_args(["--rank", "1", "--world-size", "2", "--device", "cpu"]))
    assert (explicit.rank, explicit.world_size) == (1, 2)
    with pytest.raises(CliError):
        rank_of(parser.parse_args(["--rank", "5"]))


@pytest.mark.parametrize(
    "argv",
    [
        ["evaluate-scene-open-loop", "job.yaml", "--output-dir", ""],
        ["evaluate-closed-loop", "job.yaml", "--output-dir", " "],
        ["measure-latency", "job.yaml", "--output", ""],
        ["visualize", "--data-list", "l.json", "--output", ""],
        ["datalist", "--catalog", "i", "--camera-names", "none", "--output", ""],
    ],
)
def test_an_empty_output_is_refused_before_anything_runs(argv, capsys):
    """``Path("")`` is the current directory, which a merge would clear."""
    with pytest.raises(SystemExit) as refused:
        main(argv)
    assert refused.value.code == 2 and "must name a path" in capsys.readouterr().err


def test_an_abbreviated_long_option_is_refused(capsys):
    """One spelling per option: the old ``--out``, a prefix of ``--output``, does not match it."""
    with pytest.raises(SystemExit):
        main(["datalist", "--catalog", "i", "--camera-names", "none", "--out", "o.json"])
    # With every other required option given, only an unmatched --out leaves --output missing.
    assert "the following arguments are required: --output" in capsys.readouterr().err


def test_north_up_is_refused_for_the_front_view(capsys):
    assert main(["visualize", "--data-list", "l.json", "--output", "o.png", "--north-up"]) == 2
    assert "--north-up draws the BEV view only" in capsys.readouterr().err


def test_north_up_is_refused_with_rollouts(capsys):
    argv = ["visualize", "--data-list", "l.json", "--output", "o.mp4", "--view", "bev"]
    assert main([*argv, "--rollout", "a=rollout.jsonl", "--north-up"]) == 2
    assert "--north-up does not draw --rollout videos" in capsys.readouterr().err
