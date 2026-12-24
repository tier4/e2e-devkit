"""Judge stored executed Scenes against their recordings, as the recordings' case tags say.

Example:
  t4e2e evaluate-executed-scenes --recorded human/index.json \\
    --execution model-a=run-a/index.json --execution model-b=run-b/index.json \\
    --evaluators evaluators.yaml --output-dir results/

evaluators.yaml has the usual ``evaluators`` mapping (docs/examples/executed_scenes.yaml)
with a ``margin``, a ``yield_crossing``, a ``lead_departure`` and, for lane changes,
avoidances and pull-outs, a ``lane_goal`` instance (and, optional, a ``turn_indicator_on``
one), one of each at most; an evaluator that judges no episodes is refused. Each recorded Scene's case tags
(``evaluation.closed_loop.cases``) choose its judges and their scenarios: lane
changes, avoidances and pull-outs go to the margin evaluator and the lane goal, pedestrian and vehicle yields to the yield
evaluator, departures behind a lead vehicle to the lead-departure evaluator; a Scene
whose judge is not in the file is left out, and a lane change, avoidance or pull-out is
refused when the file has a margin but no lane_goal instance. The recorded Scene may
start before its episode (the model's history context): the case's ``start_row`` is
the row the episode starts at, and the rows before it are cut from the recording and
every run.

Each recording is prepared once (its checks, joins and reference) and every
model's run of it is joined to it and judged. A Scene the case policy or the join
refuses is listed with every reason (a Scene can also have judged cases); the command writes the rest and exits 1. An
execution that lacks a Scene has no run of it. Writes ``<output-dir>/results_<rank>.json``, a
rank record of this run (the recorded and executed datasets as the rank opened them,
``SceneSource.snapshot``, and the judges' settings) and devkit:
every judged case with its label, level, judge, scenario, the recording's track
aliases, the run's observations the join dropped on tracker switch rows and, per
model, ``passed`` (true, false, or null without a verdict; for a lane-goal case the
margin's and the lane goal's together) with the evaluator's ``result`` (and the
``lane_goal`` and ``turn_indicator_on`` results; the latter never changes ``passed``). ``t4e2e closed-loop-report`` joins the results with the
simulator's verdicts.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from e2e_devkit.cli.options import (
    CliError,
    add_device_option,
    add_rank_options,
    device_of,
    output_path,
    parse_named_paths,
    rank_of,
)
from e2e_devkit.common.artifact_io import fingerprint, read_config
from e2e_devkit.common.launch import RankInfo, write_rank_record


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--recorded", type=Path, required=True)
    parser.add_argument("--execution", action="append", required=True, metavar="MODEL=INDEX")
    parser.add_argument("--evaluators", type=Path, required=True)
    parser.add_argument("--output-dir", type=output_path, required=True)
    add_device_option(parser, default=None)
    add_rank_options(parser)


def run(args: argparse.Namespace) -> int:
    from contextlib import ExitStack, closing

    from e2e_devkit.data.t4.source import SceneSource
    from e2e_devkit.evaluation.closed_loop.executed_scenes import (
        judge_executed_scenes,
        judge_settings,
    )
    from e2e_devkit.evaluation.runner import EvaluationRunner
    from e2e_devkit.evaluation.runtime.scoring_identity import scoring_identity

    info = rank_of(args)
    destination = args.output_dir / f"results_{info.rank}.json"
    destination.unlink(missing_ok=True)  # a record means a complete rank of this run
    try:
        settings = read_config(args.evaluators)
        evaluation = EvaluationRunner(
            judge_settings(settings, None if args.device is None else str(device_of(args)))
        )
        scoring = scoring_identity(settings["evaluators"])
    except (ValueError, KeyError) as problem:
        raise CliError(str(problem)) from problem
    named = parse_named_paths(args.execution, "--execution")
    recorded_path = str(args.recorded.resolve())
    with ExitStack() as stack:
        recorded = stack.enter_context(closing(SceneSource(args.recorded)))
        executions = {
            name: stack.enter_context(closing(SceneSource(path))) for name, path in named.items()
        }

        def snapshots() -> dict[str, str | dict[str, str]]:
            return {
                "recorded": recorded.snapshot(),
                "executions": {name: source.snapshot() for name, source in executions.items()},
            }

        # What this rank judged: the datasets as its sources opened them (a dataset republished
        # at the same path between ranks is another run), and the judges.
        opened = snapshots()
        run = fingerprint(
            {
                **opened,
                "judges": {
                    name: entry["fingerprint"] for name, entry in scoring["evaluators"].items()
                },
            }
        )
        results = judge_executed_scenes(
            recorded, executions, evaluation, rank=info.rank, world_size=info.world_size
        )
        if snapshots() != opened:
            raise CliError("a Scene file changed while this rank judged it; rerun the rank")
    write_rank_record(
        destination,
        RankInfo(info.rank, info.world_size),
        run,
        recorded=recorded_path,
        models=sorted(named),
        execution_snapshots=opened["executions"],
        scoring_identity=scoring,
        **results,
    )
    print(
        f"{len(results['judged'])} judged cases; {len(results['unjudged_labels'])} Scenes with"
        f" labels no judge scores; {len(results['refused'])} Scenes refused"
    )
    return 1 if results["refused"] else 0
