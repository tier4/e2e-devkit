"""One table of closed-loop results: each run's simulator verdict and its judge's verdict.

Example:
  t4e2e closed-loop-report --results-dir results/ \\
    --execution a=a/index.json --execution b=b/index.json --output-dir report/

--results-dir is the output directory of `t4e2e evaluate-executed-scenes`: its
`results_<rank>.json` must be every rank of one run, judged by one devkit; a missing rank,
or ranks of different runs or devkits, stop the command. Each --execution is one model's
executed dataset (`t4e2e store-executed-scenes`). The model and Scene IDs must match the
judged runs, along with any recorded execution snapshots. The ``simulator_result`` tags
give the simulator's own verdict (passed, failure or error; no tag: none was given).

A run passes when its judge passed it and the simulator did not fail it (failure
or error). A run the judge has no verdict for (the model did not run the Scene, or
the verdict is null) is "not judged" and does not pass. Writes <output-dir>/report.json
(the judges' scoring identity and every run) and <output-dir>/summary.md (per model: runs
passed, per label and level). --margin-chart also draws the margin cases as a .png: one row per
case, one dot per model at its smallest distance above the line of a counted road user.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from io import BytesIO
from pathlib import Path

from e2e_devkit.cli.options import fail, output_path, parse_named_paths
from e2e_devkit.common.artifact_io import write_bytes_atomic, write_json_atomic
from e2e_devkit.common.launch import read_rank_records
from e2e_devkit.data.rosbag.execution import SIMULATOR_RESULT


def _ranks(directory: Path) -> list[dict]:
    """The `results_<rank>.json` of every rank in `directory`, as many as rank 0 says ran."""
    first = directory / "results_0.json"
    try:
        world_size = json.loads(first.read_text())["world_size"]
    except (UnicodeDecodeError, json.JSONDecodeError, KeyError, TypeError) as error:
        raise ValueError(
            f"{first} is not a rank result of evaluate-executed-scenes: {error}"
        ) from error
    except FileNotFoundError as missing:
        raise ValueError(f"{first}: no such rank result; did every rank finish?") from missing
    try:
        return read_rank_records([directory / f"results_{rank}.json" for rank in range(world_size)])
    except FileNotFoundError as missing:
        raise ValueError(
            f"{missing.filename}: no such rank result; did every rank finish?"
        ) from missing


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("--results-dir", type=Path, required=True)
    parser.add_argument("--execution", action="append", required=True, metavar="MODEL=INDEX")
    parser.add_argument("--output-dir", type=output_path, required=True)
    parser.add_argument(
        "--margin-chart",
        type=output_path,
        help="also draw the margin cases as this .png: a row per case, a dot per model",
    )


def run(args: argparse.Namespace) -> int:
    from e2e_devkit.data.t4.source import SceneSource

    if args.margin_chart is not None and args.margin_chart.suffix.lower() != ".png":
        fail("--margin-chart must end in .png")
    try:
        results = _ranks(args.results_dir)
    except ValueError as problem:
        fail(str(problem))
    snapshots = results[0].get("execution_snapshots")
    simulator: dict[str, dict[str, str | None]] = {}
    for name, path in parse_named_paths(args.execution, "--execution").items():
        if name not in results[0].get("models", ()):
            fail(f"no results for model {name!r}")
        with SceneSource(path, validate=False) as source:
            if snapshots is not None and snapshots.get(name) != source.snapshot():
                fail(f"{path} does not match the judged execution snapshot for model {name!r}")
            runs = simulator[name] = {}
            for index in range(len(source)):
                metadata = source.sample_metadata(index)
                given = [
                    tag.partition(":")[2]
                    for tag in metadata.tags
                    if tag.partition(":")[0] == SIMULATOR_RESULT
                ]
                runs[metadata.scene_id] = given[0] if given else None
    judged = [case for result in results for case in result["judged"]]
    identities = [(case["scene_id"], case["judge"]) for case in judged]
    if len(identities) != len(set(identities)):
        fail("a Scene and judge have results in two files")
    refused = {scene: why for result in results for scene, why in result["refused"].items()}
    rows = []
    for case in judged:
        for model, runs in simulator.items():
            ran = case["scene_id"] in runs
            if ran != (model in case["models"]):
                fail(
                    f"execution and results disagree for model {model!r}, Scene {case['scene_id']!r}"
                )
            sim = runs.get(case["scene_id"])
            judge = case["models"].get(model, {}).get("passed")
            rows.append(
                {
                    **{
                        k: v
                        for k, v in case.items()
                        if k in ("scene_id", "label", "difficulty", "judge")
                    },
                    "model": model,
                    "simulator": "no run" if not ran else "none given" if sim is None else sim,
                    "judged": "not judged" if judge is None else ("passed" if judge else "failed"),
                    "passed": bool(judge) and sim in (None, "passed"),
                }
            )
    write_json_atomic(
        args.output_dir / "report.json",
        {"scoring_identity": results[0]["scoring_identity"], "runs": rows},
    )
    lines = ["# Closed-loop results", ""]
    if refused:
        lines += [f"Scenes the case policy or a judge refused: {len(refused)}", ""]
    for model in simulator:
        mine = [row for row in rows if row["model"] == model]
        lines += [
            f"## {model}: {sum(row['passed'] for row in mine)} of {len(mine)} runs passed",
            "",
            "| label | level | runs | passed | judge failed | simulator failed | not judged |",
            "|---|---|---:|---:|---:|---:|---:|",
        ]
        groups = Counter((row["label"], row["difficulty"]) for row in mine)
        for label, level in sorted(groups, key=lambda key: (key[0], str(key[1]))):
            group = [r for r in mine if (r["label"], r["difficulty"]) == (label, level)]
            lines.append(
                f"| {label} | {level or '-'} | {len(group)} "
                f"| {sum(r['passed'] for r in group)} "
                f"| {sum(r['judged'] == 'failed' for r in group)} "
                f"| {sum(r['simulator'] in ('failure', 'error') for r in group)} "
                f"| {sum(r['judged'] == 'not judged' for r in group)} |"
            )
        simulated = Counter(row["simulator"] for row in mine)
        lines += ["", f"Simulator verdicts: {dict(sorted(simulated.items()))}", ""]
    write_bytes_atomic(args.output_dir / "summary.md", "\n".join(lines).encode())
    if args.margin_chart is not None:
        margins = [case for case in judged if case["judge"] == "margin"]
        if not margins:
            fail("--margin-chart: no margin case was judged")
        from e2e_devkit.evaluation.closed_loop.charts import margin_chart

        try:
            chart = margin_chart(margins, list(simulator))
        except ValueError as problem:
            fail(f"--margin-chart: {problem}")
        buffer = BytesIO()
        chart.save(buffer, format="PNG")
        write_bytes_atomic(args.margin_chart, buffer.getvalue())
    print((args.output_dir / "summary.md").read_text())
    return 0
