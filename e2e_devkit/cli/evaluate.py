"""Score run.json with configured evaluators without running inference or a simulator."""

from __future__ import annotations

import argparse
from collections.abc import Iterator
from contextlib import suppress
from pathlib import Path
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from e2e_devkit.evaluation.base.result import EvaluationResult
    from e2e_devkit.evaluation.recording import EvaluationCase


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declare the recording, evaluator configuration and destination."""
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)
    parser.add_argument(
        "--debug-images",
        action="store_true",
        help="also write debug/<case>/<evaluator>.png and its time series .json",
    )
    parser.add_argument(
        "--debug-videos",
        action="store_true",
        help="with --debug-images, also write <evaluator>.mp4 of every drive",
    )


def run(args: argparse.Namespace) -> int:
    """Rescore an indexed run into a new directory, returning nonzero on incomplete scoring.

    What the user gives is refused in one line; an error while scoring keeps its traceback.
    """
    from e2e_devkit.cli.options import CliError
    from e2e_devkit.common.artifact_io import file_sha256, read_config, write_json_atomic
    from e2e_devkit.evaluation.evaluators.aggregation import tag_prefixes
    from e2e_devkit.evaluation.recording import EvaluationRunReader
    from e2e_devkit.evaluation.runner import EvaluationRunner

    output = args.output_dir
    try:
        settings = read_config(args.config)
        reader = EvaluationRunReader(args.run)
        prefixes = tag_prefixes(settings.pop("tag_groups", ()))
        runner = EvaluationRunner(**settings)
        if args.debug_videos:
            if not args.debug_images:
                raise ValueError("--debug-videos needs --debug-images")
            from e2e_devkit.viz.render.video import require_ffmpeg

            require_ffmpeg()
        if not runner.evaluators:
            raise ValueError("evaluators are required")
        output.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise CliError(str(error)) from error
    try:
        if not args.debug_images:
            result = runner.evaluate(reader, tag_groups=prefixes)
        else:
            from e2e_devkit.evaluation.debug_images import write_debug_images, write_debug_video

            # Cases whose results are still to come, held for their Scenes.
            held: dict[str, EvaluationCase] = {}

            def cases() -> Iterator[EvaluationCase]:
                for case in reader:
                    held[case.case_id] = case
                    yield case

            def draw(scored: EvaluationResult) -> None:
                case = held.pop(scored.case_id, None)
                if case is None:
                    raise ValueError(f"--debug-images needs one result per case: {scored.case_id}")
                for name, value in scored.evaluators.items():
                    write_debug_images(output / "debug", case, name, runner.evaluators[name], value)
                    if args.debug_videos:
                        write_debug_video(
                            output / "debug", case, name, runner.evaluators[name], value
                        )

            result = runner.evaluate(cases(), tag_groups=prefixes, on_result=draw)
        write_json_atomic(
            output / "metrics.json",
            {**result, "run_index_sha256": file_sha256(args.run)},
            allow_nan=False,
        )
    except BaseException:
        # Release only our empty reservation. Never remove partial results or user files.
        with suppress(OSError):
            output.rmdir()
        raise
    return int(
        not any(item["scored"] for item in result["summary"].values())
        or any(row["errors"] for row in result["cases"])
        or any(item["errors"] or item["unavailable"] for item in result["summary"].values())
    )
