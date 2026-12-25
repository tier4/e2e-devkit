"""Score run.json with configured evaluators without running inference or a simulator."""

import argparse
from contextlib import suppress
from pathlib import Path


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Declare the recording, evaluator configuration and destination."""
    parser.add_argument("--run", required=True, type=Path)
    parser.add_argument("--config", required=True, type=Path)
    parser.add_argument("--output-dir", required=True, type=Path)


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
        output.mkdir(parents=True, exist_ok=False)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise CliError(str(error)) from error
    try:
        result = runner.evaluate(reader, tag_groups=prefixes)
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
