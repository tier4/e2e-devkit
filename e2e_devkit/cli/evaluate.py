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
    """Write the offline scoring report."""
    from e2e_devkit.cli.options import CliError

    try:
        return _evaluate_run(args.run, args.config, args.output_dir)
    except (OSError, ValueError, KeyError, TypeError) as error:
        raise CliError(str(error)) from error


def _evaluate_run(path: Path, config: Path, output: Path) -> int:
    """Rescore an indexed run into a new directory, returning nonzero on incomplete scoring."""
    from e2e_devkit.common.artifact_io import file_sha256, read_config, write_json_atomic
    from e2e_devkit.evaluation.recording import EvaluationRunReader
    from e2e_devkit.evaluation.runner import EvaluationRunner

    settings = read_config(config)
    reader = EvaluationRunReader(path)
    output.mkdir(parents=True, exist_ok=False)
    try:
        prefixes = settings.pop("tag_groups", ())
        result = EvaluationRunner(**settings).evaluate(reader, tag_groups=prefixes)
        write_json_atomic(
            output / "metrics.json",
            {**result, "run_index_sha256": file_sha256(path)},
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
