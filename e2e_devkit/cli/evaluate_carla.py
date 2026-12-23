"""Run an external CARLA scenario suite against a Devkit Driver."""

from __future__ import annotations

import argparse
from pathlib import Path

from e2e_devkit.cli.options import (
    CliError,
    add_device_option,
    device_of,
    job_config,
    output_path,
    print_json,
)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    """Register the suite, result directory and inference device."""
    parser.add_argument(
        "config", type=Path, help="CARLA suite, Driver and optional Controller YAML"
    )
    parser.add_argument("--output-dir", type=output_path, required=True)
    add_device_option(parser)


def run(args: argparse.Namespace) -> int:
    """Run the suite and distinguish scenario failures from execution errors."""
    from yaml import YAMLError

    from e2e_devkit.evaluation.closed_loop.carla import run_job

    try:
        report = run_job(job_config(args.config), args.output_dir, device=str(device_of(args)))
    except (ImportError, OSError, RuntimeError, TypeError, ValueError, YAMLError) as error:
        raise CliError(str(error)) from error
    print_json({key: value for key, value in report.items() if key.startswith("num_")})
    return 2 if report["num_error"] else int(report["num_failed"] > 0)
