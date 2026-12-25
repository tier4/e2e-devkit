"""Time a planning Driver on Scenes with a fixed timing span (see evaluation.latency)."""

import argparse
from pathlib import Path

from e2e_devkit.cli.options import add_device_option, job_config, output_path, print_json
from e2e_devkit.common.errors import from_settings


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("config", type=Path, help="YAML with the source, the driver and the timing")
    parser.add_argument("--output", type=output_path, required=True, help="the JSON report")
    add_device_option(parser)


def run(args: argparse.Namespace) -> int:
    from e2e_devkit.evaluation.latency import LatencyConfig, measure_latency

    raw = job_config(args.config)
    settings = {**raw, "output": str(args.output), "device": args.device}
    report = measure_latency(from_settings(LatencyConfig, settings, "the job config"))
    print_json({"spans": report["spans"], "scenes": report["scenes"]})
    return 0
