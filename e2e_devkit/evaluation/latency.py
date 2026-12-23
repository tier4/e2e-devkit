"""Planner latency with a fixed timing span, so two planners' numbers compare.

What is timed, and what is not:

- Scenes are read and decoded before timing starts. File IO and decoding are not on
  the vehicle, so they are not part of the number.
- A planning ``ModelDriver`` (adapter + planner) is timed in three spans per decision:
  ``inputs`` (``adapter.build_input_batch``: observation selection, features and
  collation on the CPU), ``model`` (``planner.plan_batch``) and ``outputs``
  (``adapter.convert_output``), and their sum, ``total``. The checks ``ModelDriver`` makes
  on a decision (``adapter.validate_output``, the plan's key against its Scene) are
  not timed: they verify the answer and are not part of planning. Any other driver
  is timed as one span, ``drive`` (``drive_batch``).
- One Scene per call (batch size 1), after ``warmup`` untimed calls. On a CUDA
  device every span starts and ends with a device synchronisation, so queued GPU
  work is counted in the span that queued it.

The report gives each span's median, p90, p99, maximum and mean in milliseconds,
and records the device, the driver's inference identity and the devkit revision.
"""

from __future__ import annotations

import platform
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from typing import Any

import numpy as np
import torch
from t4scene import T4Scene

from e2e_devkit.common.artifact_io import stamp
from e2e_devkit.common.devices import resolve_device
from e2e_devkit.common.timestamps import s_to_ms
from e2e_devkit.common.timing import StageTimer
from e2e_devkit.common.validation import require_int, require_mapping, require_text
from e2e_devkit.drivers.contract import Closes, Driver, ModelDriver

#: Percentiles reported per span, besides the maximum and the mean.
PERCENTILES = (50, 90, 99)


@dataclass
class LatencyConfig:
    source: dict
    driver: dict
    output: str
    #: Scenes to time, spread evenly over the Source.
    scenes: int = 100
    #: Untimed calls before timing; the first calls load models and compile kernels.
    warmup: int = 10
    #: Timed passes over the selected Scenes.
    repeats: int = 1
    device: str = "auto"

    def __post_init__(self) -> None:
        for name in ("source", "driver"):
            spec = require_mapping(getattr(self, name), name)
            require_text(spec.get("factory"), f"{name}.factory")
            setattr(self, name, spec)
        self.output = require_text(self.output, "output")
        self.scenes = require_int(self.scenes, "scenes", minimum=1)
        self.warmup = require_int(self.warmup, "warmup", minimum=0)
        self.repeats = require_int(self.repeats, "repeats", minimum=1)
        self.device = str(resolve_device(require_text(self.device, "device")))


def _device_info(device: str) -> dict[str, str]:
    info = {"device": device, "machine": platform.machine(), "processor": platform.processor()}
    if str(device).startswith("cuda"):
        info["gpu"] = torch.cuda.get_device_name(device)
    return info


def summarize_spans(spans: Mapping[str, Sequence[float]]) -> dict[str, dict[str, float]]:
    """Summarize ``{span: [seconds, ...]}`` as ``{span: {count, p50_ms, p90_ms, ...}}``.

    Each summary has ``count``, the percentiles in ``PERCENTILES`` as ``p<q>_ms``, ``max_ms`` and
    ``mean_ms``.
    """
    report = {}
    for name, values in spans.items():
        ms = s_to_ms(np.asarray(values, dtype=np.float64))
        report[name] = {
            "count": len(ms),
            **{f"p{q}_ms": float(np.percentile(ms, q)) for q in PERCENTILES},
            "max_ms": float(ms.max()),
            "mean_ms": float(ms.mean()),
        }
    return report


def time_driver(
    driver: Driver | ModelDriver,
    scenes: Sequence[T4Scene],
    *,
    warmup: int,
    repeats: int,
    device: str,
    clock: Callable[[], float] = time.perf_counter,
) -> dict[str, list[float]]:
    """Time ``driver`` on ``scenes``, one Scene per call, and return ``{span: [seconds, ...]}``.

    Each span is timed by ``StageTimer``; ``clock`` reads seconds.
    """
    model = driver if isinstance(driver, ModelDriver) else None  # its stages: adapter and planner

    def call(scene: T4Scene, timer: StageTimer) -> None:
        if model is None:
            with timer.stage("drive"):
                driver.drive_batch([scene])
            return
        with timer.stage("total"):
            with timer.stage("inputs"):
                batch = model.adapter.build_input_batch([scene])
            with timer.stage("model"):
                raw = model.planner.plan_batch(batch)
            with timer.stage("outputs"):
                model.adapter.convert_output(raw, batch)

    untimed = StageTimer(False)
    for index in range(warmup):
        call(scenes[index % len(scenes)], untimed)
    timer = StageTimer(True, device, clock)
    for _ in range(repeats):
        for scene in scenes:
            call(scene, timer)
    return timer.spans


def measure_latency(config: LatencyConfig) -> dict[str, Any]:
    """Time ``config.driver`` on Scenes from ``config.source``; write and return the report."""
    from e2e_devkit.common.artifact_io import write_json_atomic
    from e2e_devkit.common.provenance import devkit_stamp
    from e2e_devkit.evaluation.runtime.construction import build_driver, factory
    from e2e_devkit.evaluation.runtime.inference_identity import inference_identity

    identity = inference_identity(config.driver, source=config.source)
    source = factory(config.source)
    driver = None
    try:
        driver = build_driver(config.driver, device=config.device)
        # build_driver refuses a driver without requirements: its fields, as a job reads them.
        fields = driver.requirements.requested_fields
        count = min(config.scenes, len(source))
        indices = np.unique(np.linspace(0, len(source) - 1, count).round().astype(int))
        scenes = [source.get_scene(int(index), fields=fields) for index in indices]
        spans = time_driver(
            driver, scenes, warmup=config.warmup, repeats=config.repeats, device=config.device
        )
    finally:
        if isinstance(driver, Closes):
            driver.close()
        source.close()
    report = {
        **stamp("t4.latency", 1),
        "spans": summarize_spans(spans),
        "scenes": len(scenes),
        "batch_size": 1,
        "warmup": config.warmup,
        "repeats": config.repeats,
        **_device_info(config.device),
        "inference_identity": identity,
        "devkit": devkit_stamp(),
        "config": asdict(config),
    }
    write_json_atomic(config.output, report)
    return report
