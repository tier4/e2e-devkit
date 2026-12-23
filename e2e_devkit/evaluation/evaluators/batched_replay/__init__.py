"""Segment metrics for batched simulator traces, live or recorded."""

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import torch

from e2e_devkit.common.validation import require_bool
from e2e_devkit.data.standstill import STANDSTILL_MPS
from e2e_devkit.evaluation.base.episode_evaluator import (
    EpisodeEvaluator,
    EpisodeEvaluatorRequirements,
    SimulationContextRequirements,
)
from e2e_devkit.evaluation.base.evaluator import EvaluatorResult
from e2e_devkit.evaluation.evaluators.aggregation import macro_average
from e2e_devkit.evaluation.evaluators.batched_replay.segments import comfort_block, segment_rows
from e2e_devkit.sim.batched.simulator import PERCEPTION_MODES, TERMINATIONS

FIELDS = (
    "active",
    "clearance_m",
    "deviation_measured",
    "deviation_ticks",
    "contact",
    "at_fault",
    "contact_kind",
    "ttc_violation",
    "border_m",
    "red_light_violation",
    "speed",
    "final_speed",
    "ticks",
    "teleported",
    "recorded_turn",
    "turn",
    "expands",
    "teleports",
    "normal_steps",
    "repeat_steps",
    "pose",
    "deviation_frame",
    "route_poses",
    "frame_counts",
    "deviation_sum",
    "termination",
    "frame_interval_s",
    "route_turns",
    "frame",
    "route_speeds",
    "final_pose",
)
ROW_FLAT = (
    "n_steps_run",
    "terminated",
    "route_completion",
    "mean_gt_deviation_m",
    "gt_deviation_unmeasured_rate",
    "progress_m",
)
ROW_BLOCKS = (
    "object",
    "contact",
    "road_border",
    "red_light_violation",
    "strong_brake",
    "gt_speed",
    "turn_indicator",
    "reproducer",
)
BLOCK_KEYS = {
    "object": (
        "miss_thresh_m",
        "miss_steps",
        "miss_count",
        "clearance_min_m",
        "clearance_mean_m",
        "clearance_p5_m",
        "clearance_finite_steps",
    ),
    "strong_brake": ("thresh_mps2", "strongest_mps2", "steps", "count"),
}
BLOCK_KEYS["road_border"] = (
    "miss_thresh_m",
    "collision_steps",
    "collision_count",
    *BLOCK_KEYS["object"][1:],
)


@dataclass(frozen=True)
class ReplayFacts(Mapping):
    """A row view. Slice only for individual consumers such as the recording writer."""

    batch: dict[str, torch.Tensor]
    index: int
    dt_s: float
    perception_mode: str

    @classmethod
    def rows(cls, results, dt, modes):
        """Transfer each required column once for both scoring and optional recording."""
        batch = {key: results[key].cpu() for key in FIELDS}
        if len(modes) != len(batch["active"]):
            raise ValueError("expected one perception mode per route")
        if any(mode not in PERCEPTION_MODES for mode in modes):
            raise ValueError(f"perception_mode must be one of {PERCEPTION_MODES}")
        return [cls(batch, i, dt, mode) for i, mode in enumerate(modes)]

    def __iter__(self):
        """Expose only fields used by the score."""
        return iter((*FIELDS, "dt_s", "perception_mode"))

    def __len__(self):
        """Count the tensor fields, clock and perception mode."""
        return len(FIELDS) + 2

    def __getitem__(self, key):
        """Borrow one route from the original batch."""
        if key == "dt_s":
            return self.dt_s
        if key == "perception_mode":
            return self.perception_mode
        if key not in FIELDS:
            raise KeyError(key)
        return self.batch[key][self.index]


class BatchedReplayEvaluator(EpisodeEvaluator):
    """Route metrics and macro means. Segment blocks and digest evidence support weighted job reports."""

    reference = True
    takes_device = False  # Host-only segment reductions and deterministic t-digests.
    aggregate = staticmethod(macro_average)
    episode_requirements = EpisodeEvaluatorRequirements(
        simulation_context=SimulationContextRequirements(
            simulator="batched_replay",
            required_facts=frozenset((*FIELDS, "dt_s", "perception_mode")),
        )
    )

    def __init__(self, *, clearance_digests: bool = False):
        """Compute clearance sketches only for jobs pooling step-weighted percentiles."""
        self._digest = None
        if require_bool(clearance_digests, "clearance_digests"):
            from .clearance import digest

            self._digest = digest

    def evaluate_episode(self, inputs):
        """Score a recorded route on its own time grid and padding."""
        context = inputs.simulation_context
        if exclusion := self.episode_requirements.simulation_context.exclusion(context):
            raise ValueError(exclusion[1])
        facts = context.facts
        dt = facts["dt_s"]
        if (
            not isinstance(dt, (int, float))
            or isinstance(dt, bool)
            or not math.isfinite(dt)
            or dt <= 0
        ):
            raise ValueError("invalid replay timestep")
        if facts["perception_mode"] not in PERCEPTION_MODES:
            raise ValueError(f"perception_mode must be one of {PERCEPTION_MODES}")
        batch = {key: torch.as_tensor(facts[key]).cpu().unsqueeze(0) for key in FIELDS}
        return _score(batch, dt, self._digest, [facts["perception_mode"]])[0]

    def evaluate_batch(self, inputs):
        """Keep complete live batches intact, even when routes end on different ticks."""
        if not inputs:
            return []
        facts = [item.simulation_context.facts for item in inputs]
        first = facts[0]
        if (
            isinstance(first, ReplayFacts)
            and len(inputs) == len(first.batch["active"])
            and all(
                isinstance(row, ReplayFacts)
                and row.batch is first.batch
                and row.index == i
                and row.dt_s == first.dt_s
                for i, row in enumerate(facts)
            )
        ):
            return _score(
                first.batch, first.dt_s, self._digest, [row.perception_mode for row in facts]
            )
        return super().evaluate_batch(inputs)


def _score(results, dt, digest, modes):
    """Reduce the same tensor columns for live and recorded routes."""

    rows = segment_rows(results, TERMINATIONS, dt)
    live = results["active"]
    clearances = {}
    if digest is not None:
        clearances = {"object": results["clearance_m"], "road_border": results["border_m"]}
    comfort = comfort_block(results, dt)
    out = []
    for index, metrics in enumerate(rows):
        row = {"frames": int(results["frame_counts"][index])}
        row.update({key: metrics[key] for key in ROW_FLAT})
        for name in ROW_BLOCKS:
            block = metrics[name]
            keys = BLOCK_KEYS.get(name, tuple(block))
            row[name] = {key: block[key] for key in keys}
        if comfort is not None:
            row["comfort"] = {key: value[index].item() for key, value in comfort.items()}
            recorded = results["route_speeds"][index, : row["frames"]]
            if (
                modes[index] == "replayer"
                and results["speed"][index, 0].abs() <= STANDSTILL_MPS
                and recorded[0] <= STANDSTILL_MPS
                and (recorded > STANDSTILL_MPS).any()
            ):
                row["did_not_depart"] = row["comfort"]["max_speed_mps"] <= STANDSTILL_MPS
        side: dict[str, Any] = {}
        for name, values in clearances.items():
            series = values[index][live[index]].to(torch.float32).numpy()
            built = digest(series)
            if built is not None:
                side[name] = built

        scalars = {
            key: row[key] if math.isfinite(row[key]) else None
            for key in ROW_FLAT
            if key != "terminated"
        }
        for block in ROW_BLOCKS + ("comfort",):
            for key, value in row.get(block, {}).items():
                if isinstance(value, (int, float)) and not key.endswith("thresh_m"):
                    scalars[f"{block}.{key}"] = value if math.isfinite(value) else None
        out.append(EvaluatorResult(metrics=scalars, diagnostics={"segment": row, "digest": side}))
    return out
