"""Shared Scene workflow configuration."""

from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from e2e_devkit.common.timestamps import ns_to_s
from e2e_devkit.common.validation import (
    require_bool,
    require_choice,
    require_int,
    require_mapping,
    require_rank,
    require_text,
)
from e2e_devkit.data.t4.source import DEFAULT_SCENE_CACHE_SIZE
from e2e_devkit.evaluation.evaluators.aggregation import tag_prefixes
from e2e_devkit.evaluation.evaluators.builders import evaluator_settings
from e2e_devkit.evaluation.evaluators.proposal_score.constants import (
    SCORING_WINDOW_FUTURE_FRAMES,
    SCORING_WINDOW_HISTORY_FRAMES,
)


def _factory_spec(value: Any, name: str) -> dict[str, Any]:
    spec = require_mapping(value, name)
    if "factory" in spec:  # presence is checked by the factory/Source owner
        require_text(spec["factory"], f"{name}.factory")
    if "kwargs" in spec:
        require_mapping(spec["kwargs"], f"{name}.kwargs")
    return spec


@dataclass
class SceneOpenLoopConfig:
    driver: dict
    evaluators: dict
    output: str
    source: dict | None = field(default=None, kw_only=True)
    input: dict | None = field(default=None, kw_only=True)
    case_policy: dict | None = None
    span_policy: dict | None = None
    recording: str = "none"
    batch_size: int = 8
    scoring_batch_size: int = 128
    rank: int = 0
    world_size: int = 1
    device: str = "auto"
    visualize: str = "failures"
    map_workers: int = field(default=0, kw_only=True)
    #: Report each metric per Scene tag with these prefixes (e.g. "lateral", "event"):
    #: a case is in group "<prefix>:<value>" for each such tag of its Scene, or in
    #: "<prefix>:none" when its Scene has none. The prefix "vehicle" groups by the
    #: Scene's own ``vehicle_id``.
    tag_groups: tuple = ()

    def __post_init__(self) -> None:
        # Validate every field before any Source, worker or output artifact exists.
        # Factory kwargs and evaluator settings stay opaque to their owners.
        if (self.input is None) == (self.source is None):
            raise ValueError("specify exactly one of input.data_list or source")
        if self.input is not None:
            settings = require_mapping(self.input, "input")
            if "data_list" not in settings or set(settings) - {"data_list", "validate"}:
                raise ValueError("input requires data_list and optional validate")
            require_text(settings["data_list"], "input.data_list")
            self.source = {
                "factory": "e2e_devkit.evaluation.open_loop.datalist:OpenLoopDataList",
                "kwargs": {"path": settings["data_list"]},
            }
            if "validate" in settings:
                self.source["kwargs"]["validate"] = require_bool(
                    settings["validate"], "input.validate"
                )
            # Keep one normalized input so dataclass replacement can revalidate it.
            self.input = None
        self.source = _factory_spec(self.source, "source")
        self.driver = _factory_spec(self.driver, "driver")
        for name in ("case_policy", "span_policy"):
            if getattr(self, name) is not None:
                setattr(self, name, _factory_spec(getattr(self, name), name))
        self.evaluators = evaluator_settings(self.evaluators)
        self.recording = require_choice(
            self.recording, "recording", {"none", "reference", "portable"}
        )
        if not self.evaluators and self.recording == "none":
            raise ValueError("evaluators are required")
        if (
            self.recording == "reference"
            and self.source.get("factory")
            != "e2e_devkit.evaluation.open_loop.datalist:OpenLoopDataList"
        ):
            raise ValueError("reference recording requires input.data_list")
        self.output = require_text(self.output, "output")
        self.batch_size = require_int(self.batch_size, "batch_size", minimum=1)
        self.scoring_batch_size = require_int(
            self.scoring_batch_size, "scoring_batch_size", minimum=1
        )
        self.rank, self.world_size = require_rank(self.rank, self.world_size)
        self.device = require_text(self.device, "device")
        self.visualize = require_choice(self.visualize, "visualize", {"none", "all", "failures"})
        self.map_workers = require_int(self.map_workers, "map_workers", minimum=0)
        self.tag_groups = tag_prefixes(self.tag_groups)


#: The evaluators of a stored-plans report: PDMS (with its components) and the displacement errors.
SCORE = "pdms"
DISPLACEMENT = "displacement"


def stored_plans_evaluators(
    *,
    interval_ns: int,
    steps: int,
    version: str = "v2",
    metric_names: Iterable[str] | None = None,
    compile_rollout: bool = False,
) -> dict[str, dict[str, Any]]:
    """Score PDMS on the rank's device and displacement over the stored plans' sampling grid."""
    interval_s = ns_to_s(require_int(interval_ns, "interval_ns", minimum=1))
    steps = require_int(steps, "steps", minimum=1)
    return {
        SCORE: {
            "type": "proposal_score",
            "version": version,
            "compile_rollout": compile_rollout,
            **({} if metric_names is None else {"metric_names": list(metric_names)}),
        },
        DISPLACEMENT: {
            "type": "prediction_error",
            "horizon_s": steps * interval_s,
            "interval_s": interval_s,
        },
    }


def stored_plans_config(
    *,
    data_list: str | Path,
    plans: str | Path,
    output: str | Path,
    evaluators: dict[str, Any],
    device: str = "auto",
    rank: int = 0,
    world_size: int = 1,
    history_frames: int = SCORING_WINDOW_HISTORY_FRAMES,
    future_frames: int = SCORING_WINDOW_FUTURE_FRAMES,
    scene_cache_size: int = DEFAULT_SCENE_CACHE_SIZE,
    batch_size: int = SceneOpenLoopConfig.batch_size,
    tag_groups: Iterable[str] = (),
) -> SceneOpenLoopConfig:
    """The open-loop job that scores the plans stored in a directory of ``PlanningOutputs`` files.

    The job reads the windows of ``data_list``, each with ``history_frames`` up to and including its
    anchor and ``future_frames`` after it. The stored plan of each window is its driver's output.
    ``evaluators`` score them.

    The window is the scoring window, not the model's: both lengths change PDMS (history is the
    comfort metric's smoothing window, the future decides which anchors are scorable), so they
    default to the frozen values every published score used.
    """
    return SceneOpenLoopConfig(
        source={
            "factory": "e2e_devkit.data.t4.source:SceneSource",
            "kwargs": {
                "path": str(data_list),
                "history": history_frames,
                "future": future_frames,
                "scene_cache_size": scene_cache_size,
            },
        },
        driver={
            "factory": "e2e_devkit.drivers.stored_plans:EgoPlansDriver.from_directory",
            "kwargs": {"path": str(plans)},
            "identity": {"artifacts": {"plans": str(plans)}},
        },
        evaluators=evaluators,
        output=str(output),
        batch_size=batch_size,
        scoring_batch_size=max(batch_size, SceneOpenLoopConfig.scoring_batch_size),
        rank=rank,
        world_size=world_size,
        device=device,
        visualize="none",
        tag_groups=tuple(tag_groups),
    )
