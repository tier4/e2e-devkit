"""T4 data-list selection and manifests, independent of command-line parsing."""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from e2e_devkit.common.errors import DevkitError
from e2e_devkit.common.validation import require_choice
from e2e_devkit.data.t4.constants import (
    ANNOTATION_SETTINGS,
    DEFAULT_CENTER_STRIDE,
    DEFAULT_MAX_EGO_ACCEL,
    TAG_SCOPES,
)
from e2e_devkit.data.t4.datalists import SCENE_IDENTITY_KEY
from e2e_devkit.data.t4.references import AnchorRef
from e2e_devkit.data.t4.stored import SensorRequest, StoredScene
from e2e_devkit.data.t4.temporal import TemporalSpec, valid_window_centers
from e2e_devkit.database.catalog.centers import (
    accepted_centers,
    camera_step_offsets,
)
from e2e_devkit.database.catalog.gates import (
    bad_transitions,
    camera_rows,
    dynamics_recorded,
    green_light_waits,
    post_goal,
    route_start,
    route_start_waits,
    scene_facts,
)

if TYPE_CHECKING:
    from t4scene.data.objects import ObjectSequence

logger = logging.getLogger(__name__)


class DataListBuildError(DevkitError):
    """An invalid build request or missing source configuration."""


@dataclass(frozen=True, kw_only=True)
class DataListBuildConfig:
    """Selection policy of a catalog build; no CLI or output state."""

    camera_names: Sequence[str]
    temporal: TemporalSpec = field(default_factory=TemporalSpec)
    purpose: str = "train"
    require_cameras: Sequence[str] | None = None
    require_camera_steps: str = "center"
    center_stride: int = DEFAULT_CENTER_STRIDE
    center_pair_period: int | None = None
    max_scenes: int | None = None
    limit_per_scene: int | None = None
    max_ego_accel: float | None = DEFAULT_MAX_EGO_ACCEL
    drop_route_start_waits: bool = False
    drop_green_light_waits: bool = False
    drop_post_goal: bool = False
    require_lidar_steps: Sequence[int] | None = None
    annotations: str = "none"
    include_tags: Sequence[str] = ()
    exclude_tags: Sequence[str] = ()
    tag_scope: str = "current"

    def __post_init__(self) -> None:
        for name in (
            "camera_names",
            "require_cameras",
            "require_lidar_steps",
            "include_tags",
            "exclude_tags",
        ):
            value = getattr(self, name)
            if value is None:
                continue
            if isinstance(value, (str, bytes)):
                raise ValueError(f"{name} must be a sequence, not a string")
            object.__setattr__(self, name, list(value))
        for name, choices in (
            ("purpose", {"train", "validation"}),
            ("require_camera_steps", {"center", "history"}),
            ("annotations", set(ANNOTATION_SETTINGS)),
            ("tag_scope", set(TAG_SCOPES)),
        ):
            object.__setattr__(self, name, require_choice(getattr(self, name), name, choices))
        for tag in (*self.include_tags, *self.exclude_tags):
            key, _, value = tag.partition(":")
            if not key or not value:
                raise ValueError(f"tag {tag!r} must be KEY:VALUE")

    @property
    def history_frames(self) -> int:
        """Window rows up to and including the current one."""
        history_frames = self.temporal.history_span + 1
        lidar_steps = self.require_lidar_steps or []
        if any(not -history_frames <= step <= -1 for step in lidar_steps):
            raise DataListBuildError("required LiDAR steps must be inside the requested history")
        return history_frames


def annotation_settings(config: DataListBuildConfig) -> Dict[str, bool]:
    """The annotation policy a build selects and records."""
    return ANNOTATION_SETTINGS[config.annotations]


def initial_drop_counts() -> Dict[str, int]:
    return {
        "scene_unreadable": 0,
        "scene_without_cameras": 0,
        "scene_without_annotations": 0,
        "scene_too_short": 0,
        "rows_dropped_by_camera": 0,
        "rows_dropped_by_tag": 0,
        "rows_dropped_by_ego_discontinuity": 0,
        "rows_dropped_by_unrecorded_dynamics": 0,
        "rows_dropped_by_route_start_wait": 0,
        "rows_dropped_by_green_light_wait": 0,
    }


def camera_requirements(config: DataListBuildConfig) -> tuple[List[str], List[str]]:
    """``(camera_names, require_cameras)``: the ordered register a list carries (empty
    for ``none``) and the cameras a window must have an image for (by default all)."""
    names = [str(name).upper() for name in config.camera_names]
    register = [] if _means_none(names) else names
    if config.require_cameras is None:
        return register, register
    required = [str(name).upper() for name in config.require_cameras]
    return register, [] if _means_none(required) else required


def camera_steps(config: DataListBuildConfig, history_frames: int) -> Tuple[int, ...]:
    """The steps from the current row a build's camera gate reads cameras at: every row of
    the window with ``require_camera_steps == "history"``, else the current row."""
    return tuple(range(1 - history_frames, 1)) if config.require_camera_steps == "history" else (0,)


def build_manifest(
    config: DataListBuildConfig,
    *,
    camera_names: Sequence[str],
    require_cameras: Sequence[str],
    spec: TemporalSpec,
    dropped: Dict[str, int],
    scene_errors: Dict[str, str],
    identities: Dict[str, str],
) -> Dict[str, Any]:
    return {
        "purpose": config.purpose,
        # The ordered camera register: its order is part of a model's camera contract.
        "camera_names": list(camera_names),
        "center_stride": config.center_stride,
        "temporal": spec.as_dict(),
        "center_pair_period": config.center_pair_period,
        "filter": {
            "require_cameras": sorted(require_cameras),
            # Which frames of the window carry the camera contract.  Load-bearing
            # for a reader: an agent whose SensorRequest asks for a camera at a
            # step this list never checked gets ``image=None`` there.
            "require_camera_steps": config.require_camera_steps,
            # Recorded because it changes which windows the list holds.
            # ``None`` means the build checked nothing.
            "max_ego_accel": config.max_ego_accel or None,
            "require_lidar_steps": config.require_lidar_steps or [],
            **annotation_settings(config),
            "drop_route_start_waits": bool(config.drop_route_start_waits),
            "drop_green_light_waits": bool(config.drop_green_light_waits),
            "drop_post_goal": bool(config.drop_post_goal),
            "scene_tag_filters": {
                "include": list(config.include_tags),
                "exclude": list(config.exclude_tags),
                # Never scene-level: a tag is an interval, and a window is kept
                # or dropped by whether it overlaps one.
                "granularity": "window",
            },
            # Two lists can name the same tags and hold different rows; the scope they
            # were checked at is what says why.
            "tag_scope": config.tag_scope,
            **{key: value for key, value in dropped.items() if value},
            "scenes_with_errors": scene_errors,
        },
        # What each scene looked like when its centres were chosen: without it nothing
        # says what the list was built *from*, and a scene regenerated after the build
        # is only discovered by a training run reading a frame that has moved.
        SCENE_IDENTITY_KEY: identities,
    }


def _means_none(values: Sequence[str]) -> bool:
    """Whether a camera argument spells the empty register (``none``)."""
    return len(values) == 1 and str(values[0]).strip().lower() in ("none", "null")


def select_scene(
    scene_path: Path,
    relative: str,
    config: DataListBuildConfig,
    sensors: SensorRequest,
    require_cameras: Sequence[str],
    history_frames: int,
    future_frames: int,
    *,
    include_spans: Sequence[Sequence[tuple]] = (),
    exclude_spans: Sequence[tuple] = (),
    dropped: Optional[Dict[str, int]] = None,
) -> tuple[List[tuple], Optional[str]]:
    """One scene's accepted ``(scene, Scene row)`` rows, from its stored Scene.

    Tag spans are in LiDAR frames, as the catalog resolves them.

    :param dropped: receives the rejection counts; a fresh counter by default.
    :return: the rows, and the error's name when the scene could not be opened. An error
        in a gate is a bug and propagates.
    """
    counts = initial_drop_counts() if dropped is None else dropped
    try:
        stored = StoredScene(scene_path, relative)
    except (OSError, ValueError, KeyError) as error:
        counts["scene_unreadable"] += 1
        return [], type(error).__name__
    try:
        return (
            _scene_rows(
                stored,
                relative,
                sensors,
                require_cameras,
                config,
                counts,
                history_frames,
                future_frames,
                include_spans=include_spans,
                exclude_spans=exclude_spans,
            ),
            None,
        )
    finally:
        stored.close()


def _scene_rows(
    stored: StoredScene,
    relative: str,
    sensors: SensorRequest,
    require_cameras: Sequence[str],
    config: DataListBuildConfig,
    dropped: Dict[str, int],
    history_frames: int,
    future_frames: int,
    *,
    include_spans: Sequence[Sequence[tuple]] = (),
    exclude_spans: Sequence[tuple] = (),
) -> List[tuple]:
    """The accepted centres of one scene, as ``(scene, Scene row)`` rows.

    Windows are the Scene's rows (its 100 ms grid); a centre is a row that carries its
    own sweep, on the grid of ``center_stride`` rows from ``history_frames - 1``."""
    # The map is read only for the gates that use it: decoding a Lanelet2 map takes seconds.
    uses_map = config.drop_post_goal or config.drop_green_light_waits
    facts = scene_facts(stored, with_map=uses_map)
    n_rows = len(facts.times_ns)
    annotations = facts.scene.annotations
    needs = annotation_settings(config)
    if needs["include_annotations"] and annotations is None:
        dropped["scene_without_annotations"] += 1
        return []
    candidates = [
        row
        for row in candidate_rows(
            stored,
            history=history_frames,
            future=future_frames,
            stride=config.center_stride,
            lidar_steps=config.require_lidar_steps or (),
        )
        if _annotated(annotations, row, future_frames, needs)
    ]
    names = list(sensors.cameras)
    available = camera_rows(stored, names) if require_cameras else {}
    presence = np.stack([available[name] for name in names], axis=1) if available else None
    at_start = None
    if config.drop_route_start_waits:
        at_start = route_start(facts)
        if at_start is None:
            at_start = np.zeros(n_rows, dtype=bool)
    accepted = accepted_centers(
        candidates,
        history_frames=history_frames,
        future_frames=future_frames,
        cam_presence=presence,
        camera_steps=camera_step_offsets(
            sensors, require_cameras, {n: i for i, n in enumerate(names)}
        )
        if presence is not None
        else None,
        bad_transitions=bad_transitions(facts, config.max_ego_accel),
        unrecorded_dynamics=~dynamics_recorded(facts.scene),
        route_start_waits=None if at_start is None else route_start_waits(facts, at_start),
        green_light_waits=green_light_waits(facts) if config.drop_green_light_waits else None,
        post_goal=post_goal(facts) if config.drop_post_goal else None,
        include_tag_spans=[_rows_of(group, facts.sweep_rows) for group in include_spans],
        exclude_tag_spans=_rows_of(exclude_spans, facts.sweep_rows),
        tag_scope=config.tag_scope,
        limit=config.limit_per_scene,
        dropped=dropped,
    )
    if config.center_pair_period is not None:
        accepted = center_pairs(accepted, config.center_pair_period, config.center_stride)
    return [AnchorRef(relative, int(row)) for row in accepted]


def candidate_rows(
    stored: StoredScene,
    *,
    history: int,
    future: int,
    stride: int = 1,
    lidar_steps: Sequence[int] = (),
) -> List[int]:
    """The rows a data list may centre a window on, before its gates: the window of
    ``history`` rows up to the row and ``future`` rows after it fits the Scene, the row
    is on the grid of ``stride`` rows from ``history - 1``, and it carries a sweep of its
    own, as do the rows at ``lidar_steps`` (relative to it; ``-1`` is the centre)."""
    own = np.zeros(stored.rows, dtype=bool)
    own[stored.sweep_rows] = True
    return [
        row
        for row in valid_window_centers(
            stored.rows, None, stride, history_frames=history, future_frames=future
        )
        if own[row] and all(own[row + step + 1] for step in lidar_steps)
    ]


def _rows_of(spans: Sequence[tuple], sweep_rows: np.ndarray) -> List[tuple]:
    """LiDAR-frame spans ``[first, stop)`` as row spans."""
    out = []
    for first, stop in spans:
        first, stop = max(int(first), 0), min(int(stop), len(sweep_rows))
        if first < stop:
            out.append((int(sweep_rows[first]), int(sweep_rows[stop - 1]) + 1))
    return out


def _annotated(
    annotations: ObjectSequence | None, row: int, future: int, needs: Dict[str, bool]
) -> bool:
    """Whether the rows a list's annotation policy needs have their annotations."""
    if not needs["include_annotations"]:
        return True
    if annotations is None:
        raise ValueError("the annotation policy needs annotations")
    available = np.asarray(annotations.available, dtype=bool)
    last = row + future if needs["include_future_annotations"] else row
    return bool(available[row : last + 1].all())


def center_pairs(rows: Sequence[int], period: int, stride: int) -> List[int]:
    """Keep the first two of every ``period`` accepted centres, given as Scene rows.

    The second of each pair is exactly ``stride`` rows after the first, which is
    what extended comfort pairs against; the first has no predecessor and is scored
    without that term, as any list's leading row already is. A first centre whose
    successor was dropped is kept alone rather than paired with a further window.
    """

    if period < 2:
        raise DataListBuildError("--center-pair-period must be at least 2")
    kept: List[int] = []
    for index in range(0, len(rows), period):
        kept.append(rows[index])
        following = index + 1
        if following < len(rows) and rows[following] - rows[index] == stride:
            kept.append(rows[following])
    return kept
