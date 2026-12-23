"""Human-readable reports for T4 data lists and selection provenance."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any, Dict, List, Mapping

from .datalists import runtime_filter_slots

#: Keys a selection policy states about itself, in the order they read best.
_POLICY_KEYS = ("require_cameras", "tag_scope")

#: Gates that drop a whole scene rather than a row.  The builder counts them
#: beside the row counters, but they are not comparable to them: a scene lost
#: here took every window it had with it.
_SCENE_DROP_KEYS = (
    "scene_unreadable",
    "scene_without_cameras",
    "scene_without_annotations",
    "scene_too_short",
    "scenes_dropped_by_scene_tags",
    "scenes_without_scene_tags",
)

#: What a pass says about its order and cost; rendered in a fixed place, the rest is listed
#: generically.
_PASS_HEADER_KEYS = frozenset(
    {"applied_after", "rows_before", "rows_after", "scenes_before", "scenes_after"}
)

#: Reasons listed before the tail is summarized.
_MAX_REASONS = 8


if TYPE_CHECKING:
    from .datalists import AnchorDataList


def _format_value(value: Any, limit: int = 88) -> str:
    """One line for a manifest value, shortened rather than wrapped."""
    if isinstance(value, (list, tuple)):
        text = ", ".join(str(item) for item in value) or "(none)"
    else:
        text = str(value)
    return text if len(text) <= limit else text[: limit - 3] + "..."


def _render_counts(label: str, counts: Mapping[str, Any], indent: str) -> List[str]:
    """Attributed drops on one line, worst first.

    :param label: what the counts are of.
    :param counts: reason -> how many it cost.
    :param indent: leading whitespace.
    :return: at most one line, empty when nothing was dropped.
    """
    ranked = [(str(key), value) for key, value in counts.items() if value]
    ranked.sort(key=lambda item: (-item[1] if isinstance(item[1], int) else 0, item[0]))
    if not ranked:
        return []
    shown = ", ".join(f"{key} {value}" for key, value in ranked[:_MAX_REASONS])
    if len(ranked) > _MAX_REASONS:
        shown += f" (+{len(ranked) - _MAX_REASONS} more)"
    return [f"{indent}{label:<9} {shown}"]


def _render_policy(policy: Mapping[str, Any], indent: str) -> List[str]:
    """What a selection kept, and what that cost.

    :param policy: the block to render.
    :param indent: leading whitespace.
    :return: the lines, empty when the block states nothing.
    """
    lines: List[str] = []
    for key in _POLICY_KEYS:
        value = policy.get(key)
        if value is not None:
            lines.append(f"{indent}{key:<26} {_format_value(value)}")

    for key in sorted(policy):
        value = policy[key]
        if not key.startswith("rows_dropped_by") or not value:
            continue
        if isinstance(value, Mapping):
            lines.extend(_render_counts("dropped", value, indent))
        else:
            lines.append(f"{indent}{key:<26} {value}")

    lines.extend(
        _render_counts(
            "scenes lost",
            {key: policy.get(key) for key in _SCENE_DROP_KEYS},
            indent,
        )
    )

    errors = policy.get("scenes_with_errors")
    if isinstance(errors, Mapping) and errors:
        kinds: Dict[str, int] = {}
        for kind in errors.values():
            kinds[str(kind)] = kinds.get(str(kind), 0) + 1
        summary = ", ".join(f"{kind} {count}" for kind, count in sorted(kinds.items()))
        lines.append(f"{indent}{'scenes_with_errors':<26} {len(errors)} ({summary})")

    for key in ("scenes_with_filter", "scenes_without_filter"):
        value = policy.get(key)
        if isinstance(value, (list, tuple)):
            lines.append(f"{indent}{key:<26} {len(value)}")
        elif value is not None:
            lines.append(f"{indent}{key:<26} {value}")
    return lines


def _render_slot(name: str, slot: Mapping[str, Any], indent: str = "  ") -> List[str]:
    """One selection stage: who ran it and, per pass, what it decided and what it cost."""
    body = indent + "  "
    lines = [f"{indent}{name} ({slot.get('source', '?')} / {slot.get('selection', '?')})"]
    for number, entry in enumerate(slot.get("passes", ()), 1):
        title = f"{body}pass {number}"
        if entry.get("applied_after"):
            title += f"   after: {', '.join(str(item) for item in entry['applied_after'])}"
        lines.append(title)
        if entry.get("rows_before") is not None or entry.get("rows_after") is not None:
            counts = f"{body}  rows {entry.get('rows_before')} -> {entry.get('rows_after')}"
            if entry.get("scenes_before") is not None or entry.get("scenes_after") is not None:
                counts += f"    scenes {entry.get('scenes_before')} -> {entry.get('scenes_after')}"
            lines.append(counts)
        # A nested block is reported by size: printing it would put a whole config on one
        # unreadable line.
        for key in sorted(set(entry) - _PASS_HEADER_KEYS):
            value = entry[key]
            text = f"({len(value)} entries)" if isinstance(value, Mapping) else _format_value(value)
            lines.append(f"{body}  {key:<26} {text}")
    return lines


def describe_data_list(data_list: AnchorDataList) -> str:
    """Human-readable summary, including what the filter policy cost.

    :param data_list: the list to describe.
    :return: a multi-line report.
    """
    manifest = data_list.manifest
    lines = [
        f"root      : {data_list.root}",
        f"rows      : {len(data_list.rows)}",
        f"scenes    : {len(data_list.scene_dirs)}",
    ]
    if data_list.path is not None:
        lines.insert(0, f"path      : {data_list.path}")

    for key in (
        "num_poses",
        "future_stride",
        "center_stride",
        "center_pair_period",
    ):
        if manifest.get(key) is not None:
            lines.append(f"{key:<10}: {manifest[key]}")

    # The window in the unit it was requested in.
    temporal = manifest.get("temporal")
    if isinstance(temporal, Mapping):
        lines.append(
            f"temporal  : -{temporal.get('history_seconds')}s .. "
            f"+{temporal.get('future_seconds')}s @ {temporal.get('hz')} Hz"
        )

    cameras = manifest.get("camera_names")
    if cameras:
        lines.append(f"cameras   : {', '.join(cameras)}")

    policy = manifest.get("filter")
    if isinstance(policy, Mapping):
        rendered = _render_policy(policy, "  ")
        if rendered:
            lines.append("filter    :")
            lines.extend(rendered)

    runtime = manifest.get("runtime_filter")
    if isinstance(runtime, Mapping) and runtime:
        lines.append("runtime   :")
        slots = runtime_filter_slots(manifest)
        for name, slot in slots.items():
            lines.extend(_render_slot(name, slot))

    return "\n".join(lines)
