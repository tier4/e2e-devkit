"""The id of a window, ``"{recording}@{frame}@{version}"``, and the key a stored plan answers to."""

from __future__ import annotations

import re
from typing import Any

SEPARATOR = "@"
#: Hex characters of the stored Scene's content digest a window id carries.
VERSION_LENGTH = 12

_VERSION = re.compile(f"[0-9a-f]{{{VERSION_LENGTH}}}")


def window_id(recording: str, frame: int, digest: str) -> str:
    """The id of the window centred on LiDAR frame ``frame`` of ``recording``.

    ``digest`` is the stored Scene's content digest
    (:func:`~e2e_devkit.data.t4.stored.content_digest`); the id keeps its first
    ``VERSION_LENGTH`` characters, so a plan made against an earlier build of the stored
    Scene does not join its rebuilt windows.
    """
    version = digest[:VERSION_LENGTH]
    if _VERSION.fullmatch(version) is None:
        raise ValueError(f"not a content digest: {digest!r}")
    return f"{recording}{SEPARATOR}{int(frame)}{SEPARATOR}{version}"


def parse_window_id(value: str) -> tuple[str, int, str]:
    """:return: ``(recording, frame, version)`` of a :func:`window_id`.

    :raises ValueError: when ``value`` is not one.
    """
    recording, _, rest = value.rpartition(SEPARATOR)
    recording, frame_separator, frame = recording.rpartition(SEPARATOR)
    if (
        not frame_separator
        or not recording
        or not frame.isdigit()
        or _VERSION.fullmatch(rest) is None
    ):
        raise ValueError(
            f"not a window id ('<recording>{SEPARATOR}<frame>{SEPARATOR}<version>'): {value!r}"
        )
    return recording, int(frame), rest


def plan_key(scene: Any) -> tuple[str, int]:
    """The ``(window id, anchor time in ns)`` a plan for ``scene`` is stored under."""
    return scene.scene_metadata.scene_id, int(scene.timestamps_ns[scene.current_index])
