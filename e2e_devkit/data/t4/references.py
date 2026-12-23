"""References to T4Scene windows, decision rows and continuous spans: what a data list holds.

``WindowRef`` names a precomputed decision window, ``AnchorRef`` a decision at a Scene row and
``RangeRef`` a contiguous span of stored rows. The lists that hold them are in ``datalists``,
their compact row encoding in ``runs``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import (
    NamedTuple,
    Tuple,
)

from e2e_devkit.common.validation import (
    require_int,
    require_text,
)


@dataclass(frozen=True)
class WindowRef:
    """A complete precomputed decision window."""

    scene_id: str


class AnchorRef(NamedTuple):
    """A decision at a zero-based Scene row. The reader supplies history and future."""

    scene_id: str
    row: int


@dataclass(frozen=True)
class RangeRef:
    """A contiguous span of stored states. History is requested separately.

    `perception_mode` is how a closed loop replays the span (`reproducer` or `replayer`), set by
    the list that selected it; `None` leaves the choice to the evaluation config.
    """

    scene_id: str
    start_row: int
    num_rows: int
    perception_mode: str | None = None

    def __post_init__(self) -> None:
        require_text(self.scene_id, "scene_id")
        require_int(self.start_row, "start_row", minimum=0)
        require_int(self.num_rows, "num_rows", minimum=1)
        if self.perception_mode is not None:
            require_text(self.perception_mode, "perception_mode")

    @property
    def stop(self) -> int:
        return self.start_row + self.num_rows


Row = Tuple[str, int]
