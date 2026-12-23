"""The turn indicator's timing rule, on per-row indicators: how long before the move did it come on?

Pure: it reads the run's indicator on each row (``TurnIndicator`` codes) and the move's
reference row and done row (``moments``), and returns Python ints and floats. Rows are the
executed Scene's from the first, where the planner's own indicator starts.

- Switch-on: the first row, at or before the done row, with the move's side on.
- Timing: ``clip(lead_s / full_s, 0, 1)``, the lead being the time from the switch-on to the
  reference row. On only after the reference row scores 0, as does never on before the move
  was done. The first row counts even when the indicator goes off again before the move: how
  long it stays on is not timing.

No timing: a run whose first row is less than ``full_s`` before the reference row
(``short_lead_in``) cannot show a full lead, and one with an unknown row that could have been
an earlier switch-on (``unknown_indicator``) does not show its lead.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from t4scene.data.ego import TurnIndicator

#: No timing verdict: the run starts too close to the move for a full lead.
SHORT_LEAD_IN = "short_lead_in"
#: No timing verdict: on an unknown row the indicator could have been on earlier.
UNKNOWN_INDICATOR = "unknown_indicator"


@dataclass(frozen=True, kw_only=True)
class SignalTiming:
    """One run's turn indicator timing; see the module notes.

    on_row: the switch-on row, None if never on by the done row. lead_s: from it to the
    reference row (negative when after it), None without it. room_s: from the first row to
    the reference row. timing: None when ``undecided``.
    """

    on_row: int | None
    lead_s: float | None
    room_s: float
    timing: float | None
    undecided: str | None


def signal_timing(
    indicator: npt.ArrayLike,
    *,
    side: int,
    ref_row: int,
    done_row: int,
    interval_s: float,
    full_s: float,
) -> SignalTiming:
    """Time a run's indicator `(T,)` for a move to `side` (``TurnIndicator.LEFT`` or ``RIGHT``).

    ref_row, done_row: the move's reference and done rows, ``ref_row <= done_row < T``.
    interval_s: the time between rows. full_s: the lead that scores 1.
    """
    indicator = np.asarray(indicator)
    if side not in (TurnIndicator.LEFT, TurnIndicator.RIGHT):
        raise ValueError(f"side must be LEFT or RIGHT, got {side!r}")
    if not 0 <= ref_row <= done_row < len(indicator):
        raise ValueError("need ref_row <= done_row inside the run")
    room_s = ref_row * interval_s
    switched = np.flatnonzero(indicator[: done_row + 1] == side)
    on_row = int(switched[0]) if len(switched) else None
    lead_s = None if on_row is None else (ref_row - on_row) * interval_s
    timing = 0.0 if lead_s is None else float(np.clip(lead_s / full_s, 0.0, 1.0))
    earlier = indicator[: ref_row if on_row is None else min(on_row, ref_row)]
    undecided = None
    # A room of exactly the full lead may fall a rounding error short of it.
    if room_s < full_s - 1e-9:
        undecided = SHORT_LEAD_IN
    elif timing < 1.0 and (earlier == TurnIndicator.UNKNOWN).any():
        undecided = UNKNOWN_INDICATOR
    return SignalTiming(
        on_row=on_row,
        lead_s=lead_s,
        room_s=room_s,
        timing=None if undecided else timing,
        undecided=undecided,
    )
