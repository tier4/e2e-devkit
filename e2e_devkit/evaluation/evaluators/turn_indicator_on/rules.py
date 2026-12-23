"""The turn indicator's two rules, on per-row indicators: when it came on, and how it was kept.

Every function here is pure: it reads the run's indicator on each row judged (``TurnIndicator``
codes) and the move's reference row and done row (``moments``), and returns Python ints and
floats. Rows are the executed Scene's from the first, where the planner's own indicator starts.

- Switch-on: the first row, at or before the done row, with the move's side on.
- Timing: ``clip(lead_s / full_s, 0, 1)``, the lead being the time from the switch-on to the
  reference row. On only after the reference row scores 0, as does never on before the move
  was done. The first row counts even when the indicator goes off again before the move: how
  long it stays on is not timing.
- Keeping, independent of timing: time on x direction. Time on: on until the move is done,
  then off. It is the share of the rows from the switch-on to the done row with the move's side
  on (off too soon and a gap lower it), times the switch-off (off too late lowers it). The
  switch-off is the delay from the done row to the first row from it with the move's side not
  on: 1 up to ``off_full_s``, falling linearly to 0 at ``off_zero_s``. Direction: 1, or 0 with
  the other side or the hazard lights on any row from the switch-on to the done row, except an
  avoidance's signal back (the other side from ``return_row`` on), which is off. Never on before
  the move was done scores 0.

No timing: a run whose first row is less than ``full_s`` before the reference row
(``short_lead_in``) cannot show a full lead. No keeping, unless a wrong side or an indicator left
on makes it 0 already: a move not done by the last row (``not_done``); an indicator still on at
the last row, less than ``off_zero_s`` after the done row (``short_run_out``). Neither is given
when an unknown row could change it (``unknown_indicator``): for keeping, any unknown row up to
the done row, or a later one that could be the switch-off.
"""

from __future__ import annotations

from dataclasses import dataclass, replace
from typing import Any

import numpy as np
import numpy.typing as npt
from t4scene.data.ego import TurnIndicator

#: No timing verdict: the run starts too close to the move for a full lead.
SHORT_LEAD_IN = "short_lead_in"
#: No keeping verdict: the rows end too soon after the move, the indicator still on.
SHORT_RUN_OUT = "short_run_out"
#: No keeping verdict: the move is not done by the last row.
NOT_DONE = "not_done"
#: No verdict: an unknown row could change the score.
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


@dataclass(frozen=True, kw_only=True)
class SignalKeeping:
    """How one run's turn indicator was kept; see the module notes.

    on_share: the share of the rows from the switch-on to the done row with the move's side on;
    gaps, wrong_rows: counted over them (a gap: an off stretch it came back on after). Up to
    the last row for a move not done. off_delay_s: from the done row to the switch-off, None
    while still on at the end. off: the switch-off's factor, None when the rows end too soon to
    tell. All None without a switch-on. keeping: None when ``undecided``. An unknown row counts
    as off in all of them.
    """

    on_share: float | None = None
    gaps: int | None = None
    wrong_rows: int | None = None
    off_delay_s: float | None = None
    off: float | None = None
    keeping: float | None = None
    undecided: str | None = None


def signal_keeping(
    indicator: npt.ArrayLike,
    *,
    side: int,
    done_row: int | None,
    interval_s: float,
    off_full_s: float,
    off_zero_s: float,
    return_row: int | None = None,
) -> SignalKeeping:
    """Score how a run's indicator `(T,)` was kept for a move to `side` (``TurnIndicator`` LEFT, RIGHT).

    done_row: the move's done row, ``done_row < T``, None when it is not done. interval_s: the time between rows.
    off_full_s, off_zero_s: the switch-off delays that score 1 and 0, ``off_full_s <
    off_zero_s``. return_row: from this row the other side is the signal back; None for a move
    without one.
    """
    indicator = np.asarray(indicator)
    if side not in (TurnIndicator.LEFT, TurnIndicator.RIGHT):
        raise ValueError(f"side must be LEFT or RIGHT, got {side!r}")
    last = len(indicator) - 1 if done_row is None else done_row
    if not 0 <= last < len(indicator):
        raise ValueError("need done_row inside the run")
    other = TurnIndicator.RIGHT if side == TurnIndicator.LEFT else TurnIndicator.LEFT

    def kept(value: int) -> SignalKeeping:
        """The keeping with this value on the unknown rows."""
        known = np.where(indicator == TurnIndicator.UNKNOWN, value, indicator)
        return _known_keeping(
            known, side, other, last, interval_s, off_full_s, off_zero_s, return_row
        )

    result = kept(TurnIndicator.DISABLED)
    if done_row is None:
        result = replace(result, off_delay_s=None, off=None)
    # After a known switch-on, a wrong side or an indicator left on scores 0 whatever the rest.
    if result.on_share is not None and result.keeping == 0.0:
        return result
    if done_row is None:
        return replace(result, keeping=None, undecided=NOT_DONE)
    unknown = indicator == TurnIndicator.UNKNOWN
    # After the done row a longer indicator only scores less: all on and all off are the extremes.
    if unknown[: done_row + 1].any() or (unknown.any() and kept(side).keeping != result.keeping):
        return replace(result, keeping=None, undecided=UNKNOWN_INDICATOR)
    return result


def _known_keeping(
    indicator: npt.NDArray[Any],
    side: int,
    other: int,
    done_row: int,
    interval_s: float,
    off_full_s: float,
    off_zero_s: float,
    return_row: int | None,
) -> SignalKeeping:
    """:func:`signal_keeping` of an indicator without unknown rows."""
    switched = np.flatnonzero(indicator[: done_row + 1] == side)
    if not len(switched):
        return SignalKeeping(keeping=0.0)
    on_row = int(switched[0])
    rows = indicator[on_row : done_row + 1]
    on = rows == side
    back = np.zeros(len(rows), dtype=bool)
    if return_row is not None:
        back[max(return_row - on_row, 0) :] = True
    wrong_rows = int(((rows == TurnIndicator.HAZARD) | ((rows == other) & ~back)).sum())
    on_share = float(on.mean())
    after = indicator[done_row:]
    switched_off = np.flatnonzero(after != side)
    off_delay_s = float(switched_off[0] * interval_s) if len(switched_off) else None
    # Still on at the end: the delay is at least the time left, a verdict once that scores 0.
    delay_s = (len(after) - 1) * interval_s if off_delay_s is None else off_delay_s
    off: float | None = float(np.clip((off_zero_s - delay_s) / (off_zero_s - off_full_s), 0.0, 1.0))
    if off_delay_s is None and delay_s < off_zero_s - 1e-9:
        off = None
    keeping = 0.0 if wrong_rows else None if off is None else on_share * off
    return SignalKeeping(
        on_share=on_share,
        gaps=int((on[1:] & ~on[:-1]).sum()),
        wrong_rows=wrong_rows,
        off_delay_s=off_delay_s,
        off=off,
        keeping=keeping,
        undecided=SHORT_RUN_OUT if keeping is None else None,
    )
