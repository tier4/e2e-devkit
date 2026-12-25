"""The closed-loop turn-indicator evaluation per recorded interval.

The recorded turn indicator of every frame of a route is read independent of which frames the
replay served, and smoothed over the whole recording, so that an episode ending early cannot shorten
an interval. A run shorter than `MIN_INTERVAL_S` is absorbed into the previous run (into the next
one at the very start). The remaining maximal runs of one class are the intervals.

Every live tick is scored in the interval holding its served frame, with the indicator the system
outputs on that tick: a fresh one on a re-planning tick and the held last one in between. An
interval no tick falls into (a frame the replay skipped over) cannot be measured and is left out.
Per interval:

* accuracy: the share of its scored ticks whose indicator equals its class;
* time to correct: the simulated time (ticks times the tick length) from its first scored tick to
  the first scored tick that is correct, None when none is (accuracy 0). It counts ticks, not
  frames, so frames the replay skipped or repeated are not counted as the model's delay.

The classes fold to the three reported: none (NONE and DISABLE), left and right. Every interval
counts, the first (route start) and the last (route end or a teleport cut) too.

Rows `[class_index, scored, correct, time_to_correct_s | None, first_scored_frame]` of each episode
pool across episodes through the summable per-class sums of `interval_stats`, so a mean is always
over intervals, never a mean of episode means.
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np

from e2e_devkit.common.timestamps import covering_steps, s_to_ns

MIN_INTERVAL_S = 0.3
CLASS_NAMES = ("none", "left", "right")
_FOLD = {0: 0, 1: 0, 2: 1, 3: 2}
_SUM_KEYS = ("count", "accuracy_sum", "ttc_sum", "ttc_count", "zero_count")

IntervalRow = list


def fold_class(code: int) -> int:
    """The ``CLASS_NAMES`` index of a raw turn-indicator code (0 NONE, 1 DISABLE, 2 LEFT, 3 RIGHT)."""
    return _FOLD[int(code)]


def smooth_runs(values: Sequence[int], min_run: int) -> list[int]:
    """``values`` with every run shorter than ``min_run`` absorbed into the previous run.

    A run at the very start is absorbed into the next one. It repeats until no short run is left;
    the length stays.
    """
    runs: list[list[int]] = []
    for value in values:
        if runs and runs[-1][0] == value:
            runs[-1][1] += 1
        else:
            runs.append([value, 1])
    while len(runs) > 1:
        short = next((i for i, (_, length) in enumerate(runs) if length < min_run), None)
        if short is None:
            break
        runs[short - 1 if short > 0 else 1][1] += runs[short][1]
        del runs[short]
        merged: list[list[int]] = []
        for value, length in runs:
            if merged and merged[-1][0] == value:
                merged[-1][1] += length
            else:
                merged.append([value, length])
        runs = merged
    return [value for value, length in runs for _ in range(length)]


def min_interval_frames(frame_interval_ns: int) -> int:
    """The frames of a recording ``frame_interval_ns`` apart that last at least ``MIN_INTERVAL_S``.

    It rounds up, so 0.3 s at 0.1 s is three frames and at 0.2 s two, and it is at least one.
    """
    return covering_steps(s_to_ns(MIN_INTERVAL_S), frame_interval_ns)


def recorded_intervals(recorded: np.ndarray, min_run: int) -> tuple[list[int], np.ndarray]:
    """The classes of the recorded intervals of a whole route, and the interval index of each frame.

    The input is the raw recorded indicators ``recorded`` `(F,)` of every frame, with runs shorter
    than ``min_run`` frames absorbed. The smoothing sees the whole recording, so an interval is
    never cut short by the frames an episode happened to visit.
    """
    truth = smooth_runs([fold_class(code) for code in recorded], min_run)
    classes: list[int] = []
    interval_of = np.zeros(len(truth), dtype=np.int64)
    for frame, value in enumerate(truth):
        if not classes or value != truth[frame - 1]:
            classes.append(value)
        interval_of[frame] = len(classes) - 1
    return classes, interval_of


def chunk_rows(
    frames: np.ndarray,
    predicted: np.ndarray,
    classes: list[int],
    interval_of: np.ndarray,
    dt: float,
) -> list[IntervalRow]:
    """The interval rows of one uninterrupted stretch of ticks.

    The ticks served ``frames`` `(K,)` with the raw indicators ``predicted`` `(K,)`. They are scored
    against the recorded intervals ``classes`` and ``interval_of`` of the route, with ``dt`` seconds
    per tick.
    """
    # (frame, class, unmeasured ticks so far) per scored tick of each interval.
    steps: dict[int, list[tuple[int, int, int]]] = {}
    unmeasured = 0
    for frame, code in zip(frames.tolist(), predicted.tolist(), strict=True):
        if frame < 0:
            # -1 is an unmeasured frame association: never the last frame, and not
            # scored, but its tick still passes in the time to correct.
            unmeasured += 1
            continue
        steps.setdefault(int(interval_of[frame]), []).append((frame, fold_class(code), unmeasured))
    rows: list[IntervalRow] = []
    for interval in sorted(steps):
        entries = steps[interval]
        scored = [value for _, value, _ in entries]
        cls = classes[interval]
        hit = next((n for n, value in enumerate(scored) if value == cls), None)
        elapsed = None if hit is None else hit + entries[hit][2] - entries[0][2]
        rows.append(
            [
                cls,
                len(scored),
                sum(value == cls for value in scored),
                None if elapsed is None else round(elapsed * dt, 3),
                entries[0][0],
            ]
        )
    return rows


def episode_rows(
    frames: np.ndarray,
    predicted: np.ndarray,
    teleported: np.ndarray,
    recorded: np.ndarray,
    min_run: int,
    dt: float,
) -> list[IntervalRow]:
    """The interval rows of one episode's live ticks `(K,)`.

    The ticks are given by their served ``frames``, ``predicted`` raw indicators and ``teleported``
    flags, and scored against the raw recorded indicators ``recorded`` `(F,)` of the route. The
    recorded intervals come from the whole recording. The ticks are cut after each teleport, so no
    scored interval spans the jump of the ego (a recorded interval it straddles is scored once on
    each side).
    """
    classes, interval_of = recorded_intervals(recorded, min_run)
    cuts = np.flatnonzero(teleported[:-1]) + 1 if len(teleported) else np.zeros(0, dtype=np.int64)
    bounds = [0, *cuts.tolist(), len(frames)]
    return [
        row
        for start, stop in zip(bounds[:-1], bounds[1:], strict=True)
        for row in chunk_rows(frames[start:stop], predicted[start:stop], classes, interval_of, dt)
    ]


def _empty_sums() -> dict[str, float]:
    return dict.fromkeys(_SUM_KEYS, 0.0)


def _with_means(sums: dict[str, float]) -> dict[str, float | None]:
    count = sums["count"]
    return {
        **sums,
        "accuracy_mean": sums["accuracy_sum"] / count if count else None,
        "ttc_mean_s": sums["ttc_sum"] / sums["ttc_count"] if sums["ttc_count"] else None,
        "zero_rate": sums["zero_count"] / count if count else None,
    }


def interval_stats(rows: Sequence[IntervalRow]) -> dict[str, dict[str, float | None]]:
    """The per-class summable sums of interval ``rows`` and the means derived from them.

    A mean is None where nothing was measured.
    """
    sums = {name: _empty_sums() for name in CLASS_NAMES}
    for cls, scored, correct, ttc, _frame in rows:
        total = sums[CLASS_NAMES[cls]]
        total["count"] += 1
        total["accuracy_sum"] += correct / scored
        total["zero_count"] += int(correct == 0)
        if ttc is not None:
            total["ttc_sum"] += ttc
            total["ttc_count"] += 1
    return {name: _with_means(total) for name, total in sums.items()}
