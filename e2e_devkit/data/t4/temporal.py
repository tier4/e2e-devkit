"""The temporal specification of the T4 flat model layout.

Frame counts and strides are based on a 100 ms Source grid. `TemporalSpec` names history and
future spans and a model rate that divides 10 Hz. Windows select every corresponding source row
without interpolation. The consumed ego observations must represent those selected row times. An
unknown component time is taken to sit on its own row; a known off-grid time must be aligned by the
Source first.

This model-layout convention does not constrain other SceneSources. Public Scene scoring requires
prediction sampling to match the Source's Scene grid and rejects mismatched intervals instead of
resampling a model output. The default flat layout holds 3 s of history plus the current frame and
8 s of future at 10 Hz.
"""

from __future__ import annotations

from dataclasses import dataclass

from e2e_devkit.common.timestamps import NOMINAL_RATE_HZ, NS_PER_S, s_to_ns, whole_steps
from e2e_devkit.common.validation import require_float, require_int


@dataclass(frozen=True)
class TemporalSpec:
    """History/future span and model rate for one window.

    :param history_seconds: nominal seconds of past trajectory before the current
        frame.  The current frame is always included on top of this span.
    :param future_seconds: nominal seconds of future trajectory to supervise/predict.
    :param hz: the model rate.  Must divide the nominal 10 Hz source rate (10, 5, 2
        or 1) — sampling is stride-based and never interpolates.
    """

    history_seconds: float = 3.0
    future_seconds: float = 8.0
    hz: int = NOMINAL_RATE_HZ

    def __post_init__(self) -> None:
        source = NOMINAL_RATE_HZ
        hz = require_int(self.hz, "TemporalSpec.hz", minimum=1)
        if source % hz != 0:
            raise ValueError(
                f"hz must be a positive divisor of the {source} Hz source rate "
                f"(10, 5, 2 or 1); got {self.hz!r}"
            )
        object.__setattr__(self, "hz", hz)
        for name in ("history_seconds", "future_seconds"):
            value = require_float(
                getattr(self, name), f"TemporalSpec.{name}", minimum=0.0, inclusive=False
            )
            object.__setattr__(self, name, value)
            frames = value * self.hz
            if whole_steps(s_to_ns(value), NS_PER_S // self.hz) is None:
                raise ValueError(
                    f"{name}={value} does not land on the {self.hz} Hz grid "
                    f"({frames} frames); use a multiple of {1.0 / self.hz} s"
                )

    # ------------------------------------------------------------------ #
    # Derived frame counts
    # ------------------------------------------------------------------ #

    @property
    def interval_s(self) -> float:
        """Seconds between consecutive model-rate samples."""
        return 1.0 / self.hz

    @property
    def frame_stride(self) -> int:
        """Source frames between consecutive model-rate samples."""
        return NOMINAL_RATE_HZ // self.hz

    @property
    def past_frames(self) -> int:
        """History samples including the current frame."""
        return round(self.history_seconds * self.hz) + 1

    @property
    def future_frames(self) -> int:
        """Future samples after the current frame."""
        return round(self.future_seconds * self.hz)

    @property
    def history_span(self) -> int:
        """Source frames covered by the history, excluding the current frame."""
        return (self.past_frames - 1) * self.frame_stride

    @property
    def future_span(self) -> int:
        """Source frames covered by the future."""
        return self.future_frames * self.frame_stride

    def as_dict(self) -> dict:
        """JSON-serializable form for data-list headers and run configs."""
        return {
            "history_seconds": float(self.history_seconds),
            "future_seconds": float(self.future_seconds),
            "hz": int(self.hz),
        }

    @classmethod
    def from_dict(cls, value: dict) -> "TemporalSpec":
        return cls(
            history_seconds=value["history_seconds"],
            future_seconds=value["future_seconds"],
            hz=value["hz"],
        )


#: The default layout: 3 s + current frame of history, 8 s future, 10 Hz.
DEFAULT_TEMPORAL_SPEC = TemporalSpec()


def valid_window_centers(
    n_frames: int,
    span: tuple[int, int] | None = None,
    stride: int = 1,
    *,
    history_frames: int = DEFAULT_TEMPORAL_SPEC.past_frames,
    future_frames: int = DEFAULT_TEMPORAL_SPEC.future_frames,
) -> range:
    """Centers whose complete window fits the recording's valid ``[start, stop)``.

    Counts and stride are in Scene rows; history includes current. The grid
    starts at ``history_frames - 1`` from recording frame zero. Trimming the valid
    span removes centers without shifting that grid. Observation/tag filters
    likewise remove candidates without changing their sampling phase.
    """
    start, stop = (0, n_frames) if span is None else (int(span[0]), int(span[1]))
    if not 0 <= start <= stop <= n_frames:
        raise ValueError(f"valid span [{start}, {stop}) is not inside a scene of {n_frames} frames")
    history = require_int(history_frames, "history_frames", minimum=1)
    future = require_int(future_frames, "future_frames", minimum=0)
    step = require_int(stride, "stride", minimum=1)
    first = history - 1 + ((start + step - 1) // step) * step
    return range(first, stop - future, step)


__all__ = ["DEFAULT_TEMPORAL_SPEC", "TemporalSpec", "valid_window_centers"]
