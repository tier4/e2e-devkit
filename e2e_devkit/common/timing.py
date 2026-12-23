"""The one span timer: seconds per named span, counting a device's queued work in the span that queued it."""

from __future__ import annotations

import time
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path

import torch

from e2e_devkit.common.artifact_io import write_json_atomic


class StageTimer:
    """Every duration of each named span, timed only when `enabled`.

    `device`'s CUDA work is synchronised at each span's start and end, so a span holds the GPU work
    it launched. `clock` returns seconds.
    """

    def __init__(
        self,
        enabled: bool = False,
        device: torch.device | str | None = None,
        clock: Callable[[], float] = time.perf_counter,
    ) -> None:
        """Start with no span timed."""
        self.enabled = enabled
        self.device = None if device is None else torch.device(device)
        self.sync = enabled and self.device is not None and self.device.type == "cuda"
        self.clock = clock
        self.spans: dict[str, list[float]] = {}
        self.started = clock()

    @contextmanager
    def stage(self, name: str) -> Iterator[None]:
        """Add the time of the enclosed block to span `name`."""
        if not self.enabled:
            yield
            return
        if self.sync:
            torch.cuda.synchronize(self.device)
        start = self.clock()
        yield
        if self.sync:
            torch.cuda.synchronize(self.device)
        self.spans.setdefault(name, []).append(self.clock() - start)

    def summary(self) -> dict:
        """The wall time since the timer started, and each span's seconds, calls and share of it.

        Spans are listed longest first.
        """
        wall = self.clock() - self.started
        totals = {name: sum(values) for name, values in self.spans.items()}
        return {
            "wall_s": wall,
            "stages": {
                name: {
                    "s": totals[name],
                    "calls": len(self.spans[name]),
                    "share": totals[name] / wall,
                }
                for name in sorted(totals, key=totals.__getitem__, reverse=True)
            },
        }

    def write(self, path: Path) -> str:
        """Write `summary` to the JSON file `path` and return it as a table."""
        summary = self.summary()
        write_json_atomic(path, summary, sort_keys=False)
        lines = [f"wall {summary['wall_s']:.1f} s"]
        lines += [
            f"{row['s']:10.2f} s {100 * row['share']:5.1f}% {row['calls']:8d}  {name}"
            for name, row in summary["stages"].items()
        ]
        return "\n".join(lines)


NO_TIMING = StageTimer()
"""The timer of a run that is not profiled: it times nothing."""
