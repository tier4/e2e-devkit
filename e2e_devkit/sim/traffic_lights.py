"""Simulated traffic lights, in place of the recorded ones.

A job names them in its config (`traffic_lights: {name, params}`, `TrafficLightSpec`). They run on the simulation's clock, whichever
recorded frame an ego is served, and the Driver, the red-light judge and the rollout video read the same ones. A simulation without a
recording reads `SignalCycles` directly. The recorded agents of a replay went by the recorded lights and do not answer the simulated
ones.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field, replace
from typing import Any

import numpy as np
import torch
from t4scene import T4Scene
from t4scene.data.map import MapData, MapReference
from t4scene.data.traffic_light import (
    SignalShape,
    SignalState,
    SignalStatus,
    TrafficLights,
    TrafficLightSequence,
)

from e2e_devkit.common.validation import require_int
from e2e_devkit.maps.native import per_map
from e2e_devkit.maps.signal_approaches import SignalApproaches, signal_approaches

JUNCTION_LINK_M = 60.0
"""Stop lines this close to each other belong to one junction."""
SAME_AXIS_RAD = math.radians(30.0)
"""Lights whose lanes run along one axis within this are green together."""
STEP_NS = 100_000_000
"""Every phase lasts a whole number of these."""
GREEN_S, YELLOW_S, LONE_RED_S = (3.0, 10.0), (2.0, 3.0), (0.3, 10.0)
"""The ranges a junction's times are drawn from; the last is the red of a junction with one phase."""
ALL_RED_S = 2.0
"""The time between two phases in which every light of a junction is red."""


def junctions_and_phases(middle: np.ndarray, heading: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The junction `(K,)` of each light, those whose stop lines (`middle` `(K, 2)`) are linked by gaps up to `JUNCTION_LINK_M`, and its phase in it, shared by the lights whose lanes' `heading` `(K,)` runs along one axis."""
    places = torch.as_tensor(middle)
    linked = (torch.cdist(places, places) <= JUNCTION_LINK_M).float()
    for _ in range(len(middle).bit_length()):  # doubles the length of the chains followed
        linked = ((linked @ linked) > 0).float()
    junction = np.unique([int(row.argmax()) for row in linked], return_inverse=True)[1].ravel()
    phase = np.zeros(len(middle), np.int64)
    for j in range(junction.max(initial=-1) + 1):
        axes: list[float] = []
        for light in np.flatnonzero(junction == j):
            apart = [abs(math.remainder(heading[light] - axis, math.pi)) for axis in axes]
            phase[light] = next((k for k, a in enumerate(apart) if a <= SAME_AXIS_RAD), len(axes))
            if phase[light] == len(axes):
                axes.append(heading[light])
    return junction, phase


class SignalCycles:
    """Fixed-time signals: the phases of a junction are green one after the other, with yellow and all-red times between them.

    Each of `worlds` has its own times and start, drawn from `rng` per junction.
    """

    def __init__(self, approaches: SignalApproaches, worlds: int, rng: np.random.Generator) -> None:
        self.group_ids = approaches.group_ids
        self.junction, self.phase = junctions_and_phases(approaches.stop_middle, approaches.heading)
        junctions = self.junction.max(initial=-1) + 1
        phases = np.array(
            [self.phase[self.junction == j].max() + 1 for j in range(junctions)], np.int64
        )

        def steps(bounds: tuple[float, float]) -> np.ndarray:
            drawn = np.rint(rng.uniform(*bounds, (worlds, junctions)) * 1e9 / STEP_NS)
            return np.maximum(1, drawn).astype(np.int64)

        green, yellow, lone_red = steps(GREEN_S), steps(YELLOW_S), steps(LONE_RED_S)
        slot = green + yellow + np.where(phases == 1, lone_red, round(ALL_RED_S * 1e9 / STEP_NS))
        start = rng.integers(0, phases * slot)
        self.green, self.yellow = green[:, self.junction], (green + yellow)[:, self.junction]
        self.cycle = (phases * slot)[:, self.junction]
        self.start = start[:, self.junction] - self.phase * slot[:, self.junction]

    def states(self, times_ns: np.ndarray) -> np.ndarray:
        """The `SignalState` `(worlds, T, K)` of every light at `times_ns` `(T,)`."""
        step = np.asarray(times_ns, np.int64)[None, :, None] // STEP_NS
        into = (step + self.start[:, None]) % self.cycle[:, None]
        colours = np.where(into < self.yellow[:, None], SignalState.YELLOW, SignalState.RED)
        return np.where(into < self.green[:, None], SignalState.GREEN, colours).astype(np.int64)


Lights = Callable[[np.ndarray], TrafficLightSequence]
"""One map's lights at the times `(T,)` [ns]."""
LightSource = Callable[[MapData], Lights]
"""Gives a map's lights."""


@per_map
def _cycles(data: Any, seed: int) -> SignalCycles:
    """One world of `SignalCycles` on a map; every episode on the map shares it."""
    return SignalCycles(signal_approaches(data), 1, np.random.default_rng(seed))


def cycles(*, seed: int) -> LightSource:
    """Fixed-time `SignalCycles` on every light of the map that has a stop line; `seed` draws their times."""
    seed = require_int(seed, "seed", minimum=0)

    def on_map(data: MapData) -> Lights:
        signals = _cycles(data, seed)

        def at(times_ns: np.ndarray) -> TrafficLightSequence:
            times = np.asarray(times_ns, np.int64)
            colours = signals.states(times)[0]
            rows, count = colours.shape
            values = TrafficLights(
                group_ids=np.tile(signals.group_ids, rows),
                element_offsets=np.arange(rows * count + 1, dtype=np.int64),
                element_colors=colours.ravel(),
                element_shapes=np.full(rows * count, SignalShape.CIRCLE, np.int64),
                element_statuses=np.full(rows * count, SignalStatus.ON, np.int64),
                element_confidences=np.ones(rows * count),
                element_timestamps_ns=np.repeat(times, count),
            )
            offsets = np.arange(rows + 1, dtype=np.int64) * count
            return TrafficLightSequence(values, offsets, np.ones(rows, bool), times.copy())

        return at

    return on_map


def recorded() -> None:
    """The lights of the recording, as each served frame holds them."""


TRAFFIC_LIGHTS: dict[str, Callable[..., LightSource | None]] = {
    "recorded": recorded,
    "cycles": cycles,
}
"""What a job may name: each takes the `params` and gives the source of the lights, None to keep the recorded ones."""


@dataclass(frozen=True)
class TrafficLightSpec:
    """The traffic lights of a closed-loop job by their `TRAFFIC_LIGHTS` name and parameters, which are checked here."""

    name: str = "recorded"
    params: Mapping[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if self.name not in TRAFFIC_LIGHTS:
            raise ValueError(
                f"unknown traffic lights {self.name!r}; expected one of {sorted(TRAFFIC_LIGHTS)}"
            )
        try:
            self.source()
        except TypeError as error:
            raise ValueError(f"traffic lights {self.name!r}: {error}") from error

    def source(self) -> LightSource | None:
        """Where the lights come from; None for the recorded ones."""
        return TRAFFIC_LIGHTS[self.name](**self.params)

    def on_map(self, data: MapData | MapReference | None) -> Lights | None:
        """The simulated lights of a map; None when the recorded ones count."""
        source = self.source()
        if source is None:
            return None
        if not isinstance(data, MapData):
            raise ValueError("simulated traffic lights need the Scene's map")
        return source(data)


def lit(scene: T4Scene, lights: Lights | None) -> T4Scene:
    """`scene` with `lights` at its rows' times; as it is when they are None."""
    if lights is None:
        return scene
    return replace(scene, traffic_lights=lights(np.asarray(scene.timestamps_ns)))
