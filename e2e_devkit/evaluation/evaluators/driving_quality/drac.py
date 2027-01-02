"""How hard the ego would have had to brake to avoid touching a road user over a complete execution."""

import math

import torch

from e2e_devkit.common.devices import resolve_device
from e2e_devkit.common.validation import require_float
from e2e_devkit.data.standstill import STANDSTILL_MPS
from e2e_devkit.evaluation.base.episode_evaluator import (
    EpisodeEvaluator,
    EpisodeEvaluatorInput,
    EpisodeEvaluatorRequirements,
    EpisodeSceneRequirements,
)
from e2e_devkit.evaluation.base.evaluator import EvaluatorResult
from e2e_devkit.evaluation.contacts.contact import SPEED_HALF_WINDOW_S
from e2e_devkit.evaluation.contacts.time_to_contact import observed_drive, path_contacts
from e2e_devkit.sim.kinematics import fitted_velocities

from ..aggregation import macro_average


class DracEvaluator(EpisodeEvaluator):
    """Score the deceleration rate to avoid a crash (DRAC) of one drive (Almqvist et al., 1991).

    On every tick and for every road user the ego would touch within `horizon_s` if it
    kept its speed on its own path (``contacts.time_to_contact``), DRAC is the constant
    deceleration that stops the ego closing in before the contact: the closing speed
    along the ego's heading at the contact, the ego's speed minus the road user's
    velocity component on that heading, over twice the time to the contact. For a car
    ahead this is ``(v_ego - v_lead)^2 / (2 * gap)``; for a road user crossing the path,
    the braking that stops the ego at the contact. A road user moving away as fast as the
    ego has zero. A contact on that tick has none: touching is for contact evaluators to
    score.

    - ``max_drac_mps2``: the largest DRAC of the drive, None without any contact ahead.
    - ``exceeded_s``: the seconds whose largest DRAC is above `low_mps2`.
    - ``score``: 1 up to `low_mps2`, falling linearly to 0 at `high_mps2`.

    No verdict. Diagnostics ``drac``: ``tick`` and ``track_id`` of the worst tick and its
    road user (None for both without any contact ahead), the two thresholds, and one list
    per row of the drive: ``time_s`` from the first row, ``drac_mps2`` (the largest over
    road users), and for that road user ``closing_mps``, ``contact_s`` and ``track_ids``
    (None without a contact ahead), and ``score_so_far``, the score of the drive had it
    ended on that row. A row's DRAC reads the ego's path and the road users as observed
    later in the drive. Aggregate as sum/count/mean over drives (``macro_average``).
    """

    reference = False
    aggregate = staticmethod(macro_average)
    episode_requirements = EpisodeEvaluatorRequirements(
        executed_scene=EpisodeSceneRequirements(fields=frozenset({"ego", "annotations"}))
    )

    def __init__(
        self,
        *,
        horizon_s: float = 3.0,
        low_mps2: float = 3.35,
        high_mps2: float = 6.0,
        standstill_mps: float = STANDSTILL_MPS,
        device: str = "auto",
    ) -> None:
        """Set how far ahead contacts count (s), the DRAC range the score falls over (m/s^2), the speed up to which the ego stands still and has no DRAC, and the device of the contact kernel."""
        self.horizon_s = require_float(horizon_s, "horizon_s", minimum=0.0, inclusive=False)
        self.low_mps2 = require_float(low_mps2, "low_mps2", minimum=0.0)
        self.high_mps2 = require_float(
            high_mps2, "high_mps2", minimum=self.low_mps2, inclusive=False
        )
        self.standstill_mps = require_float(standstill_mps, "standstill_mps", minimum=0.0)
        self.device = resolve_device(device)

    def evaluate_episode(self, inputs: EpisodeEvaluatorInput) -> EvaluatorResult:
        """Find each tick's largest DRAC, refusing gaps in observation coverage."""
        interval_s, time_s, ego, road = observed_drive(inputs.executed_scene, "drac", self.device)
        contacts = path_contacts(
            ego,
            road,
            interval_s=interval_s,
            horizon_steps=math.floor(self.horizon_s / interval_s + 1e-9),
            standstill_mps=self.standstill_mps,
        )
        velocity, _ = fitted_velocities(
            road.xy,
            road.valid,
            half_window_rows=max(1, round(SPEED_HALF_WINDOW_S / interval_s)),
            interval_s=interval_s,
        )
        closing = (ego.speeds[:, None] - (velocity * contacts.ego_heading).sum(-1)).clamp_min(0.0)
        ahead = (contacts.seconds > 0) & torch.isfinite(contacts.seconds)
        # (T, A); -1 where no contact lies ahead
        drac = torch.where(ahead, closing / (2.0 * contacts.seconds.clamp_min(interval_s)), -1.0)
        if road.track_ids:
            largest, column = drac.max(dim=1)
            closing_at = closing.gather(1, column[:, None])[:, 0]
            contact_at = contacts.seconds.gather(1, column[:, None])[:, 0]
        else:
            largest = torch.full_like(ego.speeds, -1.0)
            column = torch.zeros_like(largest, dtype=torch.long)
            closing_at = contact_at = largest
        span = self.high_mps2 - self.low_mps2
        # A drive without a contact ahead is below every threshold.
        score_so_far = ((self.high_mps2 - largest.cummax(0).values) / span).clamp(0.0, 1.0)
        worst = largest.argmax()
        high, exceeded, tick, track = torch.stack(
            (
                largest[worst],
                (largest > self.low_mps2).sum().to(largest.dtype) * interval_s,
                worst.to(largest.dtype),
                column[worst].to(largest.dtype),
            )
        ).tolist()
        series = torch.stack(
            (largest, closing_at, contact_at, column.to(largest.dtype), score_so_far)
        ).tolist()
        found = [value >= 0.0 for value in series[0]]
        any_contact = high >= 0.0
        return EvaluatorResult(
            metrics={
                "max_drac_mps2": high if any_contact else None,
                "exceeded_s": exceeded,
                "score": min(1.0, max(0.0, (self.high_mps2 - high) / span)),
            },
            diagnostics={
                "drac": {
                    "tick": int(tick) if any_contact else None,
                    "track_id": road.track_ids[int(track)] if any_contact else None,
                    "low_mps2": self.low_mps2,
                    "high_mps2": self.high_mps2,
                    "time_s": time_s,
                    "drac_mps2": [
                        v if hit else None for v, hit in zip(series[0], found, strict=True)
                    ],
                    "closing_mps": [
                        v if hit else None for v, hit in zip(series[1], found, strict=True)
                    ],
                    "contact_s": [
                        v if hit else None for v, hit in zip(series[2], found, strict=True)
                    ],
                    "track_ids": [
                        road.track_ids[int(v)] if hit else None
                        for v, hit in zip(series[3], found, strict=True)
                    ],
                    "score_so_far": series[4],
                }
            },
        )
