"""Closed-loop mining of Scene episodes: the first offence of each and the frames credited with it.

The offence is found under mining's rules, from the closed-loop job's own per-tick results.
`label_repair` turns the credited frames into training Scenes.

Mining reads the per-tick geometry the job records (`Clearances`: the ego box's clearance to the
served agents and its road-border distance). It differs from the evaluation's verdict on purpose:

- A collision is any overlap while the ego moves faster than `MiningRules.moving_mps`, whoever's
  fault. The evaluation counts the at-fault first contacts.
- A road-border offence starts when the distance is at most `MiningRules.border_margin_m`: when the
  ego touches the border by default, as in the evaluation, or that far before it.

A collision's contact kind and fault are the evaluation's verdict on the first contact of the track
the ego overlaps on the offence tick (`judge_rollout`'s `overlap_kind` and `overlap_at_fault`). That
contact may have begun earlier, below `MiningRules.moving_mps`. They are `NONE` and not at fault
when the judge finds no overlap there.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

from e2e_devkit.common.validation import require_float, require_int, require_mapping
from e2e_devkit.evaluation.contacts.collisions import ContactKind
from e2e_devkit.geometry.polylines import segment_lengths
from e2e_devkit.sim.batched.metrics import NEAR_MISS_M

OFFENCES = ("collision", "road_border")


@dataclass(frozen=True)
class LabelRules:
    """The repaired label of a credited frame: the ego future over ``horizon_s``.

    It joins the simulated ego back onto the recording with
    ``data.augmentation.frenet_join.FrenetJoin`` on the recording's frame interval, and is kept when
    its boxes stay at least ``agent_clearance_m`` from every recorded agent.
    """

    horizon_s: float = 8.0
    agent_clearance_m: float = 0.2

    @classmethod
    def read(cls, config: Mapping[str, Any]) -> LabelRules:
        """The rules of a mining block's `label` mapping; a key it omits keeps its default."""
        config = require_mapping(config, "mining.label")
        if unknown := set(config) - set(cls.__dataclass_fields__):
            raise ValueError(f"unknown mining.label keys {sorted(unknown)}")
        return cls(
            horizon_s=require_float(
                config.get("horizon_s", cls.horizon_s),
                "mining.label.horizon_s",
                minimum=0.0,
                inclusive=False,
            ),
            agent_clearance_m=require_float(
                config.get("agent_clearance_m", cls.agent_clearance_m),
                "mining.label.agent_clearance_m",
                minimum=0.0,
            ),
        )


@dataclass(frozen=True)
class MiningRules:
    """Mining's offence and credit rules.

    A collision is an overlap while moving faster than ``moving_mps``; a road-border offence is a
    road-border distance of at most ``border_margin_m``. The credited frames are those served from
    ``credit_gap_ticks + credit_width_ticks`` ticks before the offence to ``credit_gap_ticks`` ticks
    before it, both included (``credit_width_ticks + 1`` ticks). ``border_margin_m`` is at most
    ``NEAR_MISS_M``, the margin within which the rollout measures the road-border distance.

    With ``label``, every credited frame also gets a repaired label under those rules and the kept
    ones become training Scenes. Without it, mining records the offences and their credited frames
    only.

    With ``restart_gap_s``, a rollout ends on its first offence, and a rollout that ends before its
    route's end starts again from the recording ``restart_gap_s`` after the frame it ended on, or
    after the frame its ego had reached when that is further along, to the same end, until none is
    left (whole-route mining, every piece a mined record of its own). With ``max_lag_m`` as well, a
    rollout also ends, without an offence, when its ego falls more than ``max_lag_m`` of recorded
    route behind the frame it is served; with ``max_lead_m``, when its ego gets more than
    ``max_lead_m`` of recorded route ahead of it, where the recorded scene no longer surrounds it.
    """

    border_margin_m: float = 0.0
    moving_mps: float = 1.0
    credit_gap_ticks: int = 15
    credit_width_ticks: int = 15
    label: LabelRules | None = None
    restart_gap_s: float | None = None
    max_lag_m: float | None = None
    max_lead_m: float | None = None

    @classmethod
    def read(cls, config: Mapping[str, Any]) -> MiningRules:
        """The rules of a job config's `mining` block; a key it does not name keeps its default."""
        config = require_mapping(config, "mining")
        if unknown := set(config) - set(cls.__dataclass_fields__):
            raise ValueError(f"unknown mining keys {sorted(unknown)}")
        border_margin_m = float(config.get("border_margin_m", cls.border_margin_m))
        if not 0.0 <= border_margin_m <= NEAR_MISS_M:
            raise ValueError(
                f"mining border_margin_m {border_margin_m} is outside 0 to {NEAR_MISS_M} m, the margin"
                " within which the rollout measures the road-border distance"
            )
        for key in ("max_lag_m", "max_lead_m"):
            if config.get(key) is not None and config.get("restart_gap_s") is None:
                raise ValueError(f"mining.{key} ends whole-route rollouts and needs restart_gap_s")
        return cls(
            border_margin_m=border_margin_m,
            moving_mps=float(config.get("moving_mps", cls.moving_mps)),
            credit_gap_ticks=require_int(
                config.get("credit_gap_ticks", cls.credit_gap_ticks), "credit_gap_ticks", minimum=0
            ),
            credit_width_ticks=require_int(
                config.get("credit_width_ticks", cls.credit_width_ticks),
                "credit_width_ticks",
                minimum=1,
            ),
            label=LabelRules.read(config["label"]) if "label" in config else None,
            restart_gap_s=None
            if config.get("restart_gap_s") is None
            else require_float(config["restart_gap_s"], "mining.restart_gap_s", minimum=0.0),
            max_lag_m=None
            if config.get("max_lag_m") is None
            else require_float(config["max_lag_m"], "mining.max_lag_m", minimum=0.0),
            max_lead_m=None
            if config.get("max_lead_m") is None
            else require_float(config["max_lead_m"], "mining.max_lead_m", minimum=0.0),
        )


def offending(
    active: torch.Tensor,
    clearance_m: torch.Tensor,
    speed: torch.Tensor,
    border_m: torch.Tensor,
    rules: MiningRules,
) -> torch.Tensor:
    """Whether each `active` ego offends under `rules`, per kind of `OFFENCES` `(2, ...)`: a collision, any overlap (`clearance_m` below zero) at a `speed` above `rules.moving_mps`, and a road-border offence, a `border_m` of at most `rules.border_margin_m`."""
    return torch.stack(
        [
            active & (clearance_m < 0) & (speed > rules.moving_mps),
            active & (border_m <= rules.border_margin_m),
        ]
    )


def first_offences(
    results: Mapping[str, torch.Tensor], from_tick: int, rules: MiningRules
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Each episode's first offence tick at or after ``from_tick`` `(B,)`, its kind, and its start.

    The tick is -1 without an offence. The kind is an index into ``OFFENCES`` (the collision when
    both start on one tick). The third value says whether the episode already offends on its first
    tick, under ``rules``.
    """
    active = results["active"]
    flags = offending(active, results["clearance_m"], results["speed"], results["border_m"], rules)
    ticks = torch.arange(active.shape[1], device=active.device)
    first = torch.where(flags & (ticks >= from_tick), ticks, active.shape[1]).amin(-1)
    tick, kind = first.amin(0), (first[1] < first[0]).long()
    return torch.where(tick < active.shape[1], tick, -1), kind, flags[:, :, 0].any(0)


def mined_records(
    extras: Sequence[Mapping[str, Any]],
    results: Mapping[str, torch.Tensor],
    from_tick: int,
    rules: MiningRules,
) -> list[dict[str, Any]]:
    """One record per episode of a judged rollout, in row order.

    ``results`` is the rollout with ``overlap_kind`` and ``overlap_at_fault``. Each record holds:

    - its ``extras``: the route, its recording, the requested start row ``start_row`` and the row
      its frame 0 is served from, ``model_start_row``;
    - the outcome, the first offence after ``from_tick`` and its tick;
    - for a collision, the contact kind and whether it is the ego's fault: the judge's verdict on
      the first contact of the track it overlaps on the offence tick (``NONE`` and not at fault
      without one);
    - the distance driven up to the offence;
    - the frames credited with it, each with its tick, the episode frame served, that frame's
      recorded row, the simulated ego's pose ``[x, y, cos, sin]`` and speed on that tick and the
      recorded ego's pose at that frame (the simulator's frame).

    An offence with credited frames also carries the poses `(T, 4)` the ego drove from its first
    credited tick to the offence tick, both included.
    """
    tick, kind, unclean = first_offences(results, from_tick, rules)
    active = results["active"]
    ticks = torch.arange(active.shape[1], device=active.device)
    driven = (
        segment_lengths(results["pose"][..., :2].double())
        * (active[:, 1:] & ((tick[:, None] < 0) | (ticks[1:] <= tick[:, None])))
    ).sum(-1)
    on_offence = tick.clamp(min=0)[:, None]
    contact = results["overlap_kind"].to(ticks.device).gather(1, on_offence)[:, 0]
    at_fault = results["overlap_at_fault"].to(ticks.device).gather(1, on_offence)[:, 0]
    low = tick - rules.credit_gap_ticks - rules.credit_width_ticks
    high = tick - rules.credit_gap_ticks
    credited = (ticks >= low[:, None]) & (ticks <= high[:, None]) & active & (low[:, None] >= 0)
    row, at = credited.nonzero(as_tuple=True)
    served = results["frame"].to(ticks.device)[row, at]
    gathered = zip(
        *(
            value.cpu().tolist()
            for value in (
                row,
                at,
                served,
                results["pose"][row, at],
                results["speed"][row, at],
                results["route_poses"].to(ticks.device)[row, served],
            )
        ),
        strict=True,
    )
    by_row: dict[int, dict[int, dict[str, Any]]] = {}
    for r, t, frame, pose, speed, recorded in gathered:
        by_row.setdefault(r, {}).setdefault(
            frame, {"tick": t, "pose": pose, "speed": speed, "recorded_pose": recorded}
        )
    pose_rows = results["pose"].cpu()
    columns = [value.cpu().tolist() for value in (tick, kind, unclean, driven, contact, at_fault)]
    records = []
    for i, (extra, first, index, start_dirty, metres, contact_code, fault) in enumerate(
        zip(extras, *columns, strict=True)
    ):
        record: dict[str, Any] = {**extra, "driven_m": metres}
        if start_dirty:
            records.append(record | {"outcome": "start_not_clean"})
            continue
        if first < 0:
            records.append(record | {"outcome": "clean"})
            continue
        fits = first - rules.credit_gap_ticks - rules.credit_width_ticks >= 0
        collision = OFFENCES[index] == "collision"
        frames = by_row.get(i, {})
        credited_entries = [
            {"frame": frame, "row": extra["model_start_row"] + frame, **entry}
            for frame, entry in frames.items()
        ]
        outcome = {
            "outcome": "offence" if fits else "offence_before_credit_window",
            "offence": OFFENCES[index],
            "offence_tick": first,
            "contact_kind": ContactKind(contact_code).name if collision else None,
            "at_fault": fault if collision else None,
            "credited": credited_entries,
        }
        if credited_entries:
            start = credited_entries[0]["tick"]
            outcome["driven_poses"] = pose_rows[i, start : first + 1].tolist()
        records.append(record | outcome)
    return records


def mpd(records: Sequence[Mapping[str, Any]]) -> dict[str, Any]:
    """Pseudo MpD of the mined ``records`` (``mined_records``).

    Returns the routes that start clean and the km they drove up to their first offence (or to their
    end without one). Per kind it gives the routes whose first offence is of that kind and the km
    per such offence (None without one). The kinds are:

    - ``collision``: every contact, whoever's fault;
    - ``collision_at_fault``: a contact the judge found the ego's fault;
    - ``road_border``;
    - ``any``: every offence;
    - ``any_at_fault``: a road-border offence or an at-fault contact.

    A route that starts offending counts in none.
    """
    judged = [record for record in records if record["outcome"] != "start_not_clean"]
    km = sum(record["driven_m"] for record in judged) / 1000.0
    offences = [record for record in judged if "offence" in record]
    collisions = [record for record in offences if record["offence"] == "collision"]
    at_fault = sum(record["at_fault"] for record in collisions)
    borders = len(offences) - len(collisions)
    counts = {
        "collision": len(collisions),
        "collision_at_fault": at_fault,
        "road_border": borders,
        "any": len(offences),
        "any_at_fault": borders + at_fault,
    }
    return {
        "routes": len(judged),
        "km": km,
        "offences": {
            kind: {"routes": count, "km_per_offence": km / count if count else None}
            for kind, count in counts.items()
        },
    }
