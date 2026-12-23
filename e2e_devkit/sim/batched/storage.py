"""Recorded frames of a batch of episodes on the device, without zero-padded slots."""

from __future__ import annotations

from collections.abc import Collection, Mapping
from dataclasses import dataclass
from typing import Protocol

import torch

from e2e_devkit.sim.batched.poses import ModelFrames


class FrameSource(Protocol):
    """Recorded frames of a batch of episodes that the simulator gathers by episode and frame number, and serves on its simulated egos."""

    def gather(self, rows: torch.Tensor, index: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return frame `index` `(B,)` of each episode in `rows` `(B,)` as dense tensors `(B, ...)`."""
        ...

    def check(self, rows: torch.Tensor, index: torch.Tensor) -> None:
        """Reject frames the simulator cannot serve."""
        ...

    def seed(self, rows: torch.Tensor, index: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """The recorded ego history `(B, H, 7)` and turn-indicator history `(B, H)` of frame `index`."""
        ...

    def serve(
        self,
        scene: dict[str, torch.Tensor],
        relative: torch.Tensor,
        ego_history: torch.Tensor,
        turns: torch.Tensor,
    ) -> torch.Tensor:
        """Centre the gathered `scene` on the ego at `relative` `(B, 4)` in its recorded frame, put the simulated `ego_history` `(B, H, 7)` and commanded `turns` `(B, H)` in it, and return the recorded current turn indicator `(B,)`."""
        ...


@dataclass(frozen=True)
class _Stored:
    """One stored tensor: frame-indexed `(B, F, ...)` or the valid slots of a group `(N, ...)`."""

    data: torch.Tensor
    group: str | None


@dataclass(frozen=True)
class _Group:
    """Valid-slot count `(B, F)` and the start of each frame's slots in the group's flat buffers `(B, F)`."""

    count: torch.Tensor
    start: torch.Tensor


class FrameStore(ModelFrames):
    """Prepared model tensors `(B, F, ...)` per recorded frame; slot tensors keep only the valid leading slots of each frame."""

    def __init__(
        self,
        frames: Mapping[str, torch.Tensor],
        slot_groups: Mapping[str, Collection[str]],
    ) -> None:
        """Store `frames`; each key of `slot_groups` names the tensor whose non-zero slots (axis 2, valid slots first) are kept for every member tensor of its group."""
        self.groups: dict[str, _Group] = {}
        masks: dict[str, torch.Tensor] = {}
        membership: dict[str, str] = {}
        for key, members in slot_groups.items():
            reference = frames[key]
            valid = reference.flatten(3).abs().sum(-1) > 0
            count = valid.sum(-1)
            if not bool(
                (
                    valid == (torch.arange(valid.shape[-1], device=valid.device) < count[..., None])
                ).all()
            ):
                raise ValueError(f"{key} has padding slots before valid slots")
            start = torch.cumsum(count.flatten(), 0).reshape(count.shape) - count
            self.groups[key] = _Group(count=count, start=start)
            masks[key] = valid
            for member in {key, *members}:
                membership[member] = key
        self.stored: dict[str, _Stored] = {}
        for key, value in frames.items():
            group = membership.get(key)
            if group is not None:
                valid = masks[group]
                if bool(value[~valid].ne(0).any()):
                    raise ValueError(f"{key} holds data in slots that {group} marks as padding")
                value = value[valid]
            self.stored[key] = _Stored(value, group)

    def gather(self, rows: torch.Tensor, index: torch.Tensor) -> dict[str, torch.Tensor]:
        """Return frame `index` `(B,)` of each episode in `rows` `(B,)` as dense tensors `(B, ...)`.

        Slot tensors are as wide as the fullest of these frames. Reading those widths costs one host
        sync per gather, which buys planner inputs far narrower than the padded slot count.
        """
        counts = {key: group.count[rows, index] for key, group in self.groups.items()}
        maxima = (
            torch.stack([count.max() for count in counts.values()]).clamp(min=1).tolist()
            if counts
            else []
        )
        widths = dict(zip(counts, maxima, strict=True))
        slots = {}
        for key, group in self.groups.items():
            positions = torch.arange(widths[key], device=rows.device)[None]
            present = positions < counts[key][:, None]
            slots[key] = (
                torch.where(present, group.start[rows, index][:, None] + positions, 0),
                present,
            )
        out = {}
        for key, stored in self.stored.items():
            if stored.group is None:
                value = stored.data[rows, index]
            else:
                flat, present = slots[stored.group]
                value = (
                    stored.data[flat]
                    if stored.data.shape[0]
                    else stored.data.new_zeros(flat.shape + stored.data.shape[1:])
                )
                value.masked_fill_(~present.reshape(*present.shape, *([1] * (value.ndim - 2))), 0)
            out[key] = value
        return out

    def to(self, device: torch.device) -> FrameStore:
        """Return the store with every tensor moved to `device`."""
        moved = FrameStore.__new__(FrameStore)
        moved.groups = {
            key: _Group(group.count.to(device), group.start.to(device))
            for key, group in self.groups.items()
        }
        moved.stored = {
            key: _Stored(stored.data.to(device), stored.group)
            for key, stored in self.stored.items()
        }
        return moved
