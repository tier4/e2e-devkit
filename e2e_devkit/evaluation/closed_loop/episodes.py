"""Select continuous T4Scene intervals and resolve replay episodes."""

from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from e2e_devkit.common.launch import shard
from e2e_devkit.common.validation import require_int
from e2e_devkit.data.t4.datalists import AnchorDataList, RangeDataList
from e2e_devkit.data.t4.index import RangeIndex
from e2e_devkit.data.t4.references import RangeRef
from e2e_devkit.data.window_id import window_id


@dataclass(frozen=True)
class EpisodeInterval:
    """The half-open time interval ``[start_ns, end_ns)`` to replay inside a stored range.

    History rows before ``start_ns`` are not part of it. ``perception_mode`` is the mode to replay
    under; None takes the evaluation config's.
    """

    scene_id: str
    start_ns: int
    end_ns: int
    perception_mode: str | None = None


def build_data_list(
    index: str | Path, spans: Iterable[RangeRef | EpisodeInterval]
) -> RangeDataList:
    """Select explicit row counts or half-open time intervals for rollout."""
    catalog = RangeIndex(Path(index).resolve())
    rows = []
    for span in spans:
        if isinstance(span, EpisodeInterval):
            start, stop = catalog.rows_for_interval(span.scene_id, span.start_ns, span.end_ns)
            ref = RangeRef(span.scene_id, start, stop - start, span.perception_mode)
        else:
            ref = span
        require_int(ref.num_rows, "num_rows", minimum=2)
        rows.append(ref)
    return RangeDataList(catalog, rows)


@dataclass(frozen=True)
class EpisodeRow:
    """One data-list row to roll out under one perturbation.

    ``scene`` is its recording, ``start_row`` the Scene row it starts at, ``frame`` the LiDAR frame of
    its data-list row's start and ``end_row`` the exclusive stop row (None for an anchor row).
    ``digest`` is the recording's content digest, which the window id contains. ``perturbation`` is
    the index of the perturbation, and ``suffix`` names the row's route. ``perception_mode`` is the
    one its data-list entry names; None takes the job's. ``restart`` counts how many times its route
    has started again, named in the route from the first.
    """

    scene: str
    start_row: int
    frame: int
    digest: str
    end_row: int | None
    perturbation: int = 0
    suffix: str = ""
    perception_mode: str | None = None
    restart: int = 0

    @property
    def token(self) -> str:
        piece = f"~r{self.restart}" if self.restart else ""
        return f"{window_id(self.scene, self.frame, self.digest)}{self.suffix}{piece}"


def episode_rows(
    data_list: AnchorDataList | RangeDataList, rank: int, world_size: int, perturbations: int
) -> list[EpisodeRow]:
    """Resolve this rank's frame identities, exclusive stops and perturbations."""
    many = perturbations > 1
    frames: dict[str, tuple[np.ndarray | range, str]] = {}
    rows: list[EpisodeRow] = []
    references: Sequence[RangeRef | tuple[str, int]] = data_list.rows
    for ref in shard(references, rank, world_size):
        mode = None
        if isinstance(ref, RangeRef):
            scene, start = ref.scene_id, ref.start_row
            end = ref.stop
            mode = ref.perception_mode
            if ref.num_rows < 2:
                raise ValueError("rollout requires at least two rows")
            suffix = f"~n{ref.num_rows}"
        else:
            scene, start = ref
            end = None
            suffix = ""
        # Each recording is opened once, for its rows' window ids and versions.
        if scene not in frames:
            catalog = (
                data_list.range_index if isinstance(data_list, RangeDataList) else data_list.dataset
            )
            if "first_frame" in catalog[scene]:
                sample = catalog[scene]
                first = sample["first_frame"]
                frames[scene] = (
                    range(first, first + sample["rows"]),
                    sample["recording_digest" if "scene_manifest" in sample else "sha256"],
                )
            else:
                store = data_list.open_scene(scene)
                frames[scene] = store.frame_indices, store.digest
                store.close()
        indices, digest = frames[scene]
        frame = int(indices[int(start)])
        rows.extend(
            EpisodeRow(
                scene, int(start), frame, digest, end, k, suffix + (f"~p{k}" if many else ""), mode
            )
            for k in range(perturbations)
        )
    return rows
