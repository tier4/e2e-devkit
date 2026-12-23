"""The map's lanes for the margin evaluator: the shared path lanes with the margin's own queries.

``MarginLaneLayout`` extends ``contacts.lane_layout.PathLaneLayout`` (the lanes of the
side-contact rule, with the lane a box starts in along a drive's path, ``start_lanes``,
and whether boxes stay in it, ``inside``) with what only the margin evaluator asks of
the map: whether a road user's box touches a lanelet (``on_road``). It stays beside its
only caller until a second evaluator needs it; ``start_lanes``, ``inside`` and
``same_way`` (whether a box lies in one lane that runs its way) are in ``lane_layout``,
for every closed-loop evaluator and the contact rule.
"""

from __future__ import annotations

import numpy as np
import numpy.typing as npt
import shapely

from e2e_devkit.evaluation.contacts.lane_layout import PathLaneLayout


class MarginLaneLayout(PathLaneLayout):
    """``PathLaneLayout`` with the margin evaluator's queries, all in Scene coordinates."""

    def on_road(self, corners: npt.ArrayLike) -> npt.NDArray[np.bool_]:
        """`(N,)` whether each box `(N, 4, 2)` in Scene coordinates touches a lanelet of ``lanes``."""
        boxes = shapely.polygons(self._native(corners))
        touching = np.zeros(len(boxes), dtype=bool)
        if self.ids and len(boxes):
            hits, _ = self.index.query(boxes, predicate="intersects")
            touching[hits] = True
        return touching
