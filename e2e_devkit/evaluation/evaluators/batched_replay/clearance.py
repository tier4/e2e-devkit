"""Deterministic per-route clearance sketches for pooled percentiles."""

from __future__ import annotations

import math
import random
from typing import TYPE_CHECKING, Any

import numpy as np

from e2e_devkit.common.extras import require_extra

if TYPE_CHECKING:
    from tdigest import TDigest
    from tdigest.tdigest import Centroid

else:
    TDigest = require_extra("tdigest").TDigest
    Centroid = require_extra("tdigest.tdigest").Centroid


DIGEST_SEED = 20260731


class _Digest(TDigest):
    """A t-digest whose ties between nearest centroids are broken by its own random generator.

    The generator is ``random.Random(DIGEST_SEED)``, not the global ``random`` state the library
    draws from, so the same samples always give the same digest, in any thread.
    """

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self.rng = random.Random(DIGEST_SEED)

    def update(self, x: float, w: float = 1) -> None:
        """The library's `update`, drawing from `self.rng`."""
        self.n += w
        if len(self) == 0:
            self._add_centroid(Centroid(x, w))
            return
        nearest = self._find_closest_centroids(x)
        while nearest and w > 0:
            j = self.rng.randrange(len(nearest))
            c_j = nearest[j]
            threshold = self._threshold(self._compute_centroid_quantile(c_j))
            if c_j.count + w > threshold:
                nearest.pop(j)
                continue
            delta_w = min(threshold - c_j.count, w)
            self._update_centroid(c_j, x, delta_w)
            w -= delta_w
            nearest.pop(j)
        if w > 0:
            self._add_centroid(Centroid(x, w))
        if len(self) > self.K / self.delta:
            self.compress()

    def compress(self) -> None:
        """The library's `compress`, on a digest sharing `self.rng`.

        The centroids are re-inserted in a pseudo-random order that steps through them by a number
        coprime to their count.
        """
        merged = _Digest(self.delta, self.K)
        merged.rng = self.rng
        centroids = list(self.C.values())  # type: ignore[has-type]
        count = len(centroids)
        while count:
            step = int(self.rng.random() * count)
            if math.gcd(step, count) == 1:
                break
        for i in range(1, count + 1):
            centroid = centroids[i * step % count]
            merged.update(centroid.mean, centroid.count)
        self.C = merged.C  # type: ignore[has-type]


def digest(values: np.ndarray) -> dict | None:
    """A serialized t-digest of the finite `values`, None without any."""
    finite = np.asarray(values, dtype=np.float64)
    finite = finite[np.isfinite(finite)]
    if not finite.size:
        return None
    built = _Digest()
    built.batch_update(finite.tolist())
    built.compress()
    return built.to_dict()
