"""The batched replay judge's segment rows, pass rules and pooled summaries.

It builds one row and one t-digest sidecar per rollout, a pass verdict per row under a pass
condition, and the group summary and the `all` totals of many rows (`summary.json`)."""

from __future__ import annotations

import math
import random
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch

from e2e_devkit.common.extras import require_extra
from e2e_devkit.common.validation import require_float, require_int, require_mapping
from e2e_devkit.data.standstill import STANDSTILL_MPS
from e2e_devkit.evaluation.closed_loop.segments import (
    GT_DIFF_BIN,
    NEAR_MISS_M,
    STRONG_BRAKE_MPS2,
    comfort_block,
    segment_rows,
)
from e2e_devkit.evaluation.closed_loop.turn_interval import interval_stats
from e2e_devkit.evaluation.contacts.collisions import ContactKind
from e2e_devkit.sim.batched.simulator import TERMINATIONS

if TYPE_CHECKING:
    from tdigest import TDigest
    from tdigest.tdigest import Centroid

else:
    TDigest = require_extra("tdigest").TDigest
    Centroid = require_extra("tdigest.tdigest").Centroid


@dataclass(frozen=True)
class Route:
    """One rolled-out route.

    It holds the route's identity, the perception mode it ran in, the recorded frame it starts at,
    and extra fields copied into its segment row.
    """

    route_id: str
    perception_mode: str
    frame_start: int = 0
    extra: dict = field(default_factory=dict)


PASS_CHECKS = (
    "collision",
    "road_border",
    "red_light_violation",
    "strong_brake",
    "goal_reach",
    "snap",
)
DIGEST_SEED = 20260731
GT_SPEED_SERIES = (
    "slow",
    "fast",
    "harsh_accel",
    "harsh_brake",
    "gentle_accel",
    "gentle_brake",
)
ROW_FLAT = (
    "n_steps_run",
    "terminated",
    "route_completion",
    "mean_gt_deviation_m",
    "gt_deviation_unmeasured_rate",
    "progress_m",
)
ROW_BLOCKS = (
    "object",
    "contact",
    "road_border",
    "red_light_violation",
    "strong_brake",
    "gt_speed",
    "turn_indicator",
    "reproducer",
)
BLOCK_KEYS = {
    "object": (
        "miss_thresh_m",
        "miss_steps",
        "miss_count",
        "clearance_min_m",
        "clearance_mean_m",
        "clearance_p5_m",
        "clearance_finite_steps",
    ),
    "strong_brake": ("thresh_mps2", "strongest_mps2", "steps", "count"),
}
BLOCK_KEYS["road_border"] = (
    "miss_thresh_m",
    "collision_steps",
    "collision_count",
    *BLOCK_KEYS["object"][1:],
)


def passes(row: dict, condition: dict) -> bool:
    """Whether a segment row meets every enabled check of `condition`."""
    failed = {
        "collision": row["contact"]["at_fault_count"] > 0,
        "road_border": row["road_border"]["collision_count"] > 0,
        "red_light_violation": row["red_light_violation"]["count"] > 0,
        "strong_brake": row["strong_brake"]["count"] > 0,
        "goal_reach": row["terminated"] != "goal",
        "snap": row["reproducer"]["snap_count"] > 0,
    }
    return not any(condition[check] and failed[check] for check in PASS_CHECKS)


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


def validate_clearance_digests(rows: Sequence[dict], sidecars: Sequence[dict]) -> None:
    """Keep pooled percentiles on the same finite samples as the segment statistics."""
    by_route = {side["route"]: side for side in sidecars}
    for row in rows:
        side = by_route.get(row["route"], {})
        for name in ("object", "road_border"):
            field = f"clearance digest {row['route']}/{name}"
            expected = require_int(row[name]["clearance_finite_steps"], field, minimum=0)
            if name not in side:
                if expected:
                    raise ValueError(f"missing {field} for {expected} finite samples")
                continue
            value = require_mapping(side[name], field)
            count = require_float(value.get("n"), f"{field} sample count", minimum=0)
            centroids = value.get("centroids")
            if not isinstance(centroids, list):
                raise ValueError(f"{field} requires a centroid list")
            weights = []
            for point in centroids:
                point = require_mapping(point, f"{field} centroid")
                require_float(point.get("m"), f"{field} centroid mean")
                weights.append(
                    require_float(
                        point.get("c"), f"{field} centroid weight", minimum=0, inclusive=False
                    )
                )
            # Centroid weights may be fractional; tolerate rounding, not a missing sample.
            if count != expected or not math.isclose(
                math.fsum(weights), expected, rel_tol=0.0, abs_tol=1e-6
            ):
                raise ValueError(f"{field} sample count differs from {expected} finite samples")


def merged_percentile(digests: list[dict], percentile: float) -> float:
    """The ``percentile`` of the pooled centroids of serialized t-digests, whatever their order.

    Equal means are summed into one centroid, then each centroid sits at the mid-rank of its
    weight and the percentile is interpolated linearly.
    """
    centroids = [(c["m"], c["c"]) for d in digests for c in d["centroids"]]
    if not centroids:
        return math.inf
    means, weights = np.array(centroids, dtype=np.float64).T
    order = np.lexsort((weights, means))  # ties by weight, so the sums do not depend on input order
    means, weights = means[order], weights[order]
    first = np.flatnonzero(np.r_[True, means[1:] != means[:-1]])
    means, weights = means[first], np.add.reduceat(weights, first)
    midranks = np.cumsum(weights) - weights / 2
    return float(np.interp(float(percentile) / 100 * weights.sum(), midranks, means))


def closed_loop_rows(
    jobs: list, results: dict[str, torch.Tensor], dt: float
) -> tuple[list[dict], list[dict]]:
    """The segment row of every job and the t-digest sidecar of its clearances.

    The rows are in the closed-loop evaluation's key order. The sidecar digests the object and
    road-border clearances.
    """
    results = {
        key: value.cpu() for key, value in results.items()
    }  # the judge's tensors are on the host
    rows = segment_rows(results, TERMINATIONS, dt)
    live = results["active"]
    clearances = {
        "object": results["clearance_m"].cpu(),
        "road_border": results["border_m"].cpu(),
    }
    comfort = comfort_block(results, dt)
    out, sidecars = [], []
    for index, (job, metrics) in enumerate(zip(jobs, rows, strict=True)):
        entry: Route = job.entry
        frames = int(results["frame_counts"][index])
        row = {
            "route": entry.route_id,
            **entry.extra,
            "perception_mode": entry.perception_mode,
            "frames": frames,
        }
        row.update({key: metrics[key] for key in ROW_FLAT})
        for name in ROW_BLOCKS:
            block = metrics[name]
            keys = BLOCK_KEYS.get(name, tuple(block))
            row[name] = {key: block[key] for key in keys}
        if comfort is not None:
            row["comfort"] = {key: value[index].item() for key, value in comfort.items()}
            recorded = results["route_speeds"][index, :frames]
            if (
                entry.perception_mode == "replayer"
                and results["speed"][index, 0].abs() <= STANDSTILL_MPS
                and recorded[0] <= STANDSTILL_MPS
                and (recorded > STANDSTILL_MPS).any()
            ):
                row["did_not_depart"] = row["comfort"]["max_speed_mps"] <= STANDSTILL_MPS
        side: dict[str, Any] = {"route": entry.route_id}
        for name, values in clearances.items():
            series = values[index][live[index]].to(torch.float32).numpy()
            built = digest(series)
            if built is not None:
                side[name] = built
        out.append(row)
        sidecars.append(side)
    return out, sidecars


def _family(
    rows: list[dict],
    name: str,
    prefixes: tuple[str | None, ...],
    total: int,
    threshold: tuple[str, float] | None = None,
) -> dict:
    """Pool the step and event counts of block ``name`` over ``rows``.

    It gives totals, segments with steps, and per-step and per-segment rates.
    """
    out = dict([threshold]) if threshold else {}
    for prefix in prefixes:
        steps_key, count_key, segments_key, step_rate, segment_rate = (
            f"{prefix}_{key}" if prefix else key
            for key in ("steps", "count", "segments", "step_rate", "segment_rate")
        )
        steps = sum(int(row[name][steps_key]) for row in rows)
        segments = sum(1 for row in rows if int(row[name][steps_key]) > 0)
        out[steps_key] = steps
        out[count_key] = sum(int(row[name][count_key]) for row in rows)
        out[segments_key] = segments
        out[step_rate] = steps / total if total else 0.0
        out[segment_rate] = segments / len(rows) if rows else 0.0
    return out


def _pool_clearance(rows: list[dict], digests: list[dict], name: str) -> dict:
    """Pool the clearance minimum, mean and 5th percentile of block ``name``.

    The mean is weighted by each row's steps with a finite clearance. The percentile is read from the merged digests.
    """
    mins = [
        row[name]["clearance_min_m"] for row in rows if math.isfinite(row[name]["clearance_min_m"])
    ]
    measured = [
        row
        for row in rows
        if math.isfinite(row[name]["clearance_mean_m"]) and row[name]["clearance_finite_steps"] > 0
    ]
    means = [row[name]["clearance_mean_m"] for row in measured]
    weights = [row[name]["clearance_finite_steps"] for row in measured]
    found = [side[name] for side in digests if name in side]
    p5s = [
        row[name]["clearance_p5_m"] for row in rows if math.isfinite(row[name]["clearance_p5_m"])
    ]
    return {
        "clearance_min_m": min(mins) if mins else math.inf,
        "clearance_mean_m": float(np.average(means, weights=weights)) if means else math.inf,
        "clearance_p5_m": merged_percentile(found, 5) if found else (min(p5s) if p5s else math.inf),
    }


def _histogram_p99(n: int, histograms: list[dict]) -> float | None:
    """The upper bin edge reaching 99% of ``n`` values, from summed sparse histograms.

    The histograms count only the positive values; the rest of the ``n`` are zeros.
    """
    if not n:
        return None
    total: dict[int, int] = {}
    for histogram in histograms:
        for key, count in histogram.items():
            total[int(key)] = total.get(int(key), 0) + int(count)
    target, cumulative = 0.99 * n, n - sum(total.values())
    if cumulative >= target:
        return 0.0
    for key in sorted(total):
        cumulative += total[key]
        if cumulative >= target:
            return (key + 1) * GT_DIFF_BIN
    return 0.0


def _pool_gt_speed(rows: list[dict]) -> dict:
    """Pool the `gt_speed` blocks: step-weighted means, maxima and histogram 99th percentiles."""
    blocks = [row["gt_speed"] for row in rows]
    n = sum(block["n"] for block in blocks)
    out: dict = {"n_steps": n}
    for name in GT_SPEED_SERIES:
        out[name] = {
            "mean": sum(b[f"{name}_sum"] for b in blocks) / n if n else None,
            "p99": _histogram_p99(n, [b[f"{name}_hist"] for b in blocks]),
            "max": max((float(b[f"{name}_max"]) for b in blocks), default=None),
        }
    return out


def pool_gt_deviation(items: list[dict], steps_key: str) -> dict:
    """Pool the mean recorded-path deviation and its unmeasured rate.

    The mean is weighted by measured steps and the rate by steps.
    """
    weighted = [
        (
            float(item["mean_gt_deviation_m"]),
            float(item[steps_key]) * (1.0 - float(item["gt_deviation_unmeasured_rate"])),
        )
        for item in items
        if math.isfinite(float(item["mean_gt_deviation_m"]))
    ]
    weighted = [(value, weight) for value, weight in weighted if weight > 0]
    weight = sum(w for _, w in weighted)
    total = sum(float(item[steps_key]) for item in items)
    rate = sum(
        float(item[steps_key]) * float(item["gt_deviation_unmeasured_rate"]) for item in items
    )
    return {
        "mean_gt_deviation_m": sum(v * w for v, w in weighted) / weight if weight else math.inf,
        "gt_deviation_unmeasured_rate": rate / total if total else 0.0,
    }


def _departure_counts(eligible: int, missed: int) -> dict:
    """Pool unassisted replay starts where the recorded ego moved away from rest."""
    return {
        "n_departure_opportunities": eligible,
        "n_did_not_depart": missed,
        "did_not_depart_rate": missed / eligible if eligible else None,
    }


def summarize(rows: list[dict], digests: list[dict]) -> dict:
    """The group summary of `rows`, whose `passed` verdicts it counts."""
    n = len(rows)
    total = sum(int(row["n_steps_run"]) for row in rows)
    terminations: dict[str, int] = {}
    for row in rows:
        terminations[row["terminated"]] = terminations.get(row["terminated"], 0) + 1
    object_block = _family(rows, "object", ("miss",), total, ("miss_thresh_m", NEAR_MISS_M))
    object_block.update(_pool_clearance(rows, digests, "object"))
    border_block = _family(
        rows, "road_border", ("collision", "miss"), total, ("miss_thresh_m", NEAR_MISS_M)
    )
    border_block.update(_pool_clearance(rows, digests, "road_border"))
    brake = _family(rows, "strong_brake", (None,), total, ("thresh_mps2", STRONG_BRAKE_MPS2))
    brake["strongest_mps2"] = min(
        (r["strong_brake"]["strongest_mps2"] for r in rows), default=math.inf
    )
    turn = {
        key: sum(int(row["turn_indicator"][key]) for row in rows)
        for key in ("transition_correct", "transition_total", "fp_count", "fp_total")
    }
    reproducer = {
        key: sum(int(row["reproducer"][key]) for row in rows)
        for key in ("expand_count", "snap_count", "normal_steps", "repeat_steps")
    }
    passed = sum(row["passed"] for row in rows)
    diverged = terminations.get("diverged", 0)
    return {
        "n_segments": n,
        **_departure_counts(
            sum("did_not_depart" in row for row in rows),
            sum(row.get("did_not_depart", False) for row in rows),
        ),
        "total_steps": total,
        "gt_total_steps": sum(row["frames"] for row in rows),
        "mean_route_completion": float(np.mean([r["route_completion"] for r in rows]))
        if rows
        else 0.0,
        **pool_gt_deviation(rows, "n_steps_run"),
        "n_segments_diverged": diverged,
        "diverged_segment_rate": diverged / n if n else 0.0,
        "object": object_block,
        "contact": {
            "count": sum(int(row["contact"]["count"]) for row in rows),
            "at_fault_count": sum(int(row["contact"]["at_fault_count"]) for row in rows),
            **{
                key: sum(int(row["contact"][key]) for row in rows)
                for key in (
                    f"{kind.name.lower()}_count" for kind in ContactKind if kind != ContactKind.NONE
                )
            },
            "at_fault_segments": sum(1 for row in rows if row["contact"]["at_fault_count"] > 0),
            "ttc_violation_segments": sum(int(row["contact"]["ttc_violation"]) for row in rows),
        },
        "road_border": border_block,
        "red_light_violation": _family(rows, "red_light_violation", (None,), total),
        "strong_brake": brake,
        "turn_indicator": {
            "transition_correct": turn["transition_correct"],
            "transition_total": turn["transition_total"],
            "transition_accuracy": turn["transition_correct"] / turn["transition_total"]
            if turn["transition_total"]
            else None,
            "fp_count": turn["fp_count"],
            "fp_total": turn["fp_total"],
            "false_positive_rate": turn["fp_count"] / turn["fp_total"]
            if turn["fp_total"]
            else None,
            "interval_stats": interval_stats(
                [interval for row in rows for interval in row["turn_indicator"]["intervals"]]
            ),
        },
        "terminated_counts": terminations,
        "reproducer": {
            **reproducer,
            "repeat_step_rate": reproducer["repeat_steps"] / total if total else 0.0,
        },
        "gt_speed": _pool_gt_speed(rows),
        "pass_count": passed,
        "fail_count": n - passed,
        "pass_rate": passed / n if n else 0.0,
        "n_routes": len({row["route"] for row in rows}),
    }


def groups_manifest(summaries: list[dict]) -> dict:
    """Pool group summaries into the `all` totals of `summary.json`, means and pass rate."""
    n = sum(s["n_segments"] for s in summaries)
    out = {
        "n_groups": len(summaries),
        **_departure_counts(
            sum(s["n_departure_opportunities"] for s in summaries),
            sum(s["n_did_not_depart"] for s in summaries),
        ),
        "n_segments": n,
        "total_steps": sum(s["total_steps"] for s in summaries),
        "gt_total_steps": sum(s["gt_total_steps"] for s in summaries),
        "mean_route_completion": sum(
            s["mean_route_completion"] * s["n_segments"] for s in summaries
        )
        / n
        if n
        else 0.0,
        **pool_gt_deviation(summaries, "total_steps"),
        "total_curb_hits": sum(s["road_border"]["collision_count"] for s in summaries),
        "total_snaps": sum(s["reproducer"]["snap_count"] for s in summaries),
        "total_red_light_violations": sum(s["red_light_violation"]["count"] for s in summaries),
        "total_strong_brakes": sum(s["strong_brake"]["count"] for s in summaries),
        "n_segments_diverged": sum(s["n_segments_diverged"] for s in summaries),
        "n_pass_segments": sum(s["pass_count"] for s in summaries),
        "n_fail_segments": sum(s["fail_count"] for s in summaries),
    }
    out["pass_rate"] = out["n_pass_segments"] / n if n else 0.0
    return out
