"""Verdicts the catalog can compute but must not decide.

The catalog reports what the source says.  Whether what the source says is
*believable* is a judgement -- it needs a threshold, and a threshold is a
choice -- so it belongs in the authored store beside every other verdict,
written by a tool that says who it was and when.

The first such judgement: a labelled box should be near the ego that observed
it.  300 m is already generous for a sensor with ~100-200 m of range, and a box
beyond it is an upstream annotation defect: its position can be absurd while its
size and quaternion look valid.

Nothing here rewrites or drops a box.  The catalog keeps reporting what the
file says; this records that somebody looked and what they concluded.
"""

from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from e2e_devkit.common.validation import require_float

__all__ = [
    "DEFAULT_MAX_DISTANCE_M",
    "DEFAULT_MAX_EXTENT_M",
    "DEFAULT_MIN_EXTENT_M",
    "EXTENT_KIND",
    "GEOMETRY_KIND",
    "audit_annotation_extent",
    "audit_annotation_geometry",
]

#: The ``scene_audit.kind`` these verdicts are filed under.
GEOMETRY_KIND = "annotation_geometry"

#: How far a box may sit from the ego that observed it, in metres.  Not a
#: physical constant: LiDAR range is ~100-200 m, so 300 m is deliberately loose
#: enough that anything it flags is unarguable rather than borderline.
DEFAULT_MAX_DISTANCE_M = 300.0


def _now() -> str:
    """When this audit ran, as ``scene_audit.produced_at`` wants it.

    Not optional, though the column allows NULL.  The ``verdict`` view picks a scene's
    current verdict with ``ORDER BY produced_at DESC NULLS LAST`` -- so an undated verdict
    never becomes the current one over a dated one, however recently it was written.

    :return: an ISO-8601 UTC stamp.
    """
    return datetime.now(timezone.utc).isoformat()


#: The ``scene_audit.kind`` extent verdicts are filed under.  A separate kind
#: from the geometry one because they are independent defects: a box of an
#: impossible size can sit close to the ego, so merging them would hide which
#: check fired.
EXTENT_KIND = "annotation_extent"

#: Longest side a box may have, in metres.  The longest real road
#: vehicles are under 20 m, so 30 m is well clear of them.
DEFAULT_MAX_EXTENT_M = 30.0

#: Shortest side a box may have.  The narrowest labelled objects are
#: bicycles, so 0.1 m is below anything a labeller would draw.
DEFAULT_MIN_EXTENT_M = 0.1

#: One row per scene: how many boxes exceeded the distance, and the worst one.
#: Joined in SQL rather than in Python because a catalog holds a very large number of boxes
#: and frames.
_SCENE_GEOMETRY = """
SELECT s.scene_dir            AS scene_dir,
       count(*)               AS n_boxes,
       count(d.distance_m)    AS n_measured,
       sum(CASE WHEN d.distance_m > $limit THEN 1 ELSE 0 END) AS n_implausible,
       max(d.distance_m)      AS worst_m,
       count(DISTINCT CASE WHEN d.distance_m > $limit THEN d.track_id END) AS n_tracks
FROM (
    SELECT b.scene_id, b.track_id,
           sqrt((b.x - f.x) * (b.x - f.x) + (b.y - f.y) * (b.y - f.y)) AS distance_m
    FROM agent_box b
    LEFT JOIN frame f ON f.scene_id = b.scene_id AND f.frame_index = b.frame_index
) AS d
JOIN scene s ON s.scene_id = d.scene_id
GROUP BY s.scene_dir
"""


def audit_annotation_geometry(
    store: Path,
    catalog_db: Path,
    *,
    max_distance_m: float = DEFAULT_MAX_DISTANCE_M,
    created_by: Optional[str] = None,
) -> Dict[str, Any]:
    """Flag scenes whose annotation boxes sit implausibly far from the ego.

    Reads the derived catalog and writes verdicts to the authored store, which
    is the only direction that makes sense: the geometry is measured, the
    threshold is decided, and a rebuild of the catalog must not erase the
    conclusion.

    Only scenes with at least one implausible box get a row.  A scene with none
    is not recorded as ``clean``: absence of a verdict already means "nothing
    was flagged", and a row for every such scene would bury the few that matter.
    The exception is a scene that an earlier run of this audit flagged and this
    run measured and passed: it gets a ``clean`` verdict, so the newest verdict on
    it (what the ``verdict`` view and list selections read) is this run's, not a
    stale flag.  A scene with a box this run could not measure (no ego pose on its
    frame, or no readable boxes at all) keeps its flag: the unmeasured box may be
    the one the flag was about.

    :param store: the authoritative store to write to.
    :param catalog_db: the catalog to measure.
    :param max_distance_m: how far a box may sit from its own ego pose.
    :param created_by: who ran it; recorded on the batch.
    :return: a summary with the per-scene findings.
    """

    limit = require_float(max_distance_m, "max_distance_m", minimum=0.0)
    return _flag_scenes(
        store,
        catalog_db,
        _SCENE_GEOMETRY,
        {"max_distance_m": limit},
        {"limit": limit},
        kind=GEOMETRY_KIND,
        verdict="implausible_geometry",
        tool="t4e2e database audits geometry",
        created_by=created_by,
        # The worst offender, so a reader can tell "a metre over the line" from "on the far
        # side of the planet" without opening the detail.
        score=lambda row: float(row["worst_m"]),
        detail=lambda row: {
            "n_boxes": int(row["n_boxes"]),
            "n_implausible": int(row["n_implausible"]),
            "n_tracks": int(row["n_tracks"]),
            "worst_m": float(row["worst_m"]),
        },
    )


_SCENE_EXTENT = """
SELECT s.scene_dir            AS scene_dir,
       count(*)               AS n_boxes,
       count(CASE WHEN e.complete THEN 1 END) AS n_measured,
       sum(CASE WHEN e.worst > $hi OR e.least < $lo THEN 1 ELSE 0 END) AS n_implausible,
       max(e.worst)           AS largest_m,
       min(e.least)           AS smallest_m,
       count(DISTINCT CASE WHEN e.worst > $hi OR e.least < $lo THEN e.track_id END) AS n_tracks
FROM (
    SELECT b.scene_id, b.track_id,
           greatest(b.width, b.length, b.height) AS worst,
           least(b.width, b.length, b.height) AS least,
           -- greatest/least skip NULL: a box missing a side still flags on the sides it
           -- has, but only one with all three counts as measured for clearing a flag.
           b.width IS NOT NULL AND b.length IS NOT NULL AND b.height IS NOT NULL AS complete
    FROM agent_box b
) AS e
JOIN scene s ON s.scene_id = e.scene_id
GROUP BY s.scene_dir
"""


def audit_annotation_extent(
    store: Path,
    catalog_db: Path,
    *,
    max_extent_m: float = DEFAULT_MAX_EXTENT_M,
    min_extent_m: float = DEFAULT_MIN_EXTENT_M,
    created_by: Optional[str] = None,
) -> Dict[str, Any]:
    """Flag scenes with boxes no object could be that size.

    The second of two independent checks, and it exists because the first misses
    this entirely: a box of an impossible size can sit close to its ego.  A
    caller that wants clean boxes needs both predicates.

    The default bounds are clear of real road users on both sides: longer than
    any truck or bus, and thinner than any bicycle or pedestrian.

    Verdicts are recorded as :func:`audit_annotation_geometry` records them: a
    row per flagged scene, and ``clean`` only for a scene an earlier run flagged.

    :param store: the authoritative store to write to.
    :param catalog_db: the catalog to measure.
    :param max_extent_m: longest side a box may have.
    :param min_extent_m: shortest side a box may have.
    :param created_by: who ran it; recorded on the batch.
    :return: a summary with the per-scene findings.
    """

    hi = require_float(max_extent_m, "max_extent_m", minimum=0.0)
    lo = require_float(min_extent_m, "min_extent_m", minimum=0.0)
    return _flag_scenes(
        store,
        catalog_db,
        _SCENE_EXTENT,
        {"max_extent_m": hi, "min_extent_m": lo},
        {"hi": hi, "lo": lo},
        kind=EXTENT_KIND,
        verdict="implausible_extent",
        tool="t4e2e database audits extent",
        created_by=created_by,
        # The side that breached, not "the largest side": a scene flagged only for
        # sub-centimetre boxes would otherwise score like an ordinary car and sort as if it
        # were fine.
        score=lambda row: (
            float(row["largest_m"]) if float(row["largest_m"]) > hi else float(row["smallest_m"])
        ),
        detail=lambda row: {
            "n_boxes": int(row["n_boxes"]),
            "n_implausible": int(row["n_implausible"]),
            "n_tracks": int(row["n_tracks"]),
            "largest_m": float(row["largest_m"]),
            "smallest_m": float(row["smallest_m"]),
        },
    )


#: The scenes whose newest verdict of a kind (the ``verdict`` view's choice: latest
#: ``produced_at``, then latest batch) is a flag, not ``clean``. It restates the view
#: (`Catalog.attach_store`) because it runs inside the store writer's transaction; keep the two
#: in step.
_STILL_FLAGGED = """
SELECT scene_dir FROM (
    SELECT scene_dir, verdict, row_number() OVER (
        PARTITION BY scene_dir ORDER BY produced_at IS NULL, produced_at DESC, source_id DESC
    ) AS newest
    FROM scene_audit WHERE kind = ?
) WHERE newest = 1 AND verdict != 'clean'
"""


def _flag_scenes(
    store: Path,
    catalog_db: Path,
    query: str,
    thresholds: Dict[str, float],
    params: Dict[str, float],
    *,
    kind: str,
    verdict: str,
    tool: str,
    created_by: Optional[str],
    score: Callable[[Dict[str, Any]], float],
    detail: Callable[[Dict[str, Any]], Dict[str, Any]],
) -> Dict[str, Any]:
    """Run an audit `query` on the catalog and record its verdicts in the store; return a summary.

    `query` returns one row per scene with boxes, with `n_boxes`, `n_measured` and
    `n_implausible`; `params` are its parameters. The store gets one `kind` verdict per flagged
    scene, plus a `clean` one for each scene an earlier run flagged and this one passed with every
    box measured. All go in one batch that names the `tool`, the `thresholds` and how many boxes
    were checked. Each flagged row's verdict carries `score(row)`, and the `thresholds` with
    `detail(row)`.
    """
    from e2e_devkit.database.audits.connection import audits_writer
    from e2e_devkit.database.audits.write import add_scene_audits, new_source
    from e2e_devkit.database.catalog.query import open_catalog

    catalog = open_catalog(Path(catalog_db))
    try:
        # One row per scene with boxes: `n_measured` of its `n_boxes` the audit could measure.
        examined = catalog.rows(query, params)
        total = catalog.sql("SELECT count(*) FROM agent_box")[0][0]
    finally:
        catalog.close()

    findings = [row for row in examined if row["n_implausible"]]
    # Only a scene whose every box was measured can be cleared: one that lost a box's ego pose,
    # or was listed without readable boxes, may hold the box its earlier flag was about.
    checked = {row["scene_dir"] for row in examined if row["n_measured"] == row["n_boxes"]}
    produced_at = _now()
    flagged = {row["scene_dir"] for row in findings}
    with audits_writer(Path(store)) as conn:
        # A scene an earlier run flagged and this one checked and passed: its newest verdict
        # must say so, or a re-run (fixed boxes, a new threshold) could never clear it.
        cleared = sorted(
            scene_dir
            for (scene_dir,) in conn.execute(_STILL_FLAGGED, (kind,))
            if scene_dir in checked and scene_dir not in flagged
        )
        source_id = new_source(
            conn,
            tool=tool,
            created_by=created_by,
            raw={**thresholds, "catalog": str(catalog_db), "boxes_checked": total},
        )
        add_scene_audits(
            conn,
            source_id,
            [
                {
                    "scene_dir": row["scene_dir"],
                    "kind": kind,
                    "verdict": verdict,
                    "produced_at": produced_at,
                    "score": score(row),
                    # A mapping, not a string: add_scene_audits serialises it, and
                    # pre-encoding double-encodes.
                    "detail": {**thresholds, **detail(row)},
                }
                for row in findings
            ]
            + [
                {
                    "scene_dir": scene_dir,
                    "kind": kind,
                    "verdict": "clean",
                    "produced_at": produced_at,
                    "detail": dict(thresholds),
                }
                for scene_dir in cleared
            ],
        )
    return {
        "kind": kind,
        **thresholds,
        "boxes_checked": total,
        "boxes_flagged": sum(int(row["n_implausible"]) for row in findings),
        "scenes_flagged": len(findings),
        "scenes_cleared": len(cleared),
        "source_id": source_id,
        "scenes": findings,
    }
