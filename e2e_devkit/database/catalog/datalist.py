"""Build T4 data lists using a published catalog and optional authored audits."""

from __future__ import annotations

import logging
from collections.abc import Callable, Iterable, Iterator
from functools import partial
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from e2e_devkit.common.artifact_io import file_sha256
from e2e_devkit.common.parallel import process_pool
from e2e_devkit.data.t4.datalists import AnchorDataList, load_data_list, record_filter_pass
from e2e_devkit.data.t4.stored import SensorRequest
from e2e_devkit.database.catalog.query import Catalog, open_catalog
from e2e_devkit.database.catalog.selection import (
    DataListBuildConfig,
    DataListBuildError,
    build_manifest,
    camera_requirements,
    camera_steps,
    initial_drop_counts,
    select_scene,
)

logger = logging.getLogger(__name__)


def _tag_filter(config: DataListBuildConfig) -> Optional[Dict[str, Sequence[str]]]:
    """The tag gates as ``Catalog.list_scenes`` reads them, or ``None`` when there are none."""
    if not (config.include_tags or config.exclude_tags):
        return None
    return {"include": list(config.include_tags), "exclude": list(config.exclude_tags)}


def _check_cameras(conn: Any, register: Sequence[str]) -> None:
    """Fail on a channel no scene of the catalog records, before the scan.

    Otherwise it would gate out every window and the build would end on "no windows survived".
    """
    if not register:
        return
    known = {row[0] for row in conn.sql("SELECT DISTINCT channel FROM scene_camera")}
    if unknown := [name for name in register if name not in known]:
        raise DataListBuildError(
            f"--camera-names {unknown}: no scene of the catalog records these channels "
            f"(it has {sorted(known)})"
        )


def _held_out(lists: Sequence[str | Path]) -> tuple[set[str], list[Dict[str, str]]]:
    """The scenes the ``--hold-out`` lists name, and ``{path, sha256}`` of each list."""
    scenes: set[str] = set()
    named = []
    for path in lists:
        scenes.update(load_data_list(path).scene_dirs)
        named.append(
            {
                "path": str(Path(path).resolve()),
                "sha256": file_sha256(path),
            }
        )
    return scenes, named


def _catalog_identities(conn: Any, where: Optional[str], params: Sequence[Any]) -> Dict[str, str]:
    """Return matched scenes' ingested content digests."""
    return {
        str(scene_dir): digest
        for scene_dir, digest in conn.trainable(
            where=where, params=params, columns="scene_dir, content_digest"
        )
    }


def _catalog_ingest(conn: Any) -> Dict[str, Any]:
    """Which ingest last wrote to this catalog, and which devkit ran it.

    A list built this way has to stay explainable once the catalog is gone --
    rebuilt, moved, or on a machine that never had it -- so the slot records the
    run rather than a way to look it up.  ``built_at`` says when the answer was
    current; this says which code produced it, which is the other half of
    reproducing a selection that later looks wrong.

    :param conn: an open catalog.
    :return: the slot fields naming the run, ``None`` where a catalog carries no
        ingest history to name.
    """
    # A Parquet catalog records this in its manifest, not in an ingest_run
    # table: it is published whole, so there is one build to name, not a history.
    provenance = conn.manifest.get("provenance") or {}
    if not provenance:
        return {"catalog_run_id": None, "catalog_devkit_commit": None}
    devkit = provenance.get("devkit") if isinstance(provenance, dict) else None
    return {
        # The published version name identifies a build.
        "catalog_run_id": conn.manifest.get("name"),
        "catalog_devkit_commit": devkit.get("commit") if isinstance(devkit, dict) else None,
    }


def _read_catalog(
    catalog: str | Path,
    where: str | None,
    store: str | Path | None,
    held: set[str],
    tag_filter: Optional[Dict[str, Sequence[str]]],
    register: Sequence[str],
) -> tuple[Catalog, list[tuple], Dict[str, str], Dict[str, Any], Dict[str, Any]]:
    """Read what a build needs from the catalog, then close it.

    :return: the closed catalog (its manifest and path stay readable), the scenes to read, the
        content digest of each matched scene, the catalog's summary and its ingest slot fields.
    """
    conn = open_catalog(Path(catalog))
    try:
        if conn.manifest.get("root") is None:
            raise DataListBuildError(
                f"{catalog} records no root, so nothing can say what its scene "
                "paths are relative to; rebuild it: t4e2e database catalog build --root ..."
            )
        if tag_filter and not conn.manifest.get("tags"):
            raise DataListBuildError("tag filters require a catalog built with --tags")
        _check_cameras(conn, register)
        if store is not None:
            conn.attach_store(Path(store))
        scenes_to_read = [
            item
            for item in conn.list_scenes(where=where, tag_filter=tag_filter)
            if item[0] not in held
        ]
        matched = {
            scene: identity
            for scene, identity in _catalog_identities(conn, where, ()).items()
            if scene not in held
        }
        meta = conn.summary()
        ingest = _catalog_ingest(conn)
        if not conn.manifest.get("dataset_index"):
            raise DataListBuildError("catalog has no Dataset index; rebuild the catalog")
    finally:
        conn.close()
    return conn, scenes_to_read, matched, meta, ingest


def build_catalog_data_list(
    catalog: str | Path,
    config: DataListBuildConfig,
    *,
    where: str | None = None,
    store: str | Path | None = None,
    hold_out: Sequence[str | Path] = (),
    workers: int = 1,
) -> AnchorDataList:
    """Select the windows of a catalog's scenes through the gates of ``config``.

    The scenes are those ``where`` picks, minus every scene a ``hold_out`` list names.
    """
    spec = config.temporal
    history_frames = config.history_frames
    future_frames = spec.future_span
    register, required = camera_requirements(config)
    held, held_lists = _held_out(hold_out)
    tag_filter = _tag_filter(config)

    conn, scenes_to_read, matched, meta, ingest = _read_catalog(
        catalog, where, store, held, tag_filter, register
    )
    root = conn.manifest["root"]
    dataset_index = conn.path / conn.manifest["dataset_index"]
    # The version read, not wherever the pointer leads once the scenes are read.
    read_version = conn.path

    sensors = SensorRequest(cameras=dict.fromkeys(register, camera_steps(config, history_frames)))
    dropped = initial_drop_counts()
    work = [
        (Path(root) / scene_dir, scene_dir, include, exclude)
        for scene_dir, include, exclude in scenes_to_read
    ]
    select = partial(
        _select,
        config=config,
        sensors=sensors,
        required=required,
        history_frames=history_frames,
        future_frames=future_frames,
    )

    rows, scene_errors = _gather(
        _selections(work, select, workers, config.max_scenes), config.max_scenes, dropped
    )
    # First-appearance order, which is the scene table's order and therefore the
    # order a scene-locality sampler derives its permutation from.  Never sorted.
    scenes = list(dict.fromkeys(scene for scene, _ in rows))
    logger.info("%d scenes, %d rows from %s", len(scenes), len(rows), catalog)
    manifest = build_manifest(
        config,
        camera_names=register,
        require_cameras=required,
        spec=spec,
        dropped=dropped,
        scene_errors=scene_errors,
        identities={scene: matched[scene] for scene in scenes},
    )
    manifest = record_filter_pass(
        manifest,
        "catalog",
        "t4-e2e-catalog",
        "catalog_query",
        {
            # Enough to run the same query again and know whether it would still
            # answer the same way.  ``built_at`` is the load-bearing one: the
            # catalog answers as of that instant, not as of now, so a list that
            # looks wrong is first checked against how old its source was.
            "catalog": str(read_version),
            "catalog_built_at": meta.get("built_at"),
            "catalog_schema_version": meta.get("schema_version"),
            # The audit store ``where`` may read verdicts from.
            "store": None if store is None else str(Path(store).resolve()),
            # The tag product version a tag gate read, when the catalog was built from one.
            "tags": conn.manifest.get("tags"),
            **ingest,
            # Verbatim, not normalised: it is the predicate a reader has to be
            # able to paste back into ``t4e2e database catalog scenes --where`` to see
            # what this list was drawn from.
            "where": where,
            # The lists whose scenes were dropped (a validation list, say).
            "hold_out": held_lists,
            # A source stage, not a narrowing one: there is no earlier row count
            # for it to have started from, so the row counts are what it
            # produced.  Its selectivity is in the scene counts, where the
            # predicate and the per-window gates do have a before and an after.
            "rows_before": len(rows),
            "rows_after": len(rows),
            "scenes_before": len(matched),
            "scenes_after": len(scenes),
            # The tag gate runs inside the query, per window, so it has no
            # before/after of its own here; this is what it was asked to do.
            "tag_filter": tag_filter,
        },
    )
    return AnchorDataList.from_dataset(dataset_index, rows, manifest=manifest)


def _selections(
    work: list[tuple], select: Callable[[tuple], tuple], workers: int, max_scenes: int | None
) -> Iterator[tuple[tuple, tuple]]:
    """Each scene's selection, in order. With ``max_scenes`` the scenes are read in
    batches, so a sampling build stops reading once it has its scenes."""
    if workers <= 1 or not work:
        yield from ((item, select(item)) for item in work)
        return
    batch = len(work) if max_scenes is None else 4 * workers
    with process_pool(workers) as pool:
        for start in range(0, len(work), batch):
            chunk = work[start : start + batch]
            yield from zip(chunk, pool.map(select, chunk, chunksize=4), strict=True)


def _gather(
    selections: Iterable[tuple[tuple, tuple]], max_scenes: int | None, dropped: dict[str, int]
) -> tuple[list[tuple], dict[str, str]]:
    """The rows and per-scene errors of the selections, stopping after ``max_scenes`` scenes with rows.

    Drop counts are added to ``dropped``.
    """
    rows: List[tuple] = []
    scene_errors: Dict[str, str] = {}
    kept = 0
    for (_, scene_dir, _, _), (scene_rows, error, counts) in selections:
        for key, value in counts.items():
            dropped[key] = dropped.get(key, 0) + value
        if error is not None:
            scene_errors[scene_dir] = error
        if not scene_rows:
            continue
        rows.extend(scene_rows)
        kept += 1
        if max_scenes is not None and kept >= max_scenes:
            break
    return rows, scene_errors


def _select(item: tuple, **kwargs: Any) -> tuple:
    """One scene of a catalog build, in a worker: its rows, its error, its drop counts."""
    scene_path, scene_dir, include, exclude = item
    counts = initial_drop_counts()
    rows, error = select_scene(
        scene_path,
        scene_dir,
        kwargs["config"],
        kwargs["sensors"],
        kwargs["required"],
        kwargs["history_frames"],
        kwargs["future_frames"],
        include_spans=include,
        exclude_spans=exclude,
        dropped=counts,
    )
    return rows, error, counts
