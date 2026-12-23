"""Publishing a catalog, and resolving one to read.

A catalog is a directory of Parquet files, and it is replaced whole.  That
cannot be done with a directory rename: ``rename(2)`` refuses a non-empty
target, so "build beside it and rename over it" is two operations with a window
in between where no catalog exists at all.

So the artifact is versioned and the name is a pointer.  ``catalog`` is a
symlink to ``catalog.<timestamp>/``, and publishing swaps the symlink -- one
``rename`` of the link itself, which is atomic, including on NFS.

A reader resolves the link **once**, at open, and works from the resolved path.
That matters more than it looks: DuckDB expands a glob when it binds a query
and opens the files lazily, per thread, so a publish landing between the bind
and the read would mix rows from two builds with nothing to indicate it.

Old versions are kept, not deleted, because a reader on another NFS client that
is holding a Parquet file open gets ``ESTALE`` if the server inode goes away
under it.  Retention is therefore a real operational duty -- see
:func:`prune` -- and the default is generous on purpose.
"""

from __future__ import annotations

import re
import shutil
import time
from collections.abc import Iterator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

from e2e_devkit.common.artifact_io import (
    check_stamp,
    published_mode,
    read_mapping,
    stamp,
    write_json_atomic,
)

__all__ = [
    "DEFAULT_KEEP",
    "DEFAULT_RETENTION_DAYS",
    "MANIFEST_NAME",
    "prune",
    "publish",
    "resolve",
    "version_dirs",
]

#: The manifest every version carries, naming itself.
MANIFEST_NAME = "_manifest.json"
MANIFEST_FORMAT = "t4-e2e-scene-index"

#: How long a superseded version is kept. Longer than any training run, because
#: a run holding an old file open is exactly who this protects.
DEFAULT_RETENTION_DAYS = 14
DEFAULT_KEEP = 2


def _stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def version_dirs(link: Path) -> list[Path]:
    """Return published snapshots of this index in timestamp order."""
    prefix = f"{link.name}."
    versions: list[tuple[str, int, Path]] = []
    if not link.parent.is_dir():
        return []
    for path in link.parent.iterdir():
        if not path.name.startswith(prefix) or path.is_symlink() or not path.is_dir():
            continue
        suffix = re.fullmatch(r"([0-9]{8}T[0-9]{6}Z)(?:-([1-9][0-9]*))?", path.name[len(prefix) :])
        if suffix is None:
            continue
        manifest = path / MANIFEST_NAME
        if manifest.is_symlink() or not manifest.is_file():
            continue
        payload = read_mapping(manifest)
        if payload.get("format") == MANIFEST_FORMAT and payload.get("name") == path.name:
            moment, number = suffix.groups()
            versions.append((moment, int(number or 0), path))
    return [path for _, _, path in sorted(versions)]


@contextmanager
def _index_lock(link: Path) -> Iterator[None]:
    """Serialize publication and pruning for the same index pointer."""
    import fcntl

    # Reuse the same inode across callers, including processes already waiting.
    with link.with_name(f".{link.name}.lock").open("ab") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX)
        yield


def resolve(link: Path) -> Path:
    """Resolve a catalog pointer to the version to read, once.

    :param link: the ``catalog`` symlink, or a version directory itself.
    :return: the directory holding the Parquet files.
    :raises FileNotFoundError: if neither exists.
    """

    if link.is_symlink() or (link.is_dir() and (link / MANIFEST_NAME).is_file()):
        resolved = link.resolve()
        if (resolved / MANIFEST_NAME).is_file():
            return resolved
    raise FileNotFoundError(
        f"no catalog at {link}. Build one with "
        f"t4e2e database catalog build --root ROOT --output-dir {link}"
    )


def publish(staged: Path, link: Path, manifest: dict) -> Path:
    """Make ``staged`` the catalog ``link`` points at, atomically.

    :param staged: the finished directory of Parquet files.
    :param link: where the pointer should live.
    :param manifest: written into the version as :data:`MANIFEST_NAME`.
    :return: the published version directory.
    """

    from e2e_devkit.database.catalog.schema import SCHEMA_VERSION

    link.parent.mkdir(parents=True, exist_ok=True)
    with _index_lock(link):
        if link.exists() and not link.is_symlink():
            raise FileExistsError(f"catalog pointer would overwrite {link}")

        moment = _stamp()
        version = link.parent / f"{link.name}.{moment}"
        suffix = 1
        while version.exists() or version.is_symlink():
            version = link.parent / f"{link.name}.{moment}-{suffix}"
            suffix += 1

        # Finish the manifest and permissions before exposing the version.
        payload = {**manifest, **stamp(MANIFEST_FORMAT, SCHEMA_VERSION), "name": version.name}
        write_json_atomic(staged / MANIFEST_NAME, payload, sort_keys=False)
        staged.chmod(published_mode(0o775))
        for path in staged.rglob("*"):
            if path.is_file():
                path.chmod(published_mode())
        staged.replace(version)

        temporary = link.with_name(f".{link.name}.{uuid4().hex}.tmp")
        temporary.symlink_to(version.name)
        try:
            temporary.rename(link)
        finally:
            temporary.unlink(missing_ok=True)
        return version


def prune(
    link: Path, *, keep_days: float = DEFAULT_RETENTION_DAYS, keep: int = DEFAULT_KEEP
) -> list[Path]:
    """Remove superseded versions.

    Three guards, and a version must clear ALL of them to go: it is not the one
    in use, it is not among the ``keep`` newest, and it is older than
    ``keep_days``.  ``keep`` and ``keep_days`` are independent -- neither
    overrides the other -- so pruning versions built today takes
    ``keep_days=0``; asking with ``keep`` alone reports nothing removed and is
    easy to read as "there was nothing to remove".

    A reader on another client holding one of these open gets ``ESTALE`` when it
    goes, so this is the one job here that can break a run that was working --
    which is why it is a command someone runs, not something a build does.

    :param link: the catalog pointer.
    :param keep_days: keep anything modified within this many days; ``0`` makes
        age no criterion at all.
    :param keep: never remove the ``keep`` newest versions.
    :return: the directories removed.
    """

    if not link.parent.is_dir():
        return []
    with _index_lock(link):
        current = resolve(link) if link.exists() else None
        versions = version_dirs(link)
        cutoff = time.time() - keep_days * 86400
        removed = []
        for version in versions[:-keep] if keep else versions:
            if version.resolve() == current or version.stat().st_mtime > cutoff:
                continue
            shutil.rmtree(version)
            removed.append(version)
    return removed


def read_manifest(version: Path) -> dict:
    """Read and validate the manifest in a resolved catalog."""
    from e2e_devkit.database.catalog.schema import SCHEMA_VERSION

    manifest = dict(read_mapping(version / MANIFEST_NAME))
    check_stamp(manifest, MANIFEST_FORMAT, SCHEMA_VERSION, what=f"catalog {version}")
    return manifest
