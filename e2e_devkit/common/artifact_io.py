"""Reading and writing the files a run leaves behind.

One implementation of each operation:

* the writer creates its temporary exclusively under a name with its pid and a
  random part (no name to collide over) at the published mode, flushes and
  ``fsync``s before ``os.replace``, and removes the temporary if anything goes
  wrong;
* `read_mapping` and `read_csv_rows` are lenient by contract.  A dashboard renders what a
  run produced, and a run that died mid-write leaves a truncated file; refusing to render the
  rest of the report because one panel's input is unreadable would hide the fifteen panels
  that are fine.  A caller that needs strict behaviour validates its own inputs.  `read_config`
  is strict.  It reads what a person writes: a devkit artifact is read with `json`.
"""

from __future__ import annotations

import csv
import hashlib
import json
import os
import secrets
from collections import Counter
from contextlib import contextmanager, suppress
from datetime import date
from pathlib import Path, PurePath
from typing import IO, Any, Dict, Iterable, Iterator, List, Mapping, Optional, Sequence

import numpy as np
import yaml

from e2e_devkit.common.errors import DevkitError, refusing


def stamp(format: str, version: int) -> dict[str, Any]:
    """The `format` and `version` fields that every JSON artifact the devkit writes carries first.

    `check_stamp` reads them back.
    """
    return {"format": format, "version": version}


def check_stamp(record: Mapping[str, Any], format: str, version: int, *, what: str) -> None:
    """Raise a `DevkitError` unless the `record` of `what` is stamped with this `format` and `version`.

    An artifact of another version is rebuilt, never read.
    """
    found = (record.get("format"), record.get("version"))
    if found != (format, version):
        raise DevkitError(
            f"{what} is {found[0]!r} version {found[1]!r}, not {format!r} version {version}; rebuild it with this devkit"
        )


def file_sha256(path: str | Path) -> str:
    """Return a content digest without exposing the local file name or path."""

    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def directory_sha256(path: str | Path) -> str:
    """Return a content digest of every file under a directory.

    Each file enters with its path relative to the directory, in path order.
    """

    root = Path(path)
    digest = hashlib.sha256()
    for file in sorted(p for p in root.rglob("*") if p.is_file()):
        # Length-prefixed, so no path and digest run together into another's bytes.
        name = file.relative_to(root).as_posix().encode()
        digest.update(len(name).to_bytes(8, "big") + name + bytes.fromhex(file_sha256(file)))
    return digest.hexdigest()


def write_json_atomic(
    path: str | Path,
    value: Any,
    *,
    allow_nan: bool = True,
    sort_keys: bool = True,
    ensure_ascii: bool = True,
    indent: int | None = 2,
) -> Path:
    """Write JSON, pretty by default, so a reader never sees a half-written file.

    :param path: destination; parent directories are created.
    :param value: any JSON-serializable value.
    :param allow_nan: permit ``NaN``/``Infinity`` literals.  ``False`` for a
        payload where a non-finite number means a bug rather than a value, which
        is how the rollout artifacts treat it.
    :param sort_keys: emit keys in sorted order, so two runs of the same report
        diff cleanly.
    :param ensure_ascii: escape non-ASCII characters when ``True``.
    :param indent: the indentation; ``None`` writes one compact line with the C encoder, for the
        many small records of a run.
    :return: the written path.
    """
    destination = Path(path)
    text = json.dumps(
        value, indent=indent, sort_keys=sort_keys, allow_nan=allow_nan, ensure_ascii=ensure_ascii
    )
    with atomic_file(destination, mode="w", encoding="utf-8") as stream:
        stream.write(text + "\n")
    return destination


def write_bytes_atomic(path: str | Path, value: bytes, *, overwrite: bool = True) -> Path:
    """Write bytes atomically, flushing them before replacing the destination."""

    destination = Path(path)
    with atomic_file(destination, mode="wb", overwrite=overwrite) as stream:
        stream.write(value)
    return destination


def write_text_atomic(
    path: str | Path,
    value: str,
    *,
    encoding: str = "utf-8",
    newline: str | None = None,
) -> Path:
    """Write text atomically, flushing it before replacing the destination."""

    destination = Path(path)
    with atomic_file(destination, mode="w", encoding=encoding, newline=newline) as stream:
        stream.write(value)
    return destination


def write_npz_atomic(path: str | Path, arrays: Mapping[str, Any]) -> Path:
    """Write a compressed NumPy archive atomically."""

    destination = Path(path)
    with atomic_file(destination, mode="wb") as stream:
        np.savez_compressed(stream, **arrays)
    return destination


def write_csv_atomic(
    path: str | Path,
    header: Sequence[Any],
    rows: Iterable[Sequence[Any]],
) -> Path:
    """Write a CSV atomically, including its header and rows."""

    destination = Path(path)
    with atomic_file(destination, mode="w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(header)
        writer.writerows(rows)
    return destination


def published_mode(base: int = 0o664) -> int:
    """The mode a published file should carry, given this process's umask.

    :func:`tempfile.mkstemp` creates at 0600 and ``Path.replace`` keeps that,
    so a publish built on it hands out a file only its writer can read.  A
    catalog is opened ``immutable=1`` by every dataloader worker on shared
    storage, so a file published that way is chmod'ed to what an ordinary
    create would have produced.  The default is group-writable, for a dataset
    tree shared by a team.

    :param base: the mode before the umask is applied.
    :return: ``base`` with the process umask masked out.
    :raises DevkitError: when Linux's ``/proc/self/status`` cannot be read.
    """

    # Read from the kernel: `os.umask` only reads by setting, and while it is 0 a file another
    # thread creates is open to everyone.
    try:
        status = Path("/proc/self/status").read_bytes()
    except OSError as error:
        raise DevkitError(
            f"cannot read the umask from Linux's /proc/self/status: {error!r}"
        ) from error
    _, found, rest = status.partition(b"\nUmask:")
    if not found:
        raise DevkitError("/proc/self/status has no Umask line, which Linux writes since 4.7")
    return base & ~int(rest.split()[0], 8)


@contextmanager
def atomic_file(
    path: str | Path,
    *,
    mode: str,
    encoding: str | None = None,
    newline: str | None = None,
    overwrite: bool = True,
) -> Iterator[IO[Any]]:
    """Publish a completed temporary file, optionally requiring a new destination."""

    destination = Path(path)
    temporary = destination.with_name(f".{destination.name}.{os.getpid()}.{secrets.token_hex(8)}")
    flags = os.O_WRONLY | os.O_CREAT | os.O_EXCL
    try:
        descriptor = os.open(temporary, flags, 0o664)
    except FileNotFoundError:
        destination.parent.mkdir(parents=True, exist_ok=True)
        descriptor = os.open(temporary, flags, 0o664)
    stream: IO[Any] | None = None
    replaced = False
    try:
        try:
            if "b" in mode:
                stream = os.fdopen(descriptor, mode)
            else:
                stream = os.fdopen(
                    descriptor,
                    mode,
                    encoding=encoding or "utf-8",
                    newline=newline,
                )
            yield stream
            stream.flush()
            os.fsync(stream.fileno())
        finally:
            if stream is None:
                os.close(descriptor)
            else:
                stream.close()
        if overwrite:
            temporary.replace(destination)
            replaced = True
        else:
            destination.hardlink_to(temporary)
    finally:
        if not replaced:
            with suppress(FileNotFoundError):
                temporary.unlink()


def read_mapping(
    path: str | Path, *, default: Optional[Mapping[str, Any]] = None
) -> Mapping[str, Any]:
    """Read a JSON object, treating anything unreadable as absent.

    :param path: the file to read.
    :param default: what an unreadable or non-object file means; ``{}`` by
        default.
    :return: the parsed object, or ``default``.
    """
    fallback: Mapping[str, Any] = {} if default is None else default
    try:
        value = json.loads(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeError, json.JSONDecodeError):
        return fallback
    return value if isinstance(value, Mapping) else fallback


class _ConfigLoader(yaml.SafeLoader):
    """`yaml.SafeLoader` that refuses a mapping which gives a key twice."""

    def compose_mapping_node(self, anchor: str | None) -> yaml.MappingNode:
        # Checked as written, before a `<<` merge adds keys that the mapping's own may override.
        node = super().compose_mapping_node(anchor)
        seen = set()
        for key, _ in node.value:
            if isinstance(key, yaml.ScalarNode):
                if (key.tag, key.value) in seen:
                    line = key.start_mark.line + 1
                    raise DevkitError(f"key {key.value!r} is given twice (line {line})")
                seen.add((key.tag, key.value))
        return node


def _unique_object(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
    """The JSON object of `pairs`, refusing a key given twice."""
    value = dict(pairs)
    if len(value) != len(pairs):
        key = Counter(key for key, _ in pairs).most_common(1)[0][0]
        raise DevkitError(f"key {key!r} is given twice")
    return value


def read_config(path: str | Path) -> dict[str, Any]:
    """The object in the JSON (`.json`) or YAML (anything else) file `path`, read as UTF-8.

    :raises DevkitError: when the file cannot be read or parsed, gives a key twice, or does not hold an
        object.
    """
    with refusing(path):
        text = Path(path).read_text(encoding="utf-8")
        try:
            value = (
                json.loads(text, object_pairs_hook=_unique_object)
                if Path(path).suffix == ".json"
                else yaml.load(text, Loader=_ConfigLoader)
            )
        except DevkitError as error:
            raise DevkitError(f"{path}: {error}") from error
        except yaml.YAMLError as error:
            raise ValueError(str(error)) from error
        if not isinstance(value, dict):
            raise ValueError(f"{path} must hold an object")
    return value


def read_csv_rows(path: str | Path) -> List[Dict[str, str]]:
    """Read a CSV as dict rows, treating an unreadable file as no rows.

    :param path: the file to read.
    :return: one dict per row, keyed by the header.
    """
    try:
        with Path(path).open(newline="", encoding="utf-8") as stream:
            return list(csv.DictReader(stream))
    except (OSError, UnicodeError):
        return []


def portable_value(value: Any) -> Any:
    """Coerce anything into JSON data, tolerantly.

    For the records a run writes about itself -- worker results, simulation
    logs, completion reports -- where the value may be an array, a dataclass, a
    config node or an enum, and a record that omits a field is worse than a
    record that stringifies one.  Hence the ``str`` tail: this is provenance,
    not a contract a reader parses back into objects.

    Use :func:`json_value` where an unknown type is a bug rather than something
    to describe.

    :param value: any value.
    :return: JSON data.
    """
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    if isinstance(value, np.ndarray):
        return value.tolist()
    if isinstance(value, Mapping):
        return {str(key): portable_value(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [portable_value(item) for item in value]
    if hasattr(value, "tolist"):
        return portable_value(value.tolist())
    if hasattr(value, "as_dict"):
        return portable_value(value.as_dict())
    if hasattr(value, "__dict__"):
        return portable_value(vars(value))
    return str(value)


def json_value(value: Any, *, what: str, require_finite: bool = False) -> Any:
    """Coerce a value into JSON data, refusing anything unexpected.

    The counterpart to :func:`portable_value`: for a config record or a
    submission manifest, a type nobody planned for is a bug, and stringifying it
    would ship a document that looks complete and is not.

    :param value: the value to coerce.
    :param what: what to call the value in an error message, e.g.
        ``"configuration value"``; an item of a mapping adds its key, ``"….key"``.
    :param require_finite: reject ``NaN``/``Infinity``, which a submission must
        not carry even though a metric legitimately may.
    :return: JSON data.
    :raises TypeError: on a type this cannot represent.
    :raises ValueError: on a non-finite float when ``require_finite``.
    """
    if value is None or isinstance(value, (str, bool, int, float)):
        if require_finite and isinstance(value, float) and not np.isfinite(value):
            raise ValueError(f"{what} must not contain non-finite floats")
        return value
    if isinstance(value, Mapping):
        return {
            str(key): json_value(item, what=f"{what}.{key}", require_finite=require_finite)
            for key, item in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [json_value(item, what=what, require_finite=require_finite) for item in value]
    if hasattr(value, "tolist"):
        return json_value(value.tolist(), what=what, require_finite=require_finite)
    raise TypeError(f"{what} is not JSON serializable: {type(value).__name__}")


def fingerprint(value: Any) -> str:
    """The SHA-256 of `value` as canonical JSON, the same in every process.

    Paths and dates count as their text, NumPy and torch scalars and arrays as all their values.

    :raises TypeError: for any other value that JSON cannot hold, such as a set or an object, whose
        text differs between processes.
    """

    encoded = json.dumps(
        value,
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=True,
        default=_fingerprint_value,
    )
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _fingerprint_value(value: Any) -> Any:
    """What `fingerprint` hashes for a value that JSON cannot hold."""
    if isinstance(value, (PurePath, date)):
        return str(value)
    if hasattr(value, "tolist"):  # every element, where `str` abbreviates a large array
        return value.tolist()
    raise TypeError(f"cannot fingerprint a {type(value).__name__}")


__all__ = [
    "atomic_file",
    "check_stamp",
    "file_sha256",
    "fingerprint",
    "json_value",
    "portable_value",
    "published_mode",
    "read_csv_rows",
    "read_mapping",
    "stamp",
    "write_bytes_atomic",
    "write_csv_atomic",
    "write_json_atomic",
    "write_npz_atomic",
    "write_text_atomic",
]
