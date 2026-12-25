"""What produced a file the devkit writes.

A data list or a score report records what it contains, but not which devkit wrote it. Without
the revision, the artifact cannot be rebuilt or compared. The stamp belongs to the writer, so
every writer calls this module, unconditionally.

Resolution never raises. Provenance is a record of a build, not a precondition for one: a devkit
installed from a wheel has no git repository to ask, and refusing to write the list the user asked
for because ``git`` is missing would trade a complete artifact for an empty one. What cannot be
resolved is recorded as ``None``.
"""

from __future__ import annotations

import logging
import os
import platform
import shlex
import subprocess
import sys
from datetime import datetime, timezone
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path
from typing import Any, Dict, Mapping, Optional, Sequence

from e2e_devkit.common.errors import DevkitError

#: Where the installed package sits.  ``parents[2]`` is the working tree root
#: for an editable install -- the layout is ``<root>/e2e_devkit/common/`` --
#: and for a wheel it is the site-packages directory, which is not a repository
#: and resolves to an unknown commit.  That difference is the point: an
#: editable install is a working tree someone can have dirty, a wheel is not.
_DEVKIT_ROOT = Path(__file__).resolve().parents[2]

#: Enough for a cold NFS stat, short enough that a wedged git cannot hang a
#: build behind it.  A long build must not fail to write because the provenance lookup blocked.
_GIT_TIMEOUT_SECONDS = 10.0


def _git(*arguments: str, repository: Path = _DEVKIT_ROOT) -> Optional[str]:
    """Run one read-only git command in the devkit tree.

    :param arguments: the git sub-command and its arguments.
    :param repository: the working tree to interrogate.
    :return: stripped stdout, or ``None`` if git is absent, slow, or the path
        is not a repository.
    """
    try:
        finished = subprocess.run(
            ["git", "-C", str(repository), *arguments],
            capture_output=True,
            text=True,
            timeout=_GIT_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    if finished.returncode != 0:
        return None
    return finished.stdout.strip()


def devkit_revision(repository: Path = _DEVKIT_ROOT) -> Dict[str, Any]:
    """Identify the devkit that is running.

    ``dirty`` is reported separately from the commit rather than folded into it
    as a ``+dirty`` suffix, because a consumer that wants to group artifacts by
    revision should not have to parse the suffix off first -- and a dirty tree
    is the case where the commit alone does not describe the code that ran.

    :param repository: the working tree to interrogate.
    :return: commit, branch, dirty flag, path and installed version; any field
        that cannot be resolved is ``None``.
    """
    # An archive of the devkit unpacked inside another repository answers git with THAT
    # repository's HEAD, which names the wrong code. Only a tree that is its own checkout
    # is asked; an archive states its commit in $T4E2E_DEVKIT_SHA, or has none.
    toplevel = _git("rev-parse", "--show-toplevel", repository=repository)
    own = toplevel is not None and Path(toplevel).resolve() == repository.resolve()
    commit = (
        _git("rev-parse", "HEAD", repository=repository)
        if own
        else os.environ.get("T4E2E_DEVKIT_SHA", "").strip() or None
    )
    status = _git("status", "--porcelain", repository=repository) if own else None
    try:
        installed: Optional[str] = package_version("e2e-devkit")
    except PackageNotFoundError:
        installed = None
    return {
        "commit": commit,
        "branch": _git("rev-parse", "--abbrev-ref", "HEAD", repository=repository) if own else None,
        # None, not False, when there is no repository to be clean or dirty in:
        # a wheel install is not an undirty working tree, it is not a working
        # tree.  False would claim the code matches its commit, and there is no
        # commit to match.
        "dirty": None if commit is None or status is None else bool(status),
        "path": str(repository),
        "version": installed,
    }


def devkit_stamp(revision: Optional[Mapping[str, Any]] = None) -> Dict[str, Any]:
    """The `commit`, `dirty` flag and `version` of `revision`, which every record of a run carries.

    `revision` defaults to this checkout's `devkit_revision()`. `build_provenance` embeds the whole
    revision.
    """
    revision = devkit_revision() if revision is None else revision
    return {key: revision.get(key) for key in ("commit", "dirty", "version")}


logger = logging.getLogger(__name__)


#: Set to ``1`` to write a durable artifact from a dirty working tree anyway.
#: The record still says ``dirty: true`` -- this waives the refusal, not the
#: fact.
ALLOW_DIRTY_ENV = "T4E2E_ALLOW_DIRTY"


def refuse_dirty_tree(record: Dict[str, Any], *, artifact: str) -> None:
    """Refuse to write a durable artifact from a working tree with edits.

    A commit hash is the whole point of stamping provenance, and a dirty tree is
    the one case where it does not describe the code that ran.

    :param record: as returned by :func:`build_provenance`.
    :param artifact: what is about to be written, for the message.
    :raises DevkitError: when the tree is dirty and the waiver is not set.
    """

    devkit = record.get("devkit") or {}
    if not devkit.get("dirty"):
        return
    if os.environ.get(ALLOW_DIRTY_ENV) == "1":
        logger.warning(
            "writing %s from a dirty working tree (%s=1); commit %s does not "
            "describe the code that built it",
            artifact,
            ALLOW_DIRTY_ENV,
            devkit.get("commit"),
        )
        return
    raise DevkitError(
        f"refusing to write {artifact} from a dirty working tree: commit "
        f"{devkit.get('commit')} would be stamped into it, and it does not "
        "describe the code that is running. Commit or stash first -- an "
        "artifact nobody can rebuild is worse than one built a minute later. "
        f"To override anyway, set {ALLOW_DIRTY_ENV}=1."
    )


def build_provenance(
    *, tool: str, argv: Optional[Sequence[str]] = None, **extra: Any
) -> Dict[str, Any]:
    """Describe this run, for embedding in whatever it writes.

    :param tool: what is writing, e.g. ``"t4e2e datalist"``.
    :param argv: the argument vector; :data:`sys.argv` by default.  Pass an
        explicit vector when the caller is a library rather than a CLI.
    :param extra: further fields to record verbatim.
    :return: a JSON-serialisable record.
    """
    vector = list(sys.argv if argv is None else argv)
    return {
        "tool": tool,
        "devkit": devkit_revision(),
        # UTC with an explicit offset.  Two lists built on two machines in two
        # timezones have to be orderable against each other, and a bare local
        # timestamp is not.
        "written_at": datetime.now(timezone.utc).isoformat(),
        "python": platform.python_version(),
        "command": shlex.join(vector) if vector else None,
        **extra,
    }


def format_provenance(record: Dict[str, Any]) -> str:
    """Render a provenance record as the header of a build log.

    :param record: as returned by :func:`build_provenance`.
    :return: a multi-line block, one aligned ``key : value`` per line.
    """
    devkit = record.get("devkit") or {}
    commit = devkit.get("commit") or "unknown"
    if devkit.get("dirty"):
        commit = f"{commit} +dirty"
    lines = [
        ("tool", record.get("tool")),
        ("devkit commit", commit),
        ("devkit branch", devkit.get("branch") or "unknown"),
        ("devkit path", devkit.get("path")),
        ("devkit version", devkit.get("version") or "unknown"),
        ("written at", record.get("written_at")),
        ("python", record.get("python")),
    ]
    rendered = [f"{key:<14} : {value}" for key, value in lines if value is not None]
    command = record.get("command")
    if command:
        rendered.extend(["", "command:", f"  {command}"])
    return "\n".join(rendered)
