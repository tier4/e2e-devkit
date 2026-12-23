"""Optional dependencies: which extra of the distribution provides which import.

The map is read from the installed distribution's metadata, which setuptools writes from the
`[project.optional-dependencies]` of `pyproject.toml`, so the two cannot disagree. An extra's
packages are imported under their distribution's name, `-` as `_` (`pytorch-lightning` is
`pytorch_lightning`).
"""

from __future__ import annotations

import re
import shutil
from collections.abc import Iterable
from importlib import import_module, metadata
from types import ModuleType

DISTRIBUTION = "e2e-devkit"

_EXTRA_REQUIREMENT = re.compile(
    r"^([A-Za-z0-9][A-Za-z0-9._-]*).*;\s*extra\s*==\s*['\"]([^'\"]+)['\"]"
)


def extras_by_module(requirements: Iterable[str] | None = None) -> dict[str, str]:
    """`{module: extra}` for the requirements that sit behind an extra, `requirements` being the distribution's by default."""
    if requirements is None:
        requirements = metadata.requires(DISTRIBUTION) or []
    found = (_EXTRA_REQUIREMENT.match(text) for text in requirements)
    return {m[1].lower().replace("-", "_"): m[2] for m in found if m}


def require_binary(name: str, purpose: str) -> None:
    """Raise FileNotFoundError unless the executable `name` is on PATH.

    `purpose` says what needs it. A binary is a dependency no extra installs.
    """
    if shutil.which(name) is None:
        raise FileNotFoundError(f"{name} is not on PATH; {purpose}")


class MissingExtra(ModuleNotFoundError):
    """An extra's package is not installed; the message says which extra installs it."""


def require_extra(module: str) -> ModuleType:
    """Import `module`, a package some extra of `pyproject.toml` provides, naming the extra when it is not installed.

    This is the one way the devkit imports an optional package, at the import site, so a command and a library caller get the same message.
    """
    try:
        return import_module(module)
    except ModuleNotFoundError as error:
        root = module.split(".")[0]
        if (error.name or "").split(".")[
            0
        ] != root:  # a broken install of the package, not a missing extra
            raise
        extra = extras_by_module().get(root)
        if extra is None:  # a binding built outside this package, which no extra installs
            raise MissingExtra(
                f"{module} is not installed; no extra of the devkit provides it", name=error.name
            ) from error
        raise MissingExtra(
            f"{module} is not installed; it needs the {extra!r} extra: pip install '{DISTRIBUTION}[{extra}]'",
            name=error.name,
        ) from error
