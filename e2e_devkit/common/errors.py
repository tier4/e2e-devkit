"""The devkit's one base class for its own refusals, and the ways to refuse a user's input.

A refusal is bad input, a stored artifact that cannot be read, or a request that cannot be served.
Commands print its message and exit 2. Every domain error derives from it; a bare `ValueError`
stays for a wrong argument.
"""

from __future__ import annotations

import inspect
from collections.abc import Callable, Mapping
from typing import Any, TypeVar

Built = TypeVar("Built")


class DevkitError(ValueError):
    """A refusal of the devkit's own: the command line prints its message, not a traceback, and exits with 2."""


class refusing:
    """A block that reads the user's input `what` (a file, a config block): an OSError or a ValueError raised by reading it becomes a one-line refusal that names it."""

    def __init__(self, what: object) -> None:
        self.what = what

    def __enter__(self) -> None:
        pass

    def __exit__(self, _kind: object, error: BaseException | None, _traceback: object) -> None:
        if isinstance(error, (OSError, ValueError)) and not isinstance(error, DevkitError):
            what, reason = str(self.what), " ".join(str(error).split())
            raise DevkitError(reason if what in reason else f"{what}: {reason}") from error


def check_arguments(target: Callable[..., Any], arguments: Mapping[str, Any], what: object) -> None:
    """Refuse the user's `arguments` when `target` does not take one of them, or needs another."""
    try:
        # A decorated callable is called through its wrapper, so the wrapper's signature counts.
        inspect.signature(target, follow_wrapped=False).bind(**arguments)
    except ValueError:  # a builtin that states no signature
        return
    except TypeError as error:
        raise DevkitError(f"{what}: {error}") from error


def from_settings(kind: Callable[..., Built], settings: Mapping[str, Any], what: object) -> Built:
    """`kind(**settings)` for the user's `settings`: a key or a value `kind` refuses is a refusal that names `what`."""
    check_arguments(kind, settings, what)
    with refusing(what):
        return kind(**settings)
