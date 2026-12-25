"""What produced a set of scores: each evaluator's resolved configuration and the devkit."""

import inspect
from collections.abc import Mapping
from dataclasses import asdict, is_dataclass
from typing import Any

from e2e_devkit.common.artifact_io import fingerprint, json_value
from e2e_devkit.common.errors import check_arguments
from e2e_devkit.common.launch import EXECUTION_SETTINGS
from e2e_devkit.common.provenance import devkit_stamp
from e2e_devkit.evaluation.evaluators.builders import (
    BUILTINS,
    build_evaluators,
    evaluator_class,
)


def resolved_settings(settings: Mapping[str, Any]) -> dict[str, Any]:
    """The settings of one evaluator with every default written out, without ``type`` and
    the execution settings. A missing or unknown ``type`` and an unknown setting are refused,
    as building the evaluator would.

    An evaluator that takes named settings is read from its signature. One that takes a
    config object or free keywords resolves its defaults itself, so it is built (on the
    CPU) and read back: ``config`` when it keeps one, else ``parameters`` and
    ``map_range_m`` (the behavior evaluators).
    """
    settings = {key: value for key, value in settings.items() if key not in EXECUTION_SETTINGS}
    kind = settings.pop("type", None)
    if kind not in BUILTINS:
        raise ValueError(f"evaluator type {kind!r} is missing or not one of the built-in types")
    cls = evaluator_class(kind)
    parameters = inspect.signature(cls).parameters.values()
    if not any(p.kind is p.VAR_KEYWORD or p.name == "config" for p in parameters):
        check_arguments(cls, settings, kind)
        bound = inspect.signature(cls).bind(**settings)
        bound.apply_defaults()
        resolved = dict(bound.arguments)
    else:
        built: Any = build_evaluators({kind: {"type": kind, **settings}})[kind]
        config = getattr(built, "config", None)
        if is_dataclass(config):
            resolved = asdict(config)  # type: ignore[arg-type]
        else:
            resolved = dict(built.parameters)
            if getattr(built, "map_range_m", None) is not None:
                resolved["map_range_m"] = built.map_range_m
    return {
        key: asdict(value) if is_dataclass(value) and not isinstance(value, type) else value
        for key, value in sorted(resolved.items())
        if key not in EXECUTION_SETTINGS
    }


def digest_form(value: Any) -> Any:
    """``value`` as its fingerprint reads it: a float with a whole value as that int, in nested
    dicts, lists and tuples. YAML reads ``8`` as an int and ``8.0`` as a float, and both are one
    setting; ints stay exact (``2**53`` and ``2**53 + 1`` differ), and the settings a report shows
    keep their own types."""
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, dict):
        return {key: digest_form(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [digest_form(item) for item in value]
    return value


def scoring_identity(
    evaluators: Mapping[str, Mapping[str, Any]], *, devkit: Mapping[str, Any] | None = None
) -> dict[str, Any]:
    """The identity of a scoring configuration, ``evaluators`` being ``{name: settings}``.

    ``identity["evaluators"][name]`` holds the evaluator's type, its resolved settings and the
    fingerprint of the two, which reads ``8`` and ``8.0`` as one setting (:func:`digest_form`).
    The top-level ``fingerprint`` covers every evaluator and the devkit's commit, version and dirty
    flag, so two runs with equal fingerprints were scored by the same code under the same
    configuration. A dirty or unknown working tree is part of the identity; it does not describe
    the code that ran.
    """
    devkit = devkit_stamp(devkit)
    named = {}
    for name, settings in sorted(evaluators.items()):
        entry = {
            "type": settings.get("type"),
            "settings": json_value(
                resolved_settings(settings), what=f"evaluators.{name}", require_finite=False
            ),
        }
        named[name] = {**entry, "fingerprint": fingerprint(digest_form(entry))}
    identity = {"evaluators": named, "devkit": devkit}
    return {**identity, "fingerprint": fingerprint(digest_form(identity))}
