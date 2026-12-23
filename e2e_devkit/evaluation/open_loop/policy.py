"""Caller-supplied evaluation and reporting choices for one sample."""

from dataclasses import dataclass

from e2e_devkit.common.validation import require_string_tuple, require_text


@dataclass(frozen=True)
class CaseOptions:
    """Return value of a configured policy callable receiving SceneMetadata.

    ``evaluators=None`` selects all configured evaluators. ``output_name`` is
    a display prefix; the writer adds the anchor timestamp and checks collisions.
    The report's groups come from the configuration's ``tag_groups`` and the span a
    sample is judged over from its ``span_policy``: one hook each.
    """

    evaluators: tuple[str, ...] | None = None
    output_name: str | None = None

    def __post_init__(self) -> None:
        if self.evaluators is not None:
            if isinstance(self.evaluators, str):  # type: ignore[unreachable]  # config input
                raise ValueError("evaluators must be a list of strings")
            evaluators = require_string_tuple(self.evaluators, "evaluators")
            if not evaluators:
                raise ValueError("evaluators must be nonempty or None")
            object.__setattr__(self, "evaluators", tuple(dict.fromkeys(evaluators)))
        if self.output_name is not None:
            require_text(self.output_name, "output_name")
