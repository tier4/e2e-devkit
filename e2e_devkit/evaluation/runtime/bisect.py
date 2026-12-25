"""Isolate the failing items of a batch by splitting it in halves and running each half again."""

from collections.abc import Callable, Sequence
from typing import TypeVar

T = TypeVar("T")


def split_on_failure(
    items: Sequence[T],
    run: Callable[[Sequence[T]], None],
    fail: Callable[[T, Exception], None],
) -> None:
    """Call ``run(items)``; when it raises, split ``items`` in halves and run each half again.

    The split recurses until a single item still raises; then ``fail(item, error)`` takes that item
    and its error. A failing item costs the others a few smaller runs. ``run`` must leave no effect
    from a call that raised.
    """
    try:
        run(items)
        return
    except Exception as error:
        if len(items) == 1:
            fail(items[0], error)
            return
    # Outside the handler: inside it, the error keeps the failed call's tensors alive.
    half = len(items) // 2
    split_on_failure(items[:half], run, fail)
    split_on_failure(items[half:], run, fail)
