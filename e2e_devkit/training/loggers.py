"""Where a training run's pictures and scores go: the loggers the trainer carries.

Shared by every callback that reports to them, so an image and a score of one
validation land on the same step.
"""

from __future__ import annotations

import inspect
from collections.abc import Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import pytorch_lightning as pl


def media_logger(trainer: pl.Trainer) -> Any | None:
    """The first attached logger that takes images, by either route.

    ``log_image`` is a method of a Lightning *logger* (W&B's defines it), while
    TensorBoard's ``add_image`` is a method of its *experiment*. Both are probed,
    so a run with either sink gets its pictures shown.

    :param trainer: Lightning trainer.
    :return: the logger, or ``None`` when the run has no image sink at all.
    """
    loggers = getattr(trainer, "loggers", None) or [getattr(trainer, "logger", None)]
    for candidate in loggers:
        if candidate is None:
            continue
        if callable(getattr(candidate, "log_image", None)):
            return candidate
        if callable(getattr(getattr(candidate, "experiment", None), "add_image", None)):
            return candidate
    return None


def logging_step(trainer: pl.Trainer) -> int | None:
    """The step Lightning stamps this epoch's scalars with.

    Passed on so pictures and scores land on the same x-axis the ``val/*``
    scalars belong to; W&B otherwise records media with no step at all and the
    panels cannot be read against each other. Lightning uses
    ``_batches_that_stepped`` for its own scalars. It is private, so it is read
    defensively, with ``global_step`` as the fallback; ``global_step`` differs
    from it under gradient accumulation.

    :param trainer: Lightning trainer.
    :return: the step, or ``None`` when neither value is readable.
    """
    epoch_loop = getattr(getattr(trainer, "fit_loop", None), "epoch_loop", None)
    step = getattr(epoch_loop, "_batches_that_stepped", None)
    if not isinstance(step, int):
        step = getattr(trainer, "global_step", None)
    return int(step) if isinstance(step, int) else None


def send_images(
    trainer: pl.Trainer, logger: Any, key: str, panels: Sequence[tuple[str, str, Any]]
) -> None:
    """Hand one panel of images to whichever sink :func:`media_logger` found.

    :param trainer: Lightning trainer.
    :param logger: the logger to send through.
    :param key: stable media key, shared by every model line.
    :param panels: ``(name, caption, image)`` per picture. ``name`` must be
        stable across epochs -- it becomes the TensorBoard tag, and a caption
        carrying the per-epoch number would mint a new tag every epoch.
    """
    names = [name for name, _, _ in panels]
    captions = [caption for _, caption, _ in panels]
    images = [image for _, _, image in panels]

    log_image = getattr(logger, "log_image", None)
    if callable(log_image):
        arguments: dict[str, Any] = {"key": key, "images": images, "caption": captions}
        # ``step`` only where it is a declared parameter: Lightning's own
        # ``log_image`` takes it before ``**kwargs``, but a logger written as
        # ``(key, images, **kwargs)`` would read a per-image keyword and
        # reject anything that is not a list of ``len(images)``.
        try:
            takes_step = "step" in inspect.signature(log_image).parameters
        except (TypeError, ValueError):  # C callables and mocks have no signature
            takes_step = False
        step = logging_step(trainer) if takes_step else None
        if step is not None:
            arguments["step"] = step
        log_image(**arguments)
        return

    step = logging_step(trainer)
    for name, image in zip(names, images, strict=False):
        logger.experiment.add_image(f"{key}/{name}", image, global_step=step, dataformats="HWC")
