"""Where the devkit computes: the one rule behind every device setting."""

from __future__ import annotations

import os

import torch

from e2e_devkit.common.errors import DevkitError


def resolve_device(name: str | torch.device = "auto") -> torch.device:
    """The torch device `name` names, with a GPU always carrying its index.

    "auto" is this process's GPU when CUDA is available, else the CPU. "cuda" is this process's
    GPU. "cpu" and "cuda:N" are themselves.

    This process's GPU is `cuda:<LOCAL_RANK>` when a launcher set `LOCAL_RANK` to a visible GPU's
    index, else the calling thread's current CUDA device (the one the launcher bound, as with one
    visible GPU per process). Resolve on the thread that binds the device, and hand the result to
    other threads.

    :raises ValueError: for a name that is not a torch device, and for a GPU when CUDA is not
        available or this process sees no GPU of that index.
    """
    text = str(name)
    if text == "auto":
        if not torch.cuda.is_available():
            return torch.device("cpu")
        text = "cuda"
    try:
        device = torch.device(text)
    except RuntimeError as error:
        raise ValueError(f"{text!r} is not a torch device") from error
    if device.type != "cuda":
        return device
    if not torch.cuda.is_available():
        raise ValueError(f"device {text!r} needs CUDA, which is not available; use 'auto' or 'cpu'")
    if text != "cuda":
        count = torch.cuda.device_count()
        if device.index >= count:
            raise DevkitError(
                f"device {text!r} does not exist: this process sees {count} CUDA device(s)"
            )
        return device
    rank = os.environ.get("LOCAL_RANK", "")
    if rank.isdigit() and int(rank) < torch.cuda.device_count():
        return torch.device("cuda", int(rank))
    return torch.device("cuda", torch.cuda.current_device())
