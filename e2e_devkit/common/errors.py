"""The devkit's one base class for its own refusals.

A refusal is bad input, a stored artifact that cannot be read, or a request that cannot be served.
Commands print its message and exit 2. Every domain error derives from it; a bare `ValueError`
stays for a wrong argument.
"""


class DevkitError(ValueError):
    """A refusal of the devkit's own: the command line prints its message, not a traceback, and exits with 2."""
