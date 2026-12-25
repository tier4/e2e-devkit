from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _package_version

try:
    #: Derived from git by setuptools-scm, so it names the code that is running:
    #: ``0.2.0`` on a tag, ``0.2.1.devN+g<commit>`` past one, with ``.d<date>`` when
    #: the working tree does not match its commit.
    __version__ = _package_version("e2e-devkit")
except PackageNotFoundError:  # pragma: no cover - source tree, never installed
    __version__ = "0+unknown"
