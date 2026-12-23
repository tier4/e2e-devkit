"""Package structure: the packages form layers (a module imports from its own package or from packages below it), only maps reads Lanelet2 native objects, vendored files carry their provenance, and no package directory is empty.

The package's shape: vendored files carry their provenance, and no package directory is
empty."""

from __future__ import annotations

import ast
import re
from importlib.util import resolve_name
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]


PACKAGE = "e2e_devkit"


#: The layers, lowest first (AGENTS.md "Where code goes"). Each maps its top-level packages to
#: their entries, lowest first; a deeper package is its own entry when it has one, so ``data/t4``
#: and ``data`` (the modules directly in ``data/``) are ranked apart. A module imports from its own
#: entry, from a lower entry of its own top-level package, or from a lower layer; never sideways
#: into another package of its layer.
LAYERS = (
    {"": ("",)},
    {"vendor": ("vendor",), "geometry": ("geometry",), "common": ("common",)},
    {"maps": ("maps",)},
    {"data": ("data", "data/t4", "data/rosbag", "data/augmentation")},
    {
        "database": ("database/audits", "database/catalog", "database"),
        "viz": ("viz", "viz/render"),
        "drivers": ("drivers",),
    },
    {"sim": ("sim/proposals", "sim", "sim/batched")},
    {
        "evaluation": (
            "evaluation/base",
            "evaluation/object_kinds",
            "evaluation/defaults",
            "evaluation/contacts",
            "evaluation/evaluators/proposal_score",
            "evaluation/route_progress",
            "evaluation/evaluators",
            "evaluation/runtime",
            "evaluation/open_loop/datalist",
            "evaluation",
            "evaluation/closed_loop",
            "evaluation/runner",
            "evaluation/closed_loop/job",
            "evaluation/closed_loop/executed_scenes",
            "evaluation/open_loop",
        )
    },
    {"training": ("training",), "cli": ("cli",)},
)


#: Each entry's `(layer, top-level package, rank inside that package)`.
PLACE = {
    entry: (level, package, rank)
    for level, packages in enumerate(LAYERS)
    for package, entries in packages.items()
    for rank, entry in enumerate(entries)
}


def layer(module: str) -> str:
    """The `LAYERS` entry a dotted `e2e_devkit` module (or package) belongs to."""
    parts = module.split(".")[1:]
    if not parts:
        return ""  # the package root, `e2e_devkit` itself
    for name in ("/".join(parts[:3]), "/".join(parts[:2]), parts[0]):
        if name in PLACE:
            return name
    raise AssertionError(f"{module} is in no layer: add its package to LAYERS")


def allowed(source: str, target: str) -> bool:
    """Whether a module of the entry `source` may import from the entry `target`."""
    (source_level, source_package, source_rank) = PLACE[source]
    (target_level, target_package, target_rank) = PLACE[target]
    if source_package == target_package:
        return target_rank <= source_rank
    return target_level < source_level


def module_name(path: Path) -> str:
    """The dotted module (a package for an `__init__.py`) of the source file `path`."""
    parts = path.relative_to(ROOT).with_suffix("").parts
    return ".".join(parts[:-1] if parts[-1] == "__init__" else parts)


def imports(source: str, package: str) -> list[tuple[int, str]]:
    """`(line, name)` of every `e2e_devkit` import in `source`, a module of `package`, lazy ones
    included. `from a import b` imports `a.b`, which `layer` ranks by `a` when `b` is no package of
    `LAYERS`."""
    found = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.Import):
            names = [alias.name for alias in node.names]
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                base = resolve_name("." * node.level + base, package)
            names = [f"{base}.{alias.name}" for alias in node.names]
        else:
            continue
        found += [(node.lineno, name) for name in names if name.startswith(PACKAGE + ".")]
    return found


def imported(path: Path) -> list[tuple[int, str]]:
    """`imports` of the source file `path`."""
    module = module_name(path)
    package = module if path.name == "__init__.py" else module.rpartition(".")[0]
    return imports(path.read_text(encoding="utf-8"), package)


def test_a_module_belongs_to_its_deepest_listed_package():
    assert layer("e2e_devkit.data.t4.stored") == "data/t4"
    assert layer("e2e_devkit.data.annotations") == "data"
    assert layer("e2e_devkit.evaluation.runtime.construction") == "evaluation/runtime"
    assert layer("e2e_devkit.evaluation.latency") == "evaluation"
    assert layer("e2e_devkit.sim.batched") == "sim/batched"
    assert layer("e2e_devkit.cli") == "cli"
    assert layer("e2e_devkit") == ""


def test_an_unregistered_top_level_package_is_in_no_layer():
    with pytest.raises(AssertionError, match="review_probe.scene_rules is in no layer"):
        layer("e2e_devkit.review_probe.scene_rules")


@pytest.mark.parametrize(
    "statement, expected",
    [
        ("import e2e_devkit.evaluation.closed_loop.job", "evaluation/closed_loop/job"),
        ("from e2e_devkit.evaluation.closed_loop import job", "evaluation/closed_loop/job"),
        ("from e2e_devkit.evaluation import closed_loop", "evaluation/closed_loop"),
        ("from .. import closed_loop", "evaluation/closed_loop"),
        ("from ..closed_loop.job import PassRules", "evaluation/closed_loop/job"),
    ],
)
def test_an_import_ranks_by_the_package_it_reaches(statement, expected):
    ((_, name),) = imports(statement, "e2e_devkit.evaluation.open_loop")
    assert layer(name) == expected


def test_an_imported_name_ranks_by_its_module():
    ((_, name),) = imports(
        "from ...data.t4.constants import DEFAULT_CENTER_STRIDE",
        "e2e_devkit.evaluation.open_loop",
    )
    assert layer(name) == "data/t4"


def test_every_import_points_down_the_layers():
    violations = []
    for path in sorted((ROOT / PACKAGE).rglob("*.py")):
        source = layer(module_name(path))
        for line, module in imported(path):
            target = layer(module)
            if not allowed(source, target):
                violations.append(
                    f"{path.relative_to(ROOT)}:{line} ({source}) imports {module} ({target})"
                )
    assert not violations, "Imports point up or sideways:\n" + "\n".join(violations)


def test_packages_of_one_layer_do_not_import_each_other():
    assert allowed("sim", "drivers")
    assert not allowed("viz", "drivers") and not allowed("drivers", "viz/render")
    assert not allowed("common", "geometry") and not allowed("data", "data/t4")


NATIVE_READ = re.compile(
    r"laneletLayer|lineStringLayer|polygonLayer|areaLayer|regulatoryElementLayer|\.centerline"
    r"|polygon2d\(|polygon3d\(|leftBound|rightBound|\.attributes\[|regulatoryElements"
    r"|^\s*(from|import) lanelet2",
    re.MULTILINE,
)


def test_only_maps_reads_native_map_objects():
    offenders = []
    sources = sorted((ROOT / PACKAGE).rglob("*.py"))
    # A wrong root would find nothing and pass vacuously.
    assert sources, f"no package sources under {ROOT / PACKAGE}"
    for path in sources:
        relative = path.relative_to(ROOT / PACKAGE)
        if relative.parts[0] in {"maps", "vendor"}:
            continue
        for number, line in enumerate(path.read_text().splitlines(), 1):
            if NATIVE_READ.search(line):
                offenders.append(f"{relative}:{number}: {line.strip()}")
    assert not offenders, "native map reads outside maps/:\n" + "\n".join(offenders)


def test_no_devkit_original_code_hides_under_vendor() -> None:
    """VENDOR.md's own rule, as a check rather than a paragraph.

    It was broken once: ``vendor/nuplan/maps/t4_map_adapter.py`` was 635 lines
    of devkit-original code with no provenance header, and the 703 lines of
    abstract map interface underneath it existed only to support it. Nothing
    imported any of it. A missing header is the signal that something is not
    actually vendored.
    """
    import e2e_devkit

    vendor = Path(e2e_devkit.__file__).parent / "vendor"
    unheaded = [
        path.relative_to(vendor).as_posix()
        for path in sorted(vendor.rglob("*.py"))
        if path.name != "__init__.py" and "VENDORED" not in path.read_text(encoding="utf-8")[:800]
    ]
    assert not unheaded, (
        f"{unheaded} live under vendor/ with no provenance header: either they are "
        "vendored and need one, or they are devkit-original and belong outside vendor/"
    )


def test_the_package_ships_no_empty_directories() -> None:
    """A rename leaves the old tree behind, and git never says so.

    Git does not track directories, so ``dataset/``, ``evaluation/``,
    ``script/``, ``planning/`` and ``visualization/`` survived the rename to
    ``data/``, ``scoring/``, ``cli/`` and ``viz/`` as empty skeletons that no
    ``git status`` would ever show -- along with five more under ``common/``
    from the move to ``vendor/``. They read as real packages to anyone browsing
    the tree.
    """
    import e2e_devkit

    package = Path(e2e_devkit.__file__).parent
    empty = [
        directory.relative_to(package).as_posix()
        for directory in sorted(package.rglob("*"))
        if directory.is_dir()
        and directory.name != "__pycache__"
        and "__pycache__" not in directory.parts
        and not any(
            path.is_file() and "__pycache__" not in path.parts for path in directory.rglob("*")
        )
    ]
    assert not empty, f"empty directories left in the package: {empty}"
