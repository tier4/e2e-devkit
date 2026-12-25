"""What the Markdown docs say about the code exists: imports, dotted names, commands, links and the layer table."""

from __future__ import annotations

import argparse
import ast
import re
import subprocess
import sys
from pathlib import Path

from e2e_devkit.cli import COMMANDS, build_parser
from tests.test_import_boundaries import PLACE

ROOT = Path(__file__).resolve().parents[1]
IMPORT = re.compile(r"from (e2e_devkit[\w.]*) import ([\w, ]+)")
DOTTED = re.compile(r"(?<![\w./-])(e2e_devkit(?:\.[A-Za-z_]\w*)+)")
COMMAND = re.compile(r"\bt4e2e ((?:-[vq] )*)([a-z][a-z0-9-]*)(?: ([a-z][a-z0-9-]*))?")
LINK = re.compile(r"\]\(([^)#\s]+)(?:#([^)\s]*))?\)")


def defined(module: str) -> set[str] | None:
    """The top-level names and submodules of `module`, None when it is not in the package."""
    path = ROOT.joinpath(*module.split("."))
    source = path / "__init__.py" if path.is_dir() else path.with_suffix(".py")
    if not source.is_file():
        return None
    names = (
        {c.stem for c in path.iterdir() if c.suffix == ".py" or (c / "__init__.py").is_file()}
        if path.is_dir()
        else set()
    )
    for node in ast.parse(source.read_text(encoding="utf-8")).body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            names.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            names.update(target.id for target in targets if isinstance(target, ast.Name))
        elif isinstance(node, (ast.Import, ast.ImportFrom)):
            names.update((alias.asname or alias.name).split(".")[0] for alias in node.names)
    return names


def test_the_docs_are_the_markdown_files_git_tracks(tmp_path, monkeypatch):
    """A local build copies the package READMEs, whose relative links then point nowhere."""
    for name in ("README.md", "build/lib/README.md"):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text("")
    subprocess.run(["git", "init", "-q"], cwd=tmp_path, check=True)
    subprocess.run(["git", "add", "README.md"], cwd=tmp_path, check=True)
    monkeypatch.setattr(sys.modules[__name__], "ROOT", tmp_path)
    assert docs() == [tmp_path / "README.md"]


def test_the_docs_import_only_what_exists():
    missing = []
    for doc in docs():
        for number, line in enumerate(doc.read_text(encoding="utf-8").splitlines(), 1):
            for match in IMPORT.finditer(line):
                names = defined(match.group(1))
                wanted = {name.strip() for name in match.group(2).split(",") if name.strip()}
                if names is None or wanted - names:
                    missing.append(f"{doc.relative_to(ROOT)}:{number}: {match.group(0)}")
    assert not missing, "Docs import names that do not exist:\n" + "\n".join(missing)


def docs() -> list[Path]:
    """The Markdown files git tracks, so that no local `build/` or environment is read."""
    listed = subprocess.check_output(["git", "ls-files", "-z", "*.md"], cwd=ROOT, text=True)
    return [ROOT / path for path in listed.split("\0") if path]


def test_the_docs_name_only_dotted_paths_that_exist():
    """`e2e_devkit.a.b.Name`: the module `a.b` exists and, for a trailing name, defines it."""
    missing = []
    for doc in docs():
        for number, line in enumerate(doc.read_text(encoding="utf-8").splitlines(), 1):
            for match in DOTTED.finditer(line):
                parts = match.group(1).split(".")
                found = defined(".".join(parts))
                if found is None:
                    found = defined(".".join(parts[:-1]))
                    ok = found is not None and parts[-1] in found
                else:
                    ok = True
                if not ok:
                    missing.append(f"{doc.relative_to(ROOT)}:{number}: {match.group(1)}")
    assert not missing, "Docs name code that does not exist:\n" + "\n".join(missing)


def subcommands(parser: argparse.ArgumentParser) -> dict[str, argparse.ArgumentParser]:
    """The subcommands `parser` dispatches to, by name; none for a leaf command."""
    actions = [a for a in parser._actions if isinstance(a, argparse._SubParsersAction)]
    return dict(actions[0].choices) if actions else {}


def test_the_docs_name_only_commands_that_exist():
    commands = subcommands(build_parser())
    missing = []
    for doc in docs():
        for number, line in enumerate(doc.read_text(encoding="utf-8").splitlines(), 1):
            for match in COMMAND.finditer(line):
                command, sub = match.group(2), match.group(3)
                if command not in COMMANDS:
                    missing.append(f"{doc.relative_to(ROOT)}:{number}: t4e2e {command}")
                elif (subs := subcommands(commands[command])) and sub not in subs:
                    missing.append(f"{doc.relative_to(ROOT)}:{number}: t4e2e {command} {sub}")
    assert not missing, "Docs name commands that do not exist:\n" + "\n".join(missing)


def _anchors(doc: Path) -> set[str]:
    """The GitHub heading anchors of a Markdown file."""
    found = set()
    for line in doc.read_text(encoding="utf-8").splitlines():
        if line.startswith("#"):
            text = line.lstrip("#").strip().lower().replace("`", "")
            found.add(re.sub(r"\s", "-", re.sub(r"[^\w\s-]", "", text)))
    return found


def test_the_docs_link_only_to_files_and_headings_that_exist():
    missing = []
    for doc in docs():
        for number, line in enumerate(doc.read_text(encoding="utf-8").splitlines(), 1):
            for match in LINK.finditer(line):
                target, anchor = match.groups()
                if "://" in target or target.startswith("mailto:"):
                    continue
                path = (doc.parent / target).resolve()
                if not path.exists() or (
                    anchor and path.suffix == ".md" and anchor not in _anchors(path)
                ):
                    missing.append(f"{doc.relative_to(ROOT)}:{number}: {target}#{anchor or ''}")
    assert not missing, "Docs link to files or headings that do not exist:\n" + "\n".join(missing)


def test_the_architecture_doc_lists_every_layer():
    text = (ROOT / "docs" / "architecture" / "README.md").read_text(encoding="utf-8")
    rows = {
        row.split("|")[1].strip().strip("`") for row in text.splitlines() if row.startswith("| `")
    }
    assert not {entry for entry in PLACE if entry} - rows
