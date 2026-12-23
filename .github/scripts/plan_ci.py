"""Only a known documentation-only PR may skip runtime checks."""

import os
import subprocess
from pathlib import Path, PurePosixPath


def needs_full_ci(paths, event):
    if event != "pull_request" or not paths:
        return True
    return any(
        path
        not in {
            "README.md",
            "AGENTS.md",
            "CLAUDE.md",
            "CONTRIBUTING.md",
            "SECURITY.md",
            "CHANGELOG.md",
            "CODE_OF_CONDUCT.md",
        }
        and not (
            path.startswith("docs/")
            and PurePosixPath(path).suffix.lower() in {".md", ".rst", ".png", ".jpg", ".svg"}
        )
        for path in paths
    )


if __name__ == "__main__":
    event = os.environ["GITHUB_EVENT_NAME"]
    paths = []
    if event == "pull_request":
        # A diff failure fails the plan, never silently reduces coverage.
        paths = (
            subprocess.check_output(
                [
                    "git",
                    "diff",
                    "--name-only",
                    "--no-renames",
                    "-z",
                    f"{os.environ['BASE_SHA']}...HEAD",
                ]
            )
            .decode()
            .split("\0")[:-1]
        )
    full = str(needs_full_ci(paths, event)).lower()
    print(f"full={full}; changed paths: {paths}")
    with Path(os.environ["GITHUB_OUTPUT"]).open("a") as output:
        output.write(f"full={full}\n")
