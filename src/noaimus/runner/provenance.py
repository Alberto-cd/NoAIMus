"""What code made a result, for run logs and saved tournaments to record.

A result is reproduced with the code that made it: the commands and their
defaults change between versions. The record holds the package's version, the
git commit it was run from, whether that had changes not yet committed, and the
command line.
"""

import subprocess
import sys
from importlib import metadata
from pathlib import Path
from typing import Any

_SOURCE = Path(__file__).resolve().parent


def _git(*args: str) -> str | None:
    try:
        done = subprocess.run(
            ["git", *args],
            cwd=_SOURCE,
            capture_output=True,
            text=True,
            timeout=10,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout.strip() if done.returncode == 0 else None


def provenance() -> dict[str, Any]:
    """The version, commit and command line of the code running now; a field
    is None where it cannot be told, as outside a git checkout."""
    try:
        version: str | None = metadata.version("noaimus")
    except metadata.PackageNotFoundError:
        version = None
    commit = _git("rev-parse", "HEAD")
    changes = _git("status", "--porcelain", "--untracked-files=no")
    return {
        "version": version,
        "commit": commit,
        "uncommitted changes": None if changes is None else bool(changes),
        "command": [Path(sys.argv[0]).name, *sys.argv[1:]],
    }
