"""Print the pyproject extras this environment already has installed.

``uv sync`` is exact: an extra that is not named on the command line is
uninstalled. Re-syncing a deployed checkout with only ``--extra dev`` therefore
removes the embedding backend, and the next daemon start comes up without
semantic search. ``scripts/update_deployed.ps1`` asks this script which extras
are present *before* it syncs, and passes them all back to ``uv sync``.

An extra counts as installed only when every package it names is installed.
Standard library only, so it still runs in a half-synced environment.

Usage: python scripts/installed_extras.py            # one extra per line
"""

import re
import sys
import tomllib
from importlib.metadata import distributions
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]*")


def _normalise(name: str) -> str:
    """PEP 503 normalised package name."""
    return re.sub(r"[-_.]+", "-", name).lower()


def _environment_packages() -> set[str]:
    # .get: a dist-info left behind by an interrupted sync can have no Name.
    names = (dist.metadata.get("Name") for dist in distributions())
    return {name for name in names if name}


def installed_extras(pyproject: Path, installed: set[str] | None = None) -> list[str]:
    """Return the extras of ``pyproject`` whose packages are all installed.

    ``installed`` is the set of installed package names; it defaults to the
    running interpreter's environment.
    """
    if installed is None:
        installed = _environment_packages()
    present = {_normalise(name) for name in installed}
    with pyproject.open("rb") as handle:
        project = tomllib.load(handle).get("project", {})
    found = []
    for extra, requirements in project.get("optional-dependencies", {}).items():
        names = [_NAME.match(requirement.strip()) for requirement in requirements]
        if names and all(
            match and _normalise(match.group()) in present for match in names
        ):
            found.append(extra)
    return found


if __name__ == "__main__":
    for name in installed_extras(_REPO_ROOT / "pyproject.toml"):
        print(name)
    sys.exit(0)
