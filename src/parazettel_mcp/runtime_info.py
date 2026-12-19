"""What this process is running: package version aside, the SDK and the commit.

The daemon and the MCP facades run editable from the checkout, so the deployed
code can change (a pull) or fall behind (a stale checkout, a half-finished
``uv sync``) while the package version stays the same. ``RUNTIME_INFO`` is
captured once at import, so a long-lived daemon keeps reporting the commit it
*started* on even after the checkout moves; comparing it with the checkout's
current commit shows a daemon that needs a restart.

The commit is read from the ``.git`` files directly. The daemon runs under
``pythonw`` on Windows, where spawning ``git`` would flash a console window.
"""

import platform
import re
from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as package_version
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[2]
_SHA = re.compile(r"[0-9a-f]{40}([0-9a-f]{24})?")


def read_git_commit(repo_root: Path) -> str | None:
    """Return the full hash ``repo_root`` has checked out, or None.

    Handles a normal checkout, a linked worktree (``.git`` is a file), packed
    refs and a detached HEAD. Any other layout, or no checkout at all (an
    installed wheel), is None.
    """
    try:
        git_dir = repo_root / ".git"
        if git_dir.is_file():
            pointer = git_dir.read_text(encoding="utf-8").strip()
            if not pointer.startswith("gitdir:"):
                return None
            git_dir = (repo_root / pointer.removeprefix("gitdir:").strip()).resolve()
        head = (git_dir / "HEAD").read_text(encoding="utf-8").strip()
        if not head.startswith("ref:"):
            return head if _SHA.fullmatch(head) else None

        ref = head.removeprefix("ref:").strip()
        # A linked worktree keeps HEAD in its own dir and branches in the main one.
        common_dir = git_dir
        common_pointer = git_dir / "commondir"
        if common_pointer.is_file():
            common_dir = (
                git_dir / common_pointer.read_text(encoding="utf-8").strip()
            ).resolve()
        for base in (git_dir, common_dir):
            ref_file = base / ref
            if ref_file.is_file():
                value = ref_file.read_text(encoding="utf-8").strip()
                return value if _SHA.fullmatch(value) else None
        packed = common_dir / "packed-refs"
        if packed.is_file():
            for line in packed.read_text(encoding="utf-8").splitlines():
                value, _, name = line.partition(" ")
                if name.strip() == ref and _SHA.fullmatch(value):
                    return value
    except (OSError, UnicodeDecodeError):
        return None
    return None


def _mcp_sdk_version() -> str | None:
    try:
        return package_version("mcp")
    except PackageNotFoundError:
        return None


def current_commit() -> str | None:
    """The checkout's commit right now (may differ from ``RUNTIME_INFO``)."""
    return read_git_commit(_REPO_ROOT)


RUNTIME_INFO: dict[str, str | None] = {
    "mcp_sdk": _mcp_sdk_version(),
    "commit": current_commit(),
    "python": platform.python_version(),
}
