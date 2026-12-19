"""What the running process reports about itself: SDK version and commit.

The daemon and facades run editable from the checkout, so a stale checkout or a
half-finished ``uv sync`` changes what is deployed without changing the package
version. ``/health`` and ``--daemon-status`` report the MCP SDK version and the
commit the process started on, so that drift is visible.
"""

from importlib.metadata import version as package_version
from pathlib import Path

from parazettel_mcp import runtime_info
from parazettel_mcp.runtime_info import read_git_commit

SHA_A = "a" * 40
SHA_B = "b" * 40


def _git_dir(root: Path, head: str) -> Path:
    git_dir = root / ".git"
    git_dir.mkdir(parents=True)
    (git_dir / "HEAD").write_text(head + "\n", encoding="utf-8")
    return git_dir


def test_commit_read_from_a_branch_ref_file(tmp_path: Path) -> None:
    git_dir = _git_dir(tmp_path, "ref: refs/heads/main")
    ref = git_dir / "refs" / "heads" / "main"
    ref.parent.mkdir(parents=True)
    ref.write_text(SHA_A + "\n", encoding="utf-8")

    assert read_git_commit(tmp_path) == SHA_A


def test_commit_read_from_packed_refs_when_the_ref_file_is_absent(
    tmp_path: Path,
) -> None:
    git_dir = _git_dir(tmp_path, "ref: refs/heads/main")
    (git_dir / "packed-refs").write_text(
        "# pack-refs with: peeled fully-peeled sorted\n"
        f"{SHA_B} refs/heads/other\n"
        f"{SHA_A} refs/heads/main\n",
        encoding="utf-8",
    )

    assert read_git_commit(tmp_path) == SHA_A


def test_commit_read_from_a_detached_head(tmp_path: Path) -> None:
    _git_dir(tmp_path, SHA_B)

    assert read_git_commit(tmp_path) == SHA_B


def test_commit_read_through_a_linked_worktree(tmp_path: Path) -> None:
    """A worktree's ``.git`` is a file; its branch ref lives in the main repo."""
    main_git = _git_dir(tmp_path / "main", "ref: refs/heads/main")
    ref = main_git / "refs" / "heads" / "feature"
    ref.parent.mkdir(parents=True)
    ref.write_text(SHA_A + "\n", encoding="utf-8")
    worktree_git = main_git / "worktrees" / "wt"
    worktree_git.mkdir(parents=True)
    (worktree_git / "HEAD").write_text("ref: refs/heads/feature\n", encoding="utf-8")
    (worktree_git / "commondir").write_text("../..\n", encoding="utf-8")
    worktree = tmp_path / "wt"
    worktree.mkdir()
    (worktree / ".git").write_text(f"gitdir: {worktree_git}\n", encoding="utf-8")

    assert read_git_commit(worktree) == SHA_A


def test_commit_is_none_outside_a_checkout(tmp_path: Path) -> None:
    assert read_git_commit(tmp_path) is None


def test_commit_is_none_when_head_is_not_a_hash(tmp_path: Path) -> None:
    _git_dir(tmp_path, "not a commit")

    assert read_git_commit(tmp_path) is None


def test_runtime_info_names_the_installed_mcp_sdk() -> None:
    assert runtime_info.RUNTIME_INFO["mcp_sdk"] == package_version("mcp")
    assert "commit" in runtime_info.RUNTIME_INFO
