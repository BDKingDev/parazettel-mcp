"""Vault health as an agent needs it: what is wrong, and the status text.

The backend (the daemon, or the in-process service in direct mode) reports
facts through ``ZettelService.vault_status``. This module decides which of
them are problems an agent must know about before it trusts a result, and
words them. It holds no state and reads no configuration, so the same answer
comes out whichever process asks.

Why it exists: a semantic tool that returns nothing looks the same whether
the vault holds nothing similar or the vector path is down, and the second
reading makes an agent create duplicates.
"""

from typing import Any, Dict, List, Optional

# Devices that mean "run on the GPU" (mirrors FastEmbedProvider's aliases).
_GPU_DEVICES = ("cuda", "gpu")

# Notes without a vector are normal in small numbers (being embedded right
# now, a few that failed). Past both of these it is an outage, not a lag.
_MISSING_VECTORS_FLOOR = 10
_MISSING_VECTORS_SHARE = 0.02


def _short(commit: Optional[str]) -> str:
    return commit[:7] if commit else "unknown"


def semantic_search_gap(status: Dict[str, Any]) -> Optional[str]:
    """Why an empty semantic result can't be read as "nothing similar", or None.

    One sentence naming the cause, with no remedy: the caller adds the fallback
    that fits its own tool.
    """
    embeddings = status.get("embeddings") or {}
    if not embeddings.get("enabled"):
        return "Semantic search is off: embeddings are disabled on the server."
    notes = int((status.get("index") or {}).get("notes") or 0)
    vectors = int(embeddings.get("vectors_stored") or 0)
    if notes - vectors > max(_MISSING_VECTORS_FLOOR, notes * _MISSING_VECTORS_SHARE):
        return (
            f"Semantic search covers only {vectors} of {notes} notes: the rest "
            "have no vector."
        )
    return None


def health_problems(
    status: Dict[str, Any], facade_commit: Optional[str]
) -> List[str]:
    """What is wrong with the vault, one sentence each; empty when healthy.

    *status* is ``ZettelService.vault_status()`` from the backend.
    *facade_commit* is the commit of the process asking (the MCP server), so a
    daemon left on other code after a pull is caught.
    """
    problems: List[str] = []

    backend_commit = status.get("commit")
    if facade_commit and backend_commit and facade_commit != backend_commit:
        problems.append(
            f"The daemon runs different code ({_short(backend_commit)}) than "
            f"this MCP server ({_short(facade_commit)}). Restart both with "
            "scripts/update_deployed.ps1; until then a tool may fail or "
            "answer in an older form."
        )

    if status.get("index_error"):
        problems.append(
            f"The index could not be read ({status['index_error']}). Search "
            "results are not reliable until it can."
        )
        return problems

    embeddings = status.get("embeddings") or {}
    gap = semantic_search_gap(status)

    if not embeddings.get("enabled"):
        problems.append(
            f"{gap} pzk_find_similar_to_text, pzk_suggest_tags and "
            "pzk_suggest_areas return nothing, and that does not mean nothing "
            "similar exists. Use pzk_search_notes."
        )
        return problems

    if gap:
        problems.append(
            f"{gap} A missing match does not mean nothing similar exists. "
            "Check pzk_rebuild_status; if no rebuild is running, run "
            "pzk_rebuild_index."
        )

    device = embeddings.get("device")
    if device in _GPU_DEVICES and embeddings.get("active_device") == "cpu":
        problems.append(
            f"Embeddings were asked to run on {device} and are running on the "
            "CPU. Results are correct but slow; the daemon log names the "
            "cause."
        )

    return problems


def format_status(status: Dict[str, Any], problems: List[str]) -> str:
    """The status tool's text: problems first, then the facts."""
    lines: List[str] = []
    if problems:
        lines.append(f"Problems ({len(problems)}):")
        lines.extend(f"- {problem}" for problem in problems)
    else:
        lines.append("No problems found.")
    lines.append("")

    lines.append(
        f"Version: {status.get('version') or 'unknown'} "
        f"(commit {_short(status.get('commit'))})"
    )
    lines.append(
        f"MCP SDK: {status.get('mcp_sdk') or 'unknown'}, "
        f"Python: {status.get('python') or 'unknown'}"
    )

    index = status.get("index")
    if index:
        lines.append(f"Notes indexed: {index.get('notes')}")

    embeddings = status.get("embeddings")
    if embeddings is not None:
        if embeddings.get("enabled"):
            lines.append(f"Embeddings: enabled, model {embeddings.get('model_id')}")
            lines.append(f"Vectors stored: {embeddings.get('vectors_stored')}")
            device = embeddings.get("device")
            if device is not None:
                active = embeddings.get("active_device")
                in_use = active if active else "not loaded yet (no semantic call so far)"
                lines.append(f"Embedding device: asked for {device}, in use: {in_use}")
        else:
            lines.append("Embeddings: disabled")
    return "\n".join(lines)
