"""Vault health as an agent sees it: what the backend reports, what counts as
a problem, and how the status tool words it."""

from typing import Any, Dict

from parazettel_mcp.services.vault_health import format_status, health_problems
from parazettel_mcp.services.zettel_service import ZettelService

COMMIT_A = "a" * 40
COMMIT_B = "b" * 40


def _status(**embeddings: Any) -> Dict[str, Any]:
    """A healthy GPU vault; keyword arguments override the embeddings block."""
    block = {
        "enabled": True,
        "model_id": "fastembed:m:1024",
        "device": "cuda",
        "active_device": "cuda",
        "vectors_stored": 1000,
        "generation": 7,
    }
    block.update(embeddings)
    return {
        "version": "0.6.2",
        "mcp_sdk": "2.3.0",
        "python": "3.13.12",
        "commit": COMMIT_A,
        "index": {"backend": "sqlite", "notes": 1000, "journal_mode": "wal"},
        "embeddings": block,
    }


def test_a_healthy_vault_has_no_problems():
    assert health_problems(_status(), facade_commit=COMMIT_A) == []


def test_a_model_that_has_not_loaded_yet_is_not_a_problem():
    assert health_problems(_status(active_device=None), facade_commit=COMMIT_A) == []


def test_the_gpu_alias_on_cuda_is_not_a_problem():
    assert health_problems(_status(device="gpu"), facade_commit=COMMIT_A) == []


def test_disabled_embeddings_are_reported_with_the_fallback_tool():
    problems = health_problems(
        _status(enabled=False, model_id=None, device=None, active_device=None,
                vectors_stored=0),
        facade_commit=COMMIT_A,
    )
    assert len(problems) == 1
    assert "embeddings are disabled" in problems[0]
    assert "pzk_search_notes" in problems[0]


def test_a_gpu_install_running_on_the_cpu_is_reported():
    problems = health_problems(_status(active_device="cpu"), facade_commit=COMMIT_A)
    assert len(problems) == 1
    assert "cuda" in problems[0] and "CPU" in problems[0]


def test_vectors_far_behind_notes_are_reported_with_both_counts():
    problems = health_problems(_status(vectors_stored=400), facade_commit=COMMIT_A)
    assert len(problems) == 1
    assert "400" in problems[0] and "1000" in problems[0]


def test_a_few_notes_without_vectors_are_not_a_problem():
    # Notes being embedded right now, or a handful that failed, are not an outage.
    assert health_problems(_status(vectors_stored=995), facade_commit=COMMIT_A) == []


def test_a_daemon_on_other_code_than_the_facade_is_reported():
    problems = health_problems(_status(), facade_commit=COMMIT_B)
    assert len(problems) == 1
    assert COMMIT_A[:7] in problems[0] and COMMIT_B[:7] in problems[0]
    assert "restart" in problems[0].lower()


def test_an_unknown_commit_on_either_side_is_not_a_mismatch():
    assert health_problems(_status(), facade_commit=None) == []
    status = _status()
    status["commit"] = None
    assert health_problems(status, facade_commit=COMMIT_A) == []


def test_an_index_that_could_not_be_read_is_reported():
    status = {"version": "0.6.2", "commit": COMMIT_A, "index_error": "boom"}
    problems = health_problems(status, facade_commit=COMMIT_A)
    assert len(problems) == 1
    assert "boom" in problems[0]


def test_several_problems_are_all_listed():
    problems = health_problems(
        _status(active_device="cpu", vectors_stored=0), facade_commit=COMMIT_B
    )
    assert len(problems) == 3


def test_status_text_carries_every_fact_and_says_ok_when_healthy():
    text = format_status(_status(), [])
    for fact in ("0.6.2", COMMIT_A[:7], "2.3.0", "1000", "fastembed:m:1024", "cuda"):
        assert fact in text
    assert "No problems found" in text


def test_status_text_lists_the_problems_first():
    status = _status(active_device="cpu")
    text = format_status(status, health_problems(status, facade_commit=COMMIT_A))
    assert "No problems found" not in text
    assert text.index("Problems (1)") < text.index("Version")


def test_status_text_says_when_the_model_has_not_loaded():
    text = format_status(_status(active_device=None), [])
    assert "not loaded yet" in text


def test_the_service_reports_version_commit_index_and_embeddings(zettel_service):
    """Through the real service and repository: the shape the tool reads."""
    status = zettel_service.vault_status()
    assert status["version"]
    assert "commit" in status and "mcp_sdk" in status
    assert status["index"]["notes"] == 0
    assert status["embeddings"]["enabled"] is False
    problems = health_problems(status, facade_commit=status["commit"])
    assert len(problems) == 1 and "disabled" in problems[0]


def test_the_service_still_answers_when_the_index_cannot_be_read(
    zettel_service, monkeypatch
):
    def broken() -> Dict[str, Any]:
        raise RuntimeError("index is gone")

    monkeypatch.setattr(zettel_service.repository, "index_status", broken)
    status = zettel_service.vault_status()
    assert status["version"]
    assert "index is gone" in status["index_error"]


def test_the_daemon_allows_the_status_call():
    from parazettel_mcp.daemon.server import ALLOWED_SERVICE_METHODS

    assert "vault_status" in ALLOWED_SERVICE_METHODS["zettel_service"]
    assert callable(ZettelService.vault_status)
