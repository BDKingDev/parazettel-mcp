"""pzk_status, the briefing's health line, and what the semantic tools say when
semantic search is not working. Driven through the registered tool functions
with the backend services mocked."""

from unittest.mock import MagicMock, patch

import pytest

from parazettel_mcp.server.mcp_server import ZettelkastenMcpServer

COMMIT_A = "a" * 40
COMMIT_B = "b" * 40


def _status(**embeddings):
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


DISABLED = dict(
    enabled=False, model_id=None, device=None, active_device=None, vectors_stored=0
)


class Harness:
    def __init__(self, tools, zettel, search):
        self.tools = tools
        self.zettel = zettel
        self.search = search


@pytest.fixture
def harness():
    tools = {}
    mock_mcp = MagicMock()

    def tool_decorator(*args, **kwargs):
        def wrapper(func):
            tools[kwargs.get("name")] = func
            return func

        return wrapper

    mock_mcp.tool = tool_decorator
    zettel = MagicMock()
    search = MagicMock()
    zettel.vault_status.return_value = _status()
    zettel.search_notes.return_value = []
    zettel.get_todays_tasks.return_value = []
    zettel.get_reminders.return_value = []
    search.find_notes_by_date_range.return_value = []
    module = "parazettel_mcp.server.mcp_server"
    with patch(f"{module}.MCPServer", return_value=mock_mcp), patch(
        f"{module}.ZettelService", return_value=zettel
    ), patch(f"{module}.SearchService", return_value=search), patch.dict(
        f"{module}.RUNTIME_INFO", {"commit": COMMIT_A}
    ):
        ZettelkastenMcpServer()
        yield Harness(tools, zettel, search)


# --- pzk_status -----------------------------------------------------------


def test_status_reports_the_backend_facts_when_healthy(harness):
    out = harness.tools["pzk_status"]()
    assert "No problems found" in out
    for fact in ("0.6.2", COMMIT_A[:7], "1000", "fastembed:m:1024", "cuda"):
        assert fact in out


def test_status_lists_a_cpu_fallback_as_a_problem(harness):
    harness.zettel.vault_status.return_value = _status(active_device="cpu")
    out = harness.tools["pzk_status"]()
    assert "Problems (1)" in out
    assert "running on the CPU" in out


def test_status_compares_the_daemon_commit_with_this_process(harness):
    status = _status()
    status["commit"] = COMMIT_B
    harness.zettel.vault_status.return_value = status
    out = harness.tools["pzk_status"]()
    assert "Problems (1)" in out
    assert COMMIT_A[:7] in out and COMMIT_B[:7] in out


def test_status_from_a_daemon_too_old_to_answer_says_to_restart_it(harness):
    harness.zettel.vault_status.side_effect = RuntimeError(
        "Unsupported RPC method: zettel_service.vault_status"
    )
    out = harness.tools["pzk_status"]()
    assert "could not be checked" in out
    assert "Unsupported RPC method" in out
    assert "restart" in out.lower()


# --- pzk_briefing ---------------------------------------------------------


def test_briefing_says_nothing_about_health_when_healthy(harness):
    out = harness.tools["pzk_briefing"]()
    assert "Vault briefing" in out
    assert "health" not in out.lower()
    assert "Problems" not in out


def test_briefing_leads_with_the_problem_when_there_is_one(harness):
    harness.zettel.vault_status.return_value = _status(**DISABLED)
    out = harness.tools["pzk_briefing"]()
    assert "Vault health" in out
    assert "embeddings are disabled" in out
    assert out.index("Vault health") < out.index("Active projects")


def test_briefing_drops_the_semantic_advice_when_semantic_search_is_off(harness):
    healthy = harness.tools["pzk_briefing"]()
    assert "pzk_find_similar_to_text with the task" in healthy

    harness.zettel.vault_status.return_value = _status(**DISABLED)
    out = harness.tools["pzk_briefing"]()
    assert "pzk_find_similar_to_text with the task" not in out
    assert "pzk_search_notes" in out


def test_briefing_says_when_health_could_not_be_checked(harness):
    harness.zettel.vault_status.side_effect = RuntimeError("daemon went away")
    out = harness.tools["pzk_briefing"]()
    assert "Vault health: could not be checked (daemon went away)" in out
    assert "Active projects" in out  # the rest of the briefing still renders


# --- semantic tools on an empty result -------------------------------------


def test_similar_to_text_says_semantic_search_is_off_not_that_content_is_novel(
    harness,
):
    harness.zettel.find_similar_to_text.return_value = []
    tool = harness.tools["pzk_find_similar_to_text"]

    out = tool(text="a draft claim")
    assert "likely novel" in out  # healthy vault: empty means probably new

    harness.zettel.vault_status.return_value = _status(**DISABLED)
    out = tool(text="a draft claim")
    assert "likely novel" not in out
    assert "embeddings are disabled" in out
    assert "pzk_search_notes" in out


def test_similar_to_text_says_when_most_notes_have_no_vector(harness):
    harness.zettel.find_similar_to_text.return_value = []
    harness.zettel.vault_status.return_value = _status(vectors_stored=400)
    out = harness.tools["pzk_find_similar_to_text"](text="a draft claim")
    assert "likely novel" not in out
    assert "400 of 1000" in out


def test_similar_to_text_with_results_never_asks_for_status(harness):
    note = MagicMock()
    note.id, note.title, note.tags, note.content = "n1", "A note", [], "body"
    harness.zettel.find_similar_to_text.return_value = [(note, 0.9)]
    out = harness.tools["pzk_find_similar_to_text"](text="a draft claim")
    assert "A note" in out
    harness.zettel.vault_status.assert_not_called()


def test_suggest_tags_trusts_the_backend_not_this_process_about_embeddings(
    harness, monkeypatch
):
    """The facade's own environment can say embeddings are on while the daemon
    runs without them; the daemon is the one that embeds."""
    from parazettel_mcp.config import config as cfg

    monkeypatch.setattr(cfg, "embedding_enabled", True)
    harness.zettel.suggest_tags.return_value = []
    harness.zettel.vault_status.return_value = _status(**DISABLED)
    out = harness.tools["pzk_suggest_tags"](text="something concrete")
    assert "embeddings are disabled" in out
    assert "pzk_get_all_tags" in out
    assert "no tags" not in out.lower()


def test_suggest_tags_with_embeddings_on_and_no_tags_says_the_vault_has_none(
    harness, monkeypatch
):
    from parazettel_mcp.config import config as cfg

    monkeypatch.setattr(cfg, "embedding_enabled", False)  # facade env is ignored
    harness.zettel.suggest_tags.return_value = []
    out = harness.tools["pzk_suggest_tags"](text="something concrete")
    assert "vault has no tags" in out


def test_suggest_areas_trusts_the_backend_about_embeddings(harness, monkeypatch):
    from parazettel_mcp.config import config as cfg

    monkeypatch.setattr(cfg, "embedding_enabled", True)
    harness.zettel.suggest_areas.return_value = []
    harness.zettel.vault_status.return_value = _status(**DISABLED)
    out = harness.tools["pzk_suggest_areas"](text="something concrete")
    assert "embeddings are disabled" in out
    assert "pzk_list_areas" in out


def test_an_old_daemon_falls_back_to_this_process_s_setting(harness, monkeypatch):
    """A daemon that predates the status call: keep the previous behaviour."""
    from parazettel_mcp.config import config as cfg

    harness.zettel.vault_status.side_effect = RuntimeError("Unsupported RPC method")
    harness.zettel.suggest_tags.return_value = []

    monkeypatch.setattr(cfg, "embedding_enabled", False)
    assert "pzk_get_all_tags" in harness.tools["pzk_suggest_tags"](text="x y")

    monkeypatch.setattr(cfg, "embedding_enabled", True)
    assert "vault has no tags" in harness.tools["pzk_suggest_tags"](text="x y")


# --- note-to-note similarity when it is not semantic ------------------------


def _note(note_id="n1", title="A note"):
    note = MagicMock()
    note.id, note.title, note.tags, note.content = note_id, title, [], "body"
    note.links, note.inline_refs = [], []
    return note


def test_similar_notes_on_a_healthy_vault_reads_as_before(harness):
    harness.zettel.find_similar_notes.return_value = [(_note("n2", "Other"), 0.8)]
    out = harness.tools["pzk_find_similar_notes"](note_id="n1")
    assert "Other" in out and "Verdict:" in out
    assert "shared words" not in out and "Semantic search" not in out


def test_similar_notes_says_when_matches_are_lexical_and_gives_no_semantic_verdict(
    harness,
):
    harness.zettel.vault_status.return_value = _status(**DISABLED)
    harness.zettel.find_similar_notes.return_value = [(_note("n2", "Other"), 0.4)]
    out = harness.tools["pzk_find_similar_notes"](note_id="n1")
    assert "Other" in out
    assert "embeddings are disabled" in out
    assert "shared words, tags and links" in out
    assert out.index("embeddings are disabled") < out.index("Other")
    # The verdict is calibrated for cosine scores; on a lexical 0.4 it would
    # say "likely novel ... Safe to create".
    assert "Verdict:" not in out


def test_similar_notes_empty_and_lexical_does_not_read_as_nothing_similar(harness):
    harness.zettel.vault_status.return_value = _status(**DISABLED)
    harness.zettel.find_similar_notes.return_value = []
    out = harness.tools["pzk_find_similar_notes"](note_id="n1")
    assert "No similar notes found" in out
    assert "embeddings are disabled" in out
    assert "does not mean nothing similar exists" in out


def test_similar_notes_says_when_most_notes_have_no_vector(harness):
    harness.zettel.vault_status.return_value = _status(vectors_stored=400)
    harness.zettel.find_similar_notes.return_value = [(_note("n2", "Other"), 0.8)]
    out = harness.tools["pzk_find_similar_notes"](note_id="n1")
    assert "400 of 1000" in out
    assert "Verdict:" in out  # the scores that did come back are semantic

    harness.zettel.find_similar_notes.return_value = []
    out = harness.tools["pzk_find_similar_notes"](note_id="n1")
    assert "400 of 1000" in out
    assert "does not mean nothing similar exists" in out


def test_tensions_on_a_healthy_vault_reads_as_before(harness):
    harness.zettel.get_note.return_value = _note()
    harness.zettel.get_linked_notes.return_value = []
    harness.zettel.find_similar_notes.return_value = [(_note("n2", "Other"), 0.8)]
    out = harness.tools["pzk_find_tensions"](note_id="n1")
    assert "Other" in out
    assert "shared words" not in out and "Semantic search" not in out

    harness.zettel.find_similar_notes.return_value = []
    out = harness.tools["pzk_find_tensions"](note_id="n1")
    assert "semantic neighborhood is either empty or already linked" in out


def test_tensions_says_when_candidates_are_lexical(harness):
    harness.zettel.vault_status.return_value = _status(**DISABLED)
    harness.zettel.get_note.return_value = _note()
    harness.zettel.get_linked_notes.return_value = []
    harness.zettel.find_similar_notes.return_value = [(_note("n2", "Other"), 0.4)]
    out = harness.tools["pzk_find_tensions"](note_id="n1")
    assert "Other" in out
    assert "embeddings are disabled" in out
    assert "shared words, tags and links" in out
    assert out.index("embeddings are disabled") < out.index("Other")


def test_tensions_empty_and_lexical_does_not_claim_an_empty_semantic_neighborhood(
    harness,
):
    harness.zettel.vault_status.return_value = _status(**DISABLED)
    harness.zettel.get_note.return_value = _note()
    harness.zettel.get_linked_notes.return_value = []
    harness.zettel.find_similar_notes.return_value = []
    out = harness.tools["pzk_find_tensions"](note_id="n1")
    assert "semantic neighborhood" not in out
    assert "embeddings are disabled" in out
    assert "does not mean nothing similar exists" in out


def test_similar_notes_with_an_old_daemon_uses_this_process_s_setting(
    harness, monkeypatch
):
    from parazettel_mcp.config import config as cfg

    harness.zettel.vault_status.side_effect = RuntimeError("Unsupported RPC method")
    harness.zettel.find_similar_notes.return_value = [(_note("n2", "Other"), 0.8)]

    monkeypatch.setattr(cfg, "embedding_enabled", True)
    out = harness.tools["pzk_find_similar_notes"](note_id="n1")
    assert "Verdict:" in out and "shared words" not in out

    monkeypatch.setattr(cfg, "embedding_enabled", False)
    out = harness.tools["pzk_find_similar_notes"](note_id="n1")
    assert "shared words, tags and links" in out and "Verdict:" not in out
