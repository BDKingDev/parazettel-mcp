# Parazettel MCP

A Zettelkasten knowledge management system extended with GTD and PARA workflow support, running as a Model Context Protocol (MCP) server. Fork of [zettelkasten-mcp](https://github.com/entanglr/zettelkasten-mcp).

## What is Parazettel?

Parazettel combines two complementary systems:

**Zettelkasten** — a graph-first knowledge method built on atomic notes, semantic links, and emergent insight. Each note is a discrete idea; meaning grows from the connections between notes.

**GTD + PARA** — a workflow layer on top of the same graph. Tasks, projects, and areas live as first-class note types with statuses, due dates, priorities, energy levels, and GTD contexts. The inbox → ready → active → done lifecycle applies to any note, not just tasks.

The result is one unified vault where knowledge notes and action items share the same ID format, tagging system, and semantic link graph.

---

## Features

- Create atomic notes with unique timestamp-based IDs
- Link notes with typed semantic relationships and inverse-link handling
- Tag notes for categorical organisation
- Search notes by content, tags, type, status, project, area, and more
- Dual storage: Markdown files (source of truth) + SQLite index (fast queries and traversals)
- Indexed full-text search (SQLite FTS5 / BM25), link traversal, and PARA/GTD routing queries
- Safe multi-session writes: every MCP process can read and write; a cross-process write lock serializes edits
- Knowledge notes must be routed to an `area_id` directly or inherit one from `project_id`
- Tasks with status lifecycle, priorities, energy levels, GTD contexts, and due dates
- Projects linked to areas with optional subprojects via the PARA hierarchy
- Project views include task summaries, routed notes, parent-project context, and direct subprojects
- Today view and reminder surfacing
- Recurring tasks that auto-spawn the next instance on completion
- Obsidian-style wiki-link aliases like `[[id|Title]]` are normalized on read and rebuild
- Inline `[[id]]` wiki-links in prose are first-class: indexed as graph edges, scrubbed on delete, alias-refreshed on rename
- Hand-edits to a note's `## Links` section are reconciled into the graph on update (not silently discarded)
- Link creation times persist in markdown (HTML comment) and survive index rebuilds
- Tags normalized on write (lowercase-hyphenated, `@` GTD prefix preserved) to prevent vocabulary sprawl
- Note provenance (`origin`) and verification (`last_verified`) fields
- Retrieval signals (hit count, last retrieved) tracked index-side and carried across rebuilds
- AI-caller ergonomics: server-level usage instructions, one-call session briefing, batch ingestion, neighborhood maps, tension surfacing, calibrated result verdicts

---

## Note Types

| Type | Handle | Description |
| --- | --- | --- |
| Fleeting | `fleeting` | Quick, unprocessed captures |
| Literature | `literature` | Notes from reading material |
| Permanent | `permanent` | Well-formulated, evergreen notes |
| Structure | `structure` | Index/outline notes that organise others |
| Hub | `hub` | Entry points to major topic areas |
| Task | `task` | Atomic actionable item (GTD next action) |
| Project | `project` | Active outcome with a deadline (PARA) |
| Area | `area` | Ongoing responsibility with no end date (PARA) |

## Note Status

Applies to any note type. Tasks flow through the action lifecycle; knowledge notes use `evergreen` and `archived`.

| Status | Meaning |
| --- | --- |
| `inbox` | Captured but not yet triaged |
| `ready` | Triaged and waiting to be picked up |
| `scheduled` | Committed to a specific date |
| `active` | In progress |
| `waiting` | Waiting on someone or something |
| `someday` | Someday/maybe |
| `done` | Completed |
| `cancelled` | Cancelled |
| `archived` | Inactive but retrievable |
| `evergreen` | Mature, stable knowledge note |

## Link Types

### Semantic (knowledge) links

| Primary | Inverse | Relationship |
| --- | --- | --- |
| `reference` | `reference` | Simple reference (symmetric) |
| `extends` | `extended_by` | Builds upon another note |
| `refines` | `refined_by` | Clarifies or improves another |
| `contradicts` | `contradicted_by` | Presents opposing views |
| `questions` | `questioned_by` | Poses questions about another |
| `supports` | `supported_by` | Provides evidence for another |
| `related` | `related` | Generic relationship (symmetric) |

### Structural (PARA/GTD) links

| Primary | Inverse | Relationship |
| --- | --- | --- |
| `part_of` | `has_part` | Task/note belongs to a project or area |
| `blocks` | `blocked_by` | One task blocks another |

**Membership is bidirectional in both layers.** Every routed note carries an explicit `part_of` link to its container (its project when routed through one, otherwise its area), and the container's markdown carries a materialized `has_part` counter link per member — so reading a project's or area's file shows everything routed to it. Large areas get long `## Links` sections by design; to keep that from polluting retrieval, note embeddings strip the rendered `## Links` section, so a container's semantic vector reflects its own description, not a soup of member titles.

To upgrade a vault created before this contract, run `python scripts/backfill_counter_links.py` (dry-run; `--apply` to execute with an automatic notes backup; `--semantic-inverses` additionally backfills inverses for directional semantic links).

Parazettel also understands Obsidian-style piped wiki-links such as `[[NOTE_ID|Displayed Title]]`. On ingest, the target note ID is normalized from the link target, so aliases and heading fragments do not break indexing. When a note is rewritten, touched wiki-links are normalized to the target note title when the alias is safe to render. Renaming a note refreshes incoming title aliases (in both `## Links` and prose), and deleting a note scrubs incoming references everywhere — `## Links` entries are removed and inline prose refs are unlinked in place (the alias or title text remains so the sentence stays readable).

**Inline prose links.** A `[[NOTE_ID]]` mention in a note's body (outside `## Links`) is indexed as a derived `inline` graph edge, so traversal, centrality, and similarity see it. Inline edges are never written into `## Links` and cannot be created via `pzk_create_link` — they exist purely as a reflection of the note text.

**Editing `## Links` by hand.** When `pzk_update_note` receives content containing a `## Links` heading, its entries are reconciled into the link graph: removed lines unlink, added lines link, surviving links keep their original creation time. Content *without* a `## Links` heading leaves the note's links untouched, so passing just a new body never wipes the graph.

**Link provenance.** Each `## Links` line carries an invisible `<!-- created: ... -->` comment, so "when did I connect these ideas" survives a full index rebuild.

---

## Available MCP Tools

All tools are prefixed `pzk_`.

### Knowledge management

| Tool | Description |
| --- | --- |
| `pzk_create_note` | Create a note with title, content, source, and required area/project routing for non-area notes |
| `pzk_get_note` | Retrieve a note by ID or title (omits the `## Links` section by default — huge for areas/hubs; pass `include_links=true` to inline it) |
| `pzk_get_notes` | Retrieve multiple notes by ID or title in one call |
| `pzk_get_notes_by_tag` | Retrieve multiple notes with an exact tag match in one call |
| `pzk_note_signals` | Show recorded retrievals, last verification (basis, scope, self-reported verifier) and current citing notes for explicit IDs; read-only, counts nothing |
| `pzk_update_note` | Update content, type, tags, and project/area routing; `mark_verified` with optional `verified_basis`/`verified_scope`/`verified_by` records what was checked |
| `pzk_delete_note` | Delete a note |
| `pzk_create_link` | Create a typed link between notes |
| `pzk_remove_link` | Remove a link |
| `pzk_search_notes` | Search by text, tags, type, status, project_id, or area_id |
| `pzk_get_linked_notes` | Get notes linked to/from a note |
| `pzk_get_all_tags` | List every tag in use across the vault (reuse these before inventing new ones) |
| `pzk_suggest_tags` | Semantic tag search: the existing tags closest in meaning to a text — a free-text shortlist to reuse before minting (needs embeddings) |
| `pzk_find_similar_notes` | Find notes similar to a given note: semantic with embeddings, otherwise title/content overlap plus shared tags/links, and the result says which |
| `pzk_find_central_notes` | Find most-connected notes |
| `pzk_find_orphaned_notes` | Find notes with no connections |
| `pzk_list_notes_by_date` | List notes by creation or update date |
| `pzk_rebuild_index` | Rebuild the SQLite index from Markdown files |
| `pzk_check_consistency` | Read-only audit of file-vs-index drift + dangling wiki references |
| `pzk_status` | Vault health: any problem first (semantic search off, notes without vectors, GPU install on the CPU, daemon on other code), then version, commit, notes, vectors, embedding device |

### AI-memory ergonomics

| Tool | Description |
| --- | --- |
| `pzk_briefing` | One-call session orientation: active projects, due tasks, reminders, recent notes; leads with a health section only when something is wrong |
| `pzk_ingest_batch` | Create many notes + links + tasks in one call, with `#N` cross-references; likely duplicates are created-and-flagged for review by default (`on_duplicate="skip"` for unattended auto-fold) |
| `pzk_get_neighborhood` | Hop-grouped map of the knowledge-link neighborhood around a note (includes inline refs and stored link descriptions; area/project routing, including inline refs between a container and its own members in either direction, listed, not expanded, unless `include_routing`) |
| `pzk_find_tensions` | Unlinked same-topic notes framed for a fold / link / contradicts judgment; says when the neighbors are not semantic |

### Task management

| Tool | Description |
| --- | --- |
| `pzk_create_task` | Create a task with status, due date, priority, energy, context, reminders |
| `pzk_update_task` | Update task fields, status, or project assignment; recurring completion spawns the next instance |
| `pzk_get_tasks` | Query tasks by status, project, due date, priority |
| `pzk_get_todays_tasks` | Tasks due today + overdue, sorted by priority |
| `pzk_get_reminders` | Notes and tasks with `remind_at` ≤ today |

### Project and area management

| Tool | Description |
| --- | --- |
| `pzk_create_area` | Create an area note with optional review cadence |
| `pzk_get_area` | Get an area with linked projects and task counts |
| `pzk_list_areas` | List all areas |
| `pzk_suggest_areas` | Semantic area search: the areas closest in meaning to a text — for routing a new note to the right area (needs embeddings) |
| `pzk_create_project` | Create a top-level project or a subproject with `parent_project_id` |
| `pzk_create_subproject` | Create a subproject under an existing parent project |
| `pzk_list_projects` | List active projects sorted by deadline |
| `pzk_get_project` | Get a project summary with task counts, next tasks, routed notes, parent project, and subprojects |
| `pzk_get_project_notes` | Get full routed note context for a project |
| `pzk_get_project_tasks` | Get all tasks for a project |

---

## Storage Architecture

1. **Markdown files** — source of truth. Human-readable, version-controllable, directly editable. Each note is `{id}.md` with YAML frontmatter.
2. **SQLite index** — indexing and traversal layer (stdlib `sqlite3`, WAL mode) at `PARAZETTEL_INDEX_DB_PATH` (default `data/db/index.sqlite3`). Used for search, link traversal, and PARA/GTD routing queries. Derived data only: it is rebuilt from the files via `pzk_rebuild_index`.
   - **Full-text search** uses SQLite FTS5 with porter stemming and the same English stopword list the Kuzu index used. BM25 scores are higher-is-better. Digits are searchable, and query text is quoted so it can never inject FTS syntax.
   - **Vectors** (when embeddings are enabled) are stored as float32 BLOBs and searched exactly (brute-force cosine/l2/dotproduct via numpy) — no approximate index. See [`docs/embeddings.md`](docs/embeddings.md).
   - **Concurrency:** every MCP process (each Claude session) can read *and* write. A cross-process write lock (`<index>.write.lock`) serializes writes, so concurrent sessions can't lose each other's markdown edits. The daemon is not required for correctness; it keeps the embedding model and reranker warm.

> **Rebuild safety:** `pzk_rebuild_index` first snapshots the index to a timestamped `<index>.<timestamp>.bak` via SQLite's online backup API (the newest `PARAZETTEL_INDEX_BACKUP_KEEP` backups are kept, default 5), then refills it from the files inside a single write transaction — readers in any process keep seeing the previous index until it commits, and a failure rolls back to it untouched. Stored vectors are reused when the model and the embedded text are unchanged, so rebuilds after the first are fast. Files that fail to parse are logged, and in direct (in-process) mode also surfaced in the tool's returned message; in daemon-backed mode they appear only in the daemon log. While rebuild is running, the daemon reports maintenance mode and other RPC calls are rejected until it completes.
>
> **Obsidian aliases:** piped wiki links like `[[20260322T181907454570000|Habits and Habit Creation]]` are normalized to the underlying note ID during reads and index rebuilds.

> **Compatibility:** the primary runtime path is `PARAZETTEL_INDEX_DB_PATH` / `--index-db-path`. The old `PARAZETTEL_GRAPH_DB_PATH` / `--graph-db-path` are deprecated but still honoured: when no index path is set, a `*.kuzu` value places the index at a sibling `index.sqlite3` (never the Kuzu file itself) and any other value is used as-is, so existing configs keep working. `PARAZETTEL_DATABASE_PATH` and `--database-path` are still accepted for legacy launchers.

---

## Installation

```bash
git clone https://github.com/BDKingDev/parazettel-mcp.git
cd parazettel-mcp

# Install dependencies (creates .venv with Python 3.13)
uv venv --python 3.13
uv sync --extra dev
```

### Connecting to Claude Desktop

For a direct (in-process) run, add this to your Claude Desktop MCP configuration:

```json
{
  "mcpServers": {
    "parazettel": {
      "command": "/absolute/path/to/parazettel-mcp/.venv/bin/python",
      "args": ["-m", "parazettel_mcp.main"],
      "env": {
        "PARAZETTEL_NOTES_DIR": "/absolute/path/to/parazettel-mcp/data/notes",
        "PARAZETTEL_INDEX_DB_PATH": "/absolute/path/to/parazettel-mcp/data/db/index.sqlite3",
        "PARAZETTEL_LOG_LEVEL": "INFO"
      }
    }
  }
}
```

Parazettel can also run one shared local daemon and point stdio MCP launches at that daemon, so the embedding model and reranker stay warm across chats. (Direct mode is equally safe for multiple chats — writes are serialized by a cross-process lock.) In normal daemon mode, the MCP facade now auto-starts the daemon if it is missing, so manual startup is optional.

```bash
python -m parazettel_mcp.main \
  --run-daemon \
  --daemon-host 127.0.0.1 \
  --daemon-port 8766
```

Then configure the MCP entry to proxy through it:

```json
{
  "mcpServers": {
    "parazettel": {
      "command": "/absolute/path/to/parazettel-mcp/.venv/bin/python",
      "args": ["-m", "parazettel_mcp.main"],
      "env": {
        "PARAZETTEL_NOTES_DIR": "/absolute/path/to/parazettel-mcp/data/notes",
        "PARAZETTEL_INDEX_DB_PATH": "/absolute/path/to/parazettel-mcp/data/db/index.sqlite3",
        "PARAZETTEL_BACKEND_MODE": "daemon",
        "PARAZETTEL_DAEMON_HOST": "127.0.0.1",
        "PARAZETTEL_DAEMON_PORT": "8766",
        "PARAZETTEL_LOG_LEVEL": "INFO"
      }
    }
  }
}
```

Daemon lifecycle commands:

```bash
# See whether the managed daemon is healthy and which PID it owns
python -m parazettel_mcp.main --daemon-status

# Stop the managed daemon cleanly
python -m parazettel_mcp.main --stop-daemon
```

The daemon shuts itself down after an idle period (default 3600s). Override the
window with `--daemon-idle-timeout <seconds>` when starting it (pass `0` to keep
it always-on).

An idle timeout is the safest approximation to “close the daemon once all sessions are gone,” because one chat closing should not kill the daemon while another chat is still using it.

#### Restarting the daemon (after a code change)

The package is installed editable, so a running daemon keeps executing whatever
code it started with. **To apply code changes, restart the daemon** — its new
process picks up the latest code. The index schema is versioned; on a mismatch
the derived tables are recreated and rebuild from the markdown files. A restart must preserve the embedding environment, or
the new daemon will come up without semantic search.

One-shot restart scripts handle the stop → detached-start → health-check, with
the embedding env defaulted (and overridable):

```powershell
# Windows / PowerShell
pwsh scripts/restart_daemon.ps1
```

```bash
# POSIX / Git Bash
bash scripts/restart_daemon.sh
```

Both stop any running daemon, start a fresh detached one, and print its status.
Edit the embedding defaults near the top of the script if your vault uses a
different model or device.

Equivalent manual steps — **export the embedding environment first** (match
these to your MCP client config; semantic search is disabled if they are
missing), then stop, detach-start, and check:

```bash
# Embedding env (adjust model/dim/device to your vault):
export PARAZETTEL_NOTES_DIR="$PWD/data/notes"
export PARAZETTEL_INDEX_DB_PATH="$PWD/data/db/index.sqlite3"
export PARAZETTEL_BACKEND_MODE=daemon
export PARAZETTEL_EMBEDDING_ENABLED=true
export PARAZETTEL_EMBEDDING_PROVIDER=fastembed
export PARAZETTEL_EMBEDDING_MODEL="mixedbread-ai/mxbai-embed-large-v1"
export PARAZETTEL_EMBEDDING_DIM=1024
export PARAZETTEL_EMBEDDING_METRIC=cosine
export PARAZETTEL_EMBEDDING_DEVICE=cuda
export FASTEMBED_CACHE_PATH="$PWD/data/fastembed_cache"

python -m parazettel_mcp.main --stop-daemon
# trigger a detached auto-start that inherits the env exported above:
python -c "import argparse; from parazettel_mcp import main as m; m.ensure_daemon_running(argparse.Namespace(log_level='INFO'))"
python -m parazettel_mcp.main --daemon-status
```

On Windows PowerShell, set each with `$env:NAME = "value"` instead of `export`
(or just run `scripts/restart_daemon.ps1`, which sets these for you).

#### Updating a deployed checkout (after a pull that changes `uv.lock`)

The daemon and every MCP facade run from this checkout's `.venv`, so a pull
that changes dependencies needs a re-sync, not just a restart. On Windows use:

```powershell
pwsh scripts/update_deployed.ps1 -DryRun   # what would change and what would be stopped
pwsh scripts/update_deployed.ps1
```

It exists because the manual route fails in two ways:

- **`uv sync` is exact.** `uv sync --extra dev` uninstalls every extra it is not
  told about, including the embedding backend, and the next daemon start comes
  up without semantic search. The script detects the extras the venv already
  has (`scripts/installed_extras.py`) and passes all of them back.
- **Running processes lock the venv's DLLs.** The daemon and every live facade
  hold numpy and onnxruntime, so a sync fails part-way with `Access is denied`
  and leaves the venv half-installed. The script stops the daemon and this
  checkout's facades first, syncs with `--locked`, checks that the venv imports
  (and, when the GPU extra is installed, warns if the CUDA provider is listed
  but cannot load its DLLs, in which case embeddings run on the CPU), then runs
  `restart_daemon.ps1` and checks `/health`.

Stopping the facades disconnects open MCP client sessions from Parazettel;
reconnect the server in each client afterwards. If nothing in the lock changed,
nothing is stopped and the script only restarts the daemon. It does not touch
git.

On POSIX an open file can be replaced, so the equivalent is:

```bash
uv sync --locked $(.venv/bin/python scripts/installed_extras.py | sed 's/^/--extra /')
bash scripts/restart_daemon.sh
```

`--daemon-status` (and the daemon's `/health`) report the package version, the
MCP SDK version, the Python version and the commit the daemon started on. If
the checkout has moved since, the status line says so: the daemon is still
running the old code until it is restarted.

### Connecting to Claude Code (CLI)

Add the same entry to `~/.claude.json` under `mcpServers`.

---

## Configuration

Copy `.env.example` to `.env` and set paths as needed. The primary runtime storage path is `PARAZETTEL_INDEX_DB_PATH` / `--index-db-path`. Caller or current-working-directory `.env` values are loaded first, and the repo-root `.env` fills in any missing values.

Key runtime settings:

- `PARAZETTEL_INDEX_DB_PATH` / `--index-db-path`: SQLite index path (default `data/db/index.sqlite3`)
- `PARAZETTEL_GRAPH_DB_PATH` / `--graph-db-path`: **deprecated** — without an index path, a `*.kuzu` value places the index at a sibling `index.sqlite3`
- `PARAZETTEL_INDEX_BACKUP_KEEP`: number of timestamped pre-rebuild index backups to keep (default 5)
- `PARAZETTEL_SQLITE_BUSY_TIMEOUT_MS`: how long a connection waits on a locked index before giving up (default 10000)
- `PARAZETTEL_DEDUP_MIN_BM25`: minimum BM25 score for a lexical dedup-on-create candidate (default 1.5)
- `PARAZETTEL_DEDUP_RERANK_MODEL`: cross-encoder that confirms dedup-on-create candidates when embeddings are enabled (default `Xenova/ms-marco-MiniLM-L-6-v2`; needs `fastembed` from `embeddings-lite`; empty disables the confirm). The duplicate score threshold is calibrated for the default model, so another model may need recalibration.
- `PARAZETTEL_BACKEND_MODE` / `--backend-mode`: `direct` or `daemon`
- `PARAZETTEL_DAEMON_HOST` / `--daemon-host`: local daemon bind/connect host
- `PARAZETTEL_DAEMON_PORT` / `--daemon-port`: local daemon bind/connect port
- `--daemon-idle-timeout`: daemon idle-shutdown window in seconds (default 3600; `0` keeps it always-on). Set in code, not via env var.
- `PARAZETTEL_MCP_TRANSPORT` / `--transport`: MCP transport, `stdio` or `sse`

A running daemon keeps the environment it was started with: changing these settings only in the MCP client's environment doesn't reconfigure it until the daemon restarts. For the dedup confirm, the daemon owns the cross-encoder, so candidates are confirmed only when both the client and the daemon have it on: a client can turn it off for itself, and when the daemon has it off (or has no `fastembed`) the client reports its candidates unconfirmed and logs one warning.

`PARAZETTEL_KUZU_BUFFER_POOL_BYTES` has been removed; it is ignored with a warning.

```bash
python -m parazettel_mcp.main \
  --notes-dir ./data/notes \
  --index-db-path ./data/db/index.sqlite3 \
  --backend-mode direct
```

To run the shared daemon manually:

```bash
python -m parazettel_mcp.main \
  --run-daemon \
  --notes-dir ./data/notes \
  --index-db-path ./data/db/index.sqlite3 \
  --daemon-host 127.0.0.1 \
  --daemon-port 8766
```

To run the MCP facade against that daemon:

```bash
python -m parazettel_mcp.main \
  --backend-mode daemon \
  --daemon-host 127.0.0.1 \
  --daemon-port 8766
```

Legacy launchers can still pass `PARAZETTEL_DATABASE_PATH` or `--database-path`. If a legacy `.db` path is supplied, Parazettel maps it to a sibling `graph.kuzu` path, which in turn places the index at a sibling `index.sqlite3`.

In daemon mode, stdio MCP launches will first try the daemon health endpoint. If the daemon is not already running, Parazettel auto-starts it in the background and then connects to it. Manual daemon startup is still available when you want explicit process control.

You can inspect or stop the managed daemon at any time:

```bash
python -m parazettel_mcp.main --daemon-status
python -m parazettel_mcp.main --stop-daemon
```

### Migrating from the Kuzu graph index

Earlier releases indexed into a Kuzu graph database (`graph.kuzu`). Kuzu was archived upstream in October 2025, so the index is now SQLite. The markdown notes are unaffected. The one-time migration script (`scripts/migrate_kuzu_to_sqlite.py`) has been retired. If you still have a Kuzu vault to convert, see [INSTALL.md, Step 7](INSTALL.md) to recover it from history (it needs the `kuzu` package).

To compare search quality across backends, `scripts/search_eval.py` provides a `generate` / `run` / `compare` harness: build a fixed query set from a frozen notes copy, capture each backend's results, and diff a candidate run against a baseline.

---

## Running Tests

```bash
uv sync --locked --extra dev
bash scripts/check.sh
```

`scripts/check.sh` is the merge gate: it runs `pytest tests -n 4 -q` with this
checkout's venv. GitHub Actions (`.github/workflows/tests.yml`) runs the same
script on Windows and Linux for every pull request and every push to `main`.
On a deployed checkout, sync with `scripts/update_deployed.ps1` instead, so the
embedding extra is kept. To run pytest directly:

```bash
.venv/bin/python -m pytest tests/ -n 4
```

`-n 4` runs the suite in parallel (~10s). Each test gets its own private
temporary SQLite index, so rebuild tests no longer need to be serialized and
`--dist loadgroup` is no longer required.

See [`docs/mcp-testing-guide.md`](docs/mcp-testing-guide.md) for a full tool-by-tool testing walkthrough using the live MCP server.

---

## Documentation

| Document | Description |
| --- | --- |
| [`docs/para-gtd-guide.md`](docs/para-gtd-guide.md) | PARA/GTD workflow — areas, projects, tasks, today view, reminders |
| [`docs/mcp-testing-guide.md`](docs/mcp-testing-guide.md) | All 36 tools with example calls and expected output |
| [`docs/project-knowledge/user/link-types-in-zettelkasten-mcp-server.md`](docs/project-knowledge/user/link-types-in-zettelkasten-mcp-server.md) | Full link type reference |
| [`docs/prompts/system/system-prompt.md`](docs/prompts/system/system-prompt.md) | System prompt for Claude |
| [`docs/prompts/chat/`](docs/prompts/chat/) | Chat prompts for knowledge workflows |

---

## ⚠️ Important Notice

**USE AT YOUR OWN RISK**: This software is experimental and provided as-is without warranty. Always back up your notes regularly.

## Credits

Fork of [zettelkasten-mcp](https://github.com/entanglr/zettelkasten-mcp) by Peter J. Herrel. GTD/PARA extensions developed with Claude.

## License

MIT License
