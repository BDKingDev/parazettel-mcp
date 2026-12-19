# Version History

## v0.6.3 (Current Release)

**Release Date:** 2026-12-19

Vault health visible from inside MCP, and similarity tools that say when their answer is not semantic.

- **New `pzk_status`.** One call reports whether the vault is healthy and what is running: any problem first, then version, commit, MCP SDK, notes indexed, vectors stored and the embedding device asked for and in use. The answer comes from the process that owns the index.
- **`pzk_briefing` shows vault health only when something is wrong**: embeddings disabled on the server, notes without vectors (more than 10 and more than 2% of notes), a GPU install running on the CPU, the daemon on a different commit than the MCP server, or an unreadable index. When semantic search is unusable its closing advice points at `pzk_search_notes`.
- **An empty semantic result no longer reads as "nothing similar" when semantic search is not working.** `pzk_find_similar_to_text`, `pzk_suggest_tags` and `pzk_suggest_areas` say that embeddings are disabled, or that most notes have no vector, and name the fallback tool. They ask the backend: `pzk_suggest_tags` and `pzk_suggest_areas` used to read the MCP server process's own setting, which can differ from the daemon's.
- **`pzk_find_similar_notes` and `pzk_find_tensions` say when their result is not semantic.** Without embeddings on the server they compare shared words, tags and links, and the output used to look the same, down to a `Verdict:` line calibrated for semantic scores. The output now starts with the reason, `pzk_find_similar_notes` drops the verdict, and an empty result adds that it does not mean nothing similar exists. With embeddings on but most notes lacking a vector, both say how many notes are covered.
- A daemon started before this version cannot answer the status call: `pzk_status` says so, and the semantic tools behave as before, until it is restarted.

## v0.6.2

**Release Date:** 2026-12-19

GPU embeddings fixed, the embedding device visible in `/health`, stale-index deletes, and a dedup confirm that survives a daemon without a reranker.

- **GPU embeddings run on the GPU again.** The `embeddings-lite-gpu` extra listed the CUDA 12 runtime wheels by hand while `onnxruntime-gpu` (1.27 in the lock) had moved to CUDA 13. onnxruntime could not load its CUDA provider and ran on the CPU without an error, so `PARAZETTEL_EMBEDDING_DEVICE=cuda` installs were embedding on the CPU. The extra is now `onnxruntime-gpu[cuda,cudnn]`, which pulls the wheels that onnxruntime build needs (onnxruntime-gpu 1.32 with CUDA 13 in the lock). Measured with `mxbai-embed-large-v1` on an RTX 3060 Ti: 7 ms per note against 209 ms, 9 ms per query against 141 ms. Stored vectors stay valid (GPU and CPU vectors agree to 4e-5). Re-sync with `scripts/update_deployed.ps1`; the GPU driver must support CUDA 13.
- **`/health` shows the embedding device in use.** `embeddings.device` is the device asked for and `embeddings.active_device` the one the model is really on (null until the model first loads). The provider logs a warning when it was asked for `cuda` and landed on the CPU.
- **`PARAZETTEL_EMBEDDING_DEVICE=cpu` means the CPU.** With the fastembed provider and a GPU onnxruntime build, a `cpu` device passed no provider list, and fastembed then tries CUDA first. It now asks for the CPU provider only.
- **`update_deployed.ps1` checks that CUDA really loads.** It used to pass when `CUDAExecutionProvider` was merely listed. onnxruntime lists it whenever the GPU build is installed, and silently runs on the CPU when the CUDA runtime DLLs it was built for are missing. The script now loads the provider DLL and warns, before and after the restart, when it cannot.
- **Dedup works on a sentence-transformers-only install.** With the `embeddings` extra but no `fastembed`, the dedup cross-encoder is turned off with one warning per process and duplicate candidates are reported unconfirmed, instead of every near-duplicate create failing. Unconfirmed candidates mean more creates are refused as duplicates; `check_duplicates=false` on the call overrides one.
- **New `PARAZETTEL_DEDUP_RERANK_MODEL`** sets the confirm model; empty turns the confirm off with no warning. The duplicate score threshold is calibrated for the default model.
- **The daemon decides whether candidates are confirmed.** A client with the confirm on, talking to a daemon that has it off (or has no `fastembed`), used to get an error on every near-duplicate create. It now gets the unconfirmed candidates and one warning. A client can still turn the confirm off for itself.
- **A broken `fastembed` says so.** When `fastembed` is installed but its cross-encoder won't import, the error names the import failure instead of telling you to install it.
- **`pzk_delete_note` clears a note whose file was removed outside Parazettel.** Such a note kept its index entry and its incoming references until the next startup rebuild, and the tool answered "not found". It now removes the entry, scrubs the references the usual way and starts its reply with `Note file was already gone:`. An id with neither a file nor an index entry is still `Note not found`.
- **Area refusal wording.** When notes are still filed under an area that has neither a file nor an index entry, the refusal says the area no longer exists instead of naming it as if it did.
- **`pzk_note_signals` tells a file that can't be read from one that doesn't parse**, in its header and its `Last verified` line.
- **The `migration` extra is removed.** It only installed SQLAlchemy for the SQLAlchemy → Kuzu migration script, which was deleted in 69d364a (its models went in e77c847), so nothing has imported SQLAlchemy since. `pip install parazettel-mcp[migration]` now warns about the unknown extra and installs the package without it; `uv sync --extra migration` is an error. The stale `setup.py` no longer lists SQLAlchemy either.

## v0.6.1

**Release Date:** 2026-12-19

Operational additions; no change to notes, tools or the index.

- **A server failure logs its cause.** The stdio server fails with an exception group whose message names no cause ("unhandled errors in a TaskGroup"); that message used to be the whole log line. The full traceback is now logged under `Error running server`.
- **`/health` and `--daemon-status` report what is running** — `mcp_sdk`, `python` and `commit` (the commit the daemon started on), next to the package version. `--daemon-status` says when the checkout has moved past the running daemon, i.e. when a restart is needed.
- **`scripts/update_deployed.ps1`** — re-syncs a deployed Windows checkout after a pull: keeps every extra the venv already has (a bare `uv sync --extra dev` uninstalls the embedding backend), stops the daemon and this checkout's facades first (they lock the venv's DLLs, and a sync fails half-way otherwise), verifies the venv, restarts the daemon and checks `/health`. `-DryRun` previews. `scripts/installed_extras.py` is the extras detection, usable on POSIX too.
- **CI** — `.github/workflows/tests.yml` runs `scripts/check.sh` (the test suite) on Windows and Linux for every pull request and push to `main`. Dependabot now also tracks the workflow's actions.

## v0.6.0

**Release Date:** 2026-12-19

Everything merged to `main` after v0.5.1.1.

### Runtime: MCP Python SDK 2, Python 3.11

- **Requires `mcp[cli]>=2.3.0,<3` and Python 3.11+.** An existing checkout must re-run `uv sync` with its extras and restart the daemon; a venv left on SDK 1.x keeps the old behaviour below.
- **An unknown request no longer kills the stdio server.** SDK 1.x validated every inbound message against a closed request union, so a method it did not know (a client capability probe such as `server/discover`, before or after `initialize`) ended the process without a reply and the client saw "Connection closed". SDK 2 answers `-32601 Method not found` and carries on. `tests/test_stdio_unknown_method.py` pins this at the process boundary.

### Highlights

- **New `pzk_note_signals` tool** — read-only usage and verification evidence for explicit note IDs (recorded retrievals, last verification with its basis, current citing notes), without counting the look. `pzk_update_note(mark_verified=true)` can now record the basis, scope and self-reported verifier. `pzk_get_notes` records a retrieval only for `detail="full"`; earlier counts also include its summary and id-list reads.
- **Search ranks by BM25 relevance.** `pzk_search_notes` now orders text results by the full-text index's own relevance score (Kuzu FTS at the time; SQLite FTS5 since the storage change below) (lexical hits act only as a tiebreaker) instead of a substring heuristic that flattened most matches to a constant. Results surface a `Relevance:` score and a `Match:` context line.
- **`pzk_rebuild_index` rebuilt for safety.** Under Kuzu it built a fresh index into a temporary database and atomically swapped it in (no in-place clear), fixing a Kuzu bulk-delete segfault on large graphs; on SQLite it backs up the index and refills it in one transaction that rolls back on failure. It reports unparseable/skipped files instead of dropping them silently, and reliably drops orphaned tag nodes. The pre-rebuild backup no longer races the open DB on Windows (WinError 33).
- **New `pzk_check_consistency` tool** — read-only audit of file-vs-index drift (missing-from-index, missing-from-files, content drift). `31` MCP tools total.
- **`pzk_get_all_tags` is edge-derived** — returns only tags actually in use across the vault (via `HAS_TAG` edges), so orphaned tag nodes never surface.
- **`pzk_find_similar_notes` is content-aware** — blends length-aware lexical overlap of title/content with the structural tag/link signal (excluding PARA routing links), so notes with no shared tags or links can still match.
- **Area reference link syncs on re-route** — changing a note's `area_id` (directly or via project) now rewrites its `## Links` area reference to match.
- **Actionable daemon-down errors** — the daemon-unavailable message now includes an absolute, runnable command to start the daemon.

### AI memory: link integrity, retrieval ergonomics, bidirectional membership

This batch turns the vault from a search index into durable AI memory. Brings the total to **36 MCP tools**.

- **Inline `[[id]]` prose links are first-class** — a wiki-link in a note body (outside `## Links`) is indexed as an `inline` graph edge, scrubbed on delete (leaving readable alias/title text), alias-refreshed on rename, and reported as a dangling ref by `pzk_check_consistency`. Every form is handled (`[[id]]`, `[[id|alias]]`, `[[id#fragment]]`, `[[id.md]]`).
- **Hand-edited `## Links` is honored** — passing content with a `## Links` section to `pzk_update_note` reconciles its entries into the graph (adds/removes links, honors description edits) instead of silently discarding them; routing-derived links are preserved so an edit can't de-route a note. Content with no `## Links` heading leaves links untouched.
- **Durable link timestamps** — a link's `created_at` persists in markdown (invisible HTML comment) and survives a full `pzk_rebuild_index`.
- **Bidirectional PARA membership in both layers** — every routed note carries `part_of` to its container, and the container's markdown carries a materialized `has_part` counter link per member (areas as well as projects). Note embeddings strip the `## Links` section so a large membership list never pollutes a container's semantic vector. `scripts/backfill_counter_links.py` upgrades an existing vault.
- **New AI-ergonomics tools** — `pzk_briefing` (one-call session orientation), `pzk_ingest_batch` (notes + links + tasks in one call with `#N` cross-refs and a per-note dedup gate that flags rather than auto-folds), `pzk_get_neighborhood` (hop-grouped graph map), `pzk_find_tensions` (unlinked same-topic notes framed for fold/link/contradict).
- **Calibrated, AI-friendly output** — the MCP server ships an operating-instructions block (full-claim queries, score calibration, never-guess-IDs, tag reuse); search/similarity results carry a calibrated verdict line; heavy readers accept `detail=ids|summary|full`; not-found errors give did-you-mean recovery; results never truncate silently.
- **Memory primitives** — new `origin` (provenance) and `last_verified` note fields; graph-side retrieval signals (`hit_count`, `last_retrieved_at`) carried across rebuilds; tags normalized on every write (lowercase-hyphenated, `@` GTD prefix preserved).
- **Reliability** — daemon auto-start serialized with an OS file lock (kills the double-spawn read-only race); `delete()` is resilient to unparseable notes; test suite parallelized (~5.5 min → ~2 min) via a session-scoped template DB and a serialized rebuild group.

### Storage: the index moves from Kuzu to SQLite

Kuzu was archived upstream in October 2025 (final release 0.11.3), so the index is now SQLite (stdlib `sqlite3`, WAL mode). Markdown files remain the source of truth; the index rebuilds from them.

- **New index path** — `PARAZETTEL_INDEX_DB_PATH` / `--index-db-path`, default `data/db/index.sqlite3`. `PARAZETTEL_GRAPH_DB_PATH` / `--graph-db-path` are deprecated but still honoured (a `*.kuzu` value places the index at a sibling `index.sqlite3`; never the Kuzu file itself), so existing configs keep working. `PARAZETTEL_DATABASE_PATH` mapping is unchanged.
- **Migration (one-time; the script has since been retired — see INSTALL.md, Step 7 to recover it)** — with the daemon and all Claude sessions stopped, `scripts/migrate_kuzu_to_sqlite.py` opened `graph.kuzu` read-only, rebuilt from markdown, imported retrieval signals and existing vectors, embedded notes that had none, verified against Kuzu and `check_consistency`, and wrote a `kuzu_export.<ts>.json` audit export (`--reembed`, `--force`, `--accept-differences`, `--export-signals-back`). Rollback = previous release + the untouched `graph.kuzu`. The `kuzu` dependency has been removed.
- **No more read-only mode** — every MCP process (each Claude session) can read and write. A cross-process write lock (`<index>.write.lock`) serializes writes so concurrent sessions can't lose each other's markdown edits. The daemon is no longer needed for correctness; it still keeps the embedding model and reranker warm.
- **Full-text search on FTS5** — porter stemming and the same English stopword list; digits are now searchable; query text is quoted so it can't inject FTS syntax. BM25 stays higher-is-better.
- **Exact vector search** — float32 vectors searched brute-force (cosine/l2/dotproduct via numpy, now a core dependency); no HNSW index or `PendingEmbedding` table. A note matches on the closer of its doc and title vectors.
- **Faster rebuilds** — a rebuild reuses each stored vector whose model and embedded text are unchanged, and runs in one write transaction (readers see the old index until commit). Backups use SQLite's online backup API; `PARAZETTEL_INDEX_BACKUP_KEEP` (default 5) bounds them.
- **New settings** — `PARAZETTEL_INDEX_BACKUP_KEEP`, `PARAZETTEL_SQLITE_BUSY_TIMEOUT_MS` (default 10000), `PARAZETTEL_DEDUP_MIN_BM25` (default 1.5). `PARAZETTEL_KUZU_BUFFER_POOL_BYTES` is removed (ignored with a warning).
- **`/health` embedding status** — the daemon health payload now includes `index` (`backend`, `path`, `notes`, `journal_mode`) and `embeddings` (`enabled`, `model_id`, `vectors_stored`, `generation`).
- **`scripts/search_eval.py`** — `generate` / `run` / `compare` harness for measuring search quality across backends.
- **Fixed:** a note's vector no longer changes after a rebuild — create and rebuild now embed the same file body.
- **Tests** — `pytest -n 4` is enough (~10s); `--dist loadgroup` is no longer needed because rebuild tests aren't serialized.

## v0.5.1.1

**Release Date:** 2026-05-11

### Highlights

- `get_tasks()` now hides `done` and `archived` tasks by default
- explicit status filters still allow direct retrieval of `done` and `archived` tasks
- runtime version resolution now prefers the local source checkout version during active development

## v0.5.1

**Release Date:** 2026-05-08

### Highlights

- Kuzu graph database is now the primary runtime index
- new local daemon backend for multi-chat use
- stdio MCP facade can proxy through the daemon instead of opening the DB directly
- direct mode still exists for development, tests, and simple single-chat runs
- shared daemon mode restores safe multi-chat write behavior by giving one process sole graph DB ownership

### Features

- `30` MCP tools for note, task, project, and area workflows
- dual storage: Markdown files as source of truth plus Kuzu graph index
- Kuzu full-text search and graph-backed filtering
- batch note retrieval with `pzk_get_notes`
- tag-based retrieval with `pzk_get_notes_by_tag`
- project context retrieval with `pzk_get_project_notes`
- subproject support with `parent_project_id` and `pzk_create_subproject`
- project summaries with parent/subproject context
- rebuild-time graph backup and migration tooling for SQLite-era vaults

### Runtime and Storage Changes

- primary storage path is now `PARAZETTEL_GRAPH_DB_PATH`
- `PARAZETTEL_DATABASE_PATH` and `--database-path` remain as compatibility inputs
- direct cross-process graph DB ownership is no longer the recommended multi-chat setup
- recommended multi-chat runtime is:
  - one shared local daemon
  - one or more MCP facades configured with `PARAZETTEL_BACKEND_MODE=daemon`

### Documentation Changes

- README updated for daemon-backed multi-chat setup
- INSTALL and QUICKSTART updated for graph DB + daemon runtime
- MCP testing guide updated to reflect current project/subproject and graph behavior

## v0.4.0

### Highlights

- first major Parazettel-branded release
- GTD/PARA features became first-class
- plugin/docs packaging matured significantly

### Features

- note, task, project, and area management through MCP
- recurring tasks
- semantic link graph
- project and area routing
- plugin hooks and extraction workflows

### Historical Note

This release still assumed the older SQLite-era runtime model and did not yet include the daemon-backed multi-chat fix.

## v0.3.0

- status field on notes
- task management with priorities and energy levels
- project and area routing
- reminders

## v0.2.0

- semantic link types
- full-text search
- graph similarity operations

## v0.1.0

- basic Zettelkasten note creation
- Markdown-backed notes with indexed retrieval
- simple tags and search
- forked from `zettelkasten-mcp`
