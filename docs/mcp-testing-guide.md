# MCP Testing Guide

A complete walkthrough of all 36 `pzk_` tools in logical execution order. Run sections in sequence — later sections reference IDs created in earlier ones.

Replace `{AREA_ID}`, `{PROJECT_ID}`, etc. with the actual IDs returned from each creation call.

---

## Before You Start

Pick the runtime mode you want to validate:

- **Direct mode**: simplest for isolated local testing. Every process can read and write the SQLite index; a cross-process write lock (`<index>.write.lock`) serializes writes, so several direct sessions are safe.
- **Daemon mode**: recommended for validating the shared-daemon setup (keeps the embedding model and reranker warm). MCP launches in daemon mode now auto-start the local daemon if needed, but you can still start it manually when you want explicit control.

Example shared-daemon startup:

```bash
python -m parazettel_mcp.main \
  --run-daemon \
  --notes-dir ./data/notes \
  --index-db-path ./data/db/index.sqlite3 \
  --daemon-host 127.0.0.1 \
  --daemon-port 8766
```

Example daemon-backed MCP facade:

```bash
python -m parazettel_mcp.main \
  --backend-mode daemon \
  --daemon-host 127.0.0.1 \
  --daemon-port 8766
```

Useful daemon lifecycle commands while testing:

```bash
python -m parazettel_mcp.main --daemon-status
python -m parazettel_mcp.main --stop-daemon
```

The daemon's `/health` endpoint (e.g. `curl http://127.0.0.1:8766/health`) also reports `index` (`backend`, `path`, `notes`, `journal_mode`) and `embeddings` (`enabled`, `model_id`, `device`, `active_device`, `vectors_stored`, `generation`) — a quick check that the index is SQLite in WAL mode and that vectors exist for roughly every note.

The daemon shuts itself down after an idle period (default 3600s) during manual testing; override the window by passing `--daemon-idle-timeout <seconds>` when starting it manually (`0` keeps it always-on).

For automated tests, continue using isolated temporary test data. Do not point integration tests at your real vault unless you intentionally want a live-vault check.

---

## Section 1 — PARA Hierarchy Setup

### `pzk_create_area`

Creates an area note (top of the PARA hierarchy).

**Call:**

```json
{
  "title": "Personal Projects",
  "content": "Personal software and creative projects.",
  "cadence": "weekly review"
}
```

**Expected output:**

```
Area created successfully with ID: {AREA_ID}
```

---

### `pzk_get_area`

Returns an area with cadence, linked projects, and per-project task counts.

**Call:**

```json
{
  "area_id": "{AREA_ID}"
}
```

**Expected output:**

```
ID: {AREA_ID}
Cadence: weekly review
Projects: 1

# Test Area

Area for MCP testing.

## Links
- has_part [[{PROJECT_ID}]]

## Projects
- Test Project (ID: {PROJECT_ID}) — 1 task(s)
```

---

### `pzk_list_areas`

Lists all area notes.

**Call:**

```json
{
  "limit": 20
}
```

**Expected output:**

```
Areas (1):

1. Personal Projects (ID: {AREA_ID})
   Cadence: weekly review

```

---

### `pzk_create_project`

Creates a top-level project linked to an area, or a subproject linked to a parent project.

**Call:**

```json
{
  "title": "Parazettel MCP",
  "content": "Build and ship the parazettel fork with PARA/GTD support.",
  "source": "transcript",
  "area_id": "{AREA_ID}",
  "outcome": "Working MCP server with full GTD workflow support",
  "deadline": "2026-04-30"
}
```

To create a subproject through the same tool, pass `parent_project_id` instead of a top-level `area_id`. The project will inherit the parent project's `area_id` automatically.

```json
{
  "title": "Project note retrieval",
  "content": "Add project-scoped context retrieval.",
  "source": "transcript",
  "parent_project_id": "{PARENT_PROJECT_ID}",
  "outcome": "Dedicated project context tool"
}
```

**Expected output:**

```
Project created successfully with ID: {PROJECT_ID}
```

---

### `pzk_create_subproject`

Creates a subproject under an existing parent project. This is the clearer user-facing path when you already know the parent project.

**Call:**

```json
{
  "parent_project_id": "{PARENT_PROJECT_ID}",
  "title": "Project note retrieval",
  "content": "Add project-scoped context retrieval.",
  "source": "transcript",
  "outcome": "Dedicated project context tool"
}
```

**Expected output:**

```
Subproject created successfully with ID: {SUBPROJECT_ID}
```

---

### `pzk_list_projects`

Lists active projects sorted by deadline.

**Call:**

```json
{
  "include_done": false,
  "limit": 20
}
```

**Expected output:**

```
Projects (1):

1. Parazettel MCP (ID: {PROJECT_ID})
   Deadline: 2026-04-30
   Outcome: Working MCP server with full GTD workflow support

```

---

### `pzk_get_project`

Returns a project with task status summary, next-task preview, parent-project context, direct subprojects, and routed notes.

**Call:**

```json
{
  "project_id": "{PROJECT_ID}"
}
```

**Expected output:**

```
ID: {PROJECT_ID}
Area ID: {AREA_ID}
Outcome: Working MCP server with full GTD workflow support
Tasks: 0 total

Next Tasks:
- None

Parent Project:
- Parent initiative (ID: {PARENT_PROJECT_ID})

Subprojects:
- None

Notes:
- None

# Parazettel MCP

Build and ship the parazettel fork with PARA/GTD support.
```

---

## Section 2 — Task Management

### `pzk_create_task`

Creates a task with the full set of optional parameters.

**Call:**

```json
{
  "title": "Write integration tests",
  "content": "Cover the full area → project → task → today view flow.",
  "project_id": "{PROJECT_ID}",
  "status": "ready",
  "due_date": "2026-03-27",
  "priority": 3,
  "energy_level": "high",
  "context": "computer",
  "estimated_minutes": 90,
  "remind_at": "2026-03-26"
}
```

**Expected output:**

```
Task created successfully: Write integration tests (ID: {TASK_ID})
```

**Verify tags were auto-applied** using `pzk_get_note {TASK_ID}` — the note should have `@computer` and `high-energy` in its Tags line.

---

### `pzk_get_note`

Retrieves a note by ID or title. Title appears once (in content), not duplicated in the header.

**Call:**

```json
{
  "identifier": "{TASK_ID}"
}
```

**Expected output:**

```
ID: {TASK_ID}
Type: task
Created: 2026-03-26T...
Updated: 2026-03-26T...
Project ID: {PROJECT_ID}
Area ID: {AREA_ID}
Tags: @computer, high-energy

# Write integration tests

Cover the full area → project → task → today view flow.

## Links
- reference [[{AREA_ID}]]
- part_of [[{PROJECT_ID}]]
```

---

### `pzk_get_notes`

Retrieves multiple notes by ID or title in one call. This is the batch companion to `pzk_get_note` when an agent needs several note bodies as working context.

Only `detail: "full"` records a retrieval for the returned notes, as with `pzk_get_notes_by_tag` and `pzk_get_project_notes`; a `summary` or `ids` batch is inspection, not a read.

**Call:**

```json
{
  "identifiers": ["{TASK_ID}", "{PROJECT_ID}"]
}
```

**Expected output:**

```
Notes retrieved (2/2):

ID: {TASK_ID}
Type: task
Created: 2026-03-26T...
Updated: 2026-03-26T...
Project ID: {PROJECT_ID}
Area ID: {AREA_ID}

# Write integration tests

Cover the full area → project → task → today view flow.

---

ID: {PROJECT_ID}
Type: project
Created: 2026-03-26T...
Updated: 2026-03-26T...
Area ID: {AREA_ID}

# Parazettel MCP

Build and ship the parazettel fork with PARA/GTD support.
```

---

### `pzk_get_notes_by_tag`

Retrieves multiple notes with an exact tag match and returns full note bodies. Use this when you know the tag you want and need more than the preview-style output from `pzk_search_notes`.

**Call:**

```json
{
  "tag": "zettelkasten",
  "limit": 10
}
```

**Expected output:**

```
Notes tagged 'zettelkasten' (1):

ID: {NOTE_ID}
Type: permanent
Created: 2026-03-26T...
Updated: 2026-03-26T...
Project ID: {PROJECT_ID}
Area ID: {AREA_ID}

# Atomic notes are the foundation of Zettelkasten

Each note contains exactly one idea.
```

---

### `pzk_note_signals`

Shows, for explicit note IDs, how each note has been used and checked: recorded retrievals (count and last time), `last_verified` with the verification record's basis, scope and self-reported verifier, and how many notes cite it now, with the latest explicit link and the latest inline mention. It is read-only: it records no retrieval and writes no file, so looking doesn't change what it reports. Titles are not resolved; pass IDs. A signal that was never recorded reads "none recorded" / "not recorded" / "none now"; one that couldn't be read reads "unavailable (reason)". Citations count distinct citing notes over the links that exist now, without area/project routing or task dependencies (`part_of`, `has_part`, `blocks`, `blocked_by`, and a `reference` or inline edge between a note and its own area or project). An inline mention's time is the citing note's last update, so it is shown as approximate. A link written by hand into `## Links` without its `<!-- created: ... -->` comment is dated when it was last indexed, so its date can be the last rebuild. Every successful response ends with a coverage line (an empty `ids` list or an error returns just its message): Obsidian reads, search, briefing and recall-hook injections are not counted, and counts recorded before `pzk_get_notes` was limited to full detail include its summary and id-list reads.

**Call:**

```json
{
  "ids": ["{NOTE_ID}"]
}
```

**Expected output:**

```
Atomic notes are the foundation of a durable Zettelkasten (ID: {NOTE_ID})
- Recorded retrievals: 3, last 2026-11-01 13:06
- Last verified: 2026-11-01; basis: RFC 9110 section 9; scope: not recorded; verifier (self-reported): km-archivist
- Citing notes: 2 now; latest explicit link 2026-10-30 09:12 from {NOTE_ID_2} (supports); latest inline mention about 2026-10-31 18:40 from {NOTE_ID_3} (approximate: that note's last update)

Coverage: recorded retrievals count pzk_get_note and full-detail reads by ...
```

---

### `pzk_get_tasks`

Queries tasks with optional filters.

**Call (all tasks):**

```json
{
  "limit": 20
}
```

**Expected output:**

```
Found 1 task(s):

1. Write integration tests (ID: {TASK_ID})
   Status: ready  Due: 2026-03-27  Priority: 3

```

**Call (filter by status):**

```json
{
  "status": "ready"
}
```

Returns the same task. Try `status="done"` — returns empty.

---

### `pzk_get_project_tasks`

Returns all tasks for a specific project. Use this when the `pzk_get_project` preview is not enough.

**Call:**

```json
{
  "project_id": "{PROJECT_ID}"
}
```

**Expected output:**

```
Tasks for project {PROJECT_ID} (1):

1. Write integration tests (ID: {TASK_ID})
   Status: ready  Due: 2026-03-27

```

---

### `pzk_get_project_notes`

Returns the full note context for non-task notes routed to a specific project. Use this after `pzk_get_project` when you need the actual note bodies, not just note titles. Subprojects are excluded from this output.

**Call:**

```json
{
  "project_id": "{PROJECT_ID}"
}
```

**Expected output:**

```
Project notes for {PROJECT_ID} (1):

ID: {NOTE_ID}
Type: permanent
Created: 2026-04-23T09:00:00
Updated: 2026-04-23T09:00:00
Project ID: {PROJECT_ID}
Area ID: {AREA_ID}

# Project Reference

Useful project context.
```

---

### `pzk_get_todays_tasks`

Returns tasks due today and overdue. Create a second task due today to verify sorting:

**Setup — create an overdue task:**

```json
{
  "title": "Overdue task",
  "content": "Past due.",
  "project_id": "{PROJECT_ID}",
  "due_date": "2026-03-25",
  "priority": 1,
  "status": "active"
}
```

**Call:**

```json
{
  "include_overdue": true
}
```

**Expected output** (sorted by priority descending):

```
Today's tasks (1):

1. Overdue task — due 2026-03-25 (ID: {OVERDUE_TASK_ID})
   Status: active
```

Note: `Write integration tests` is due tomorrow so it does not appear.

---

### `pzk_get_reminders`

Returns notes with `remind_at` on or before today.

**Call:**

```json
{
  "limit": 20
}
```

**Expected output** (the task created with `remind_at: "2026-03-26"` should appear if today ≥ 2026-03-26):

```
Reminders due (1):

1. Write integration tests (ID: {TASK_ID})
   Type: task  Remind: 2026-03-26

```

---

### `pzk_update_task`

Update any mutable field on an existing task — project assignment, due date, priority, estimated minutes, status, remind\_at, recurrence\_rule, or tags.

`pzk_update_task` is the only task update tool. Use it for both ordinary field edits and status transitions.

**Call (set a due date and priority):**

```json
{
  "task_id": "{TASK_ID}",
  "due_date": "2026-04-01",
  "priority": 3,
  "estimated_minutes": 180
}
```

**Expected output:**

```
Task {TASK_ID} updated successfully.
```

**Call (replace tags):**

```json
{
  "task_id": "{TASK_ID}",
  "tags": "review, weekly"
}
```

Passing `tags` replaces the task's existing tags with the provided list.

**Call (reassign to another project):**

```json
{
  "task_id": "{TASK_ID}",
  "parent_project_id": "{NEW_PROJECT_ID}"
}
```

Reassigning the task also updates its `area_id` to match the new project. The old `part_of` / `has_part` project links are removed and the new ones are created automatically.

**Call (complete a recurring task after editing other fields):**

```json
{
  "task_id": "{RECURRING_TASK_ID}",
  "status": "done",
  "priority": 2,
  "due_date": "2026-04-04"
}
```

For recurring tasks, non-status edits are applied first, then marking the task `done` spawns the next instance. The spawned task keeps the same title, project, area, recurrence rule, and PARA linkage.

**Call (invalid due date — error path):**

```json
{
  "task_id": "{TASK_ID}",
  "due_date": "not-a-date"
}
```

**Expected output:**

```
Invalid due_date: not-a-date. Use YYYY-MM-DD.
```

**Call (non-task note — error path):**

```json
{
  "task_id": "{KNOWLEDGE_NOTE_ID}"
}
```

**Expected output:**

```
Note {KNOWLEDGE_NOTE_ID} is not a task (type: permanent)
```

Verify the update took effect: call `pzk_get_tasks project_id="{PROJECT_ID}"` and confirm the new due date and priority values appear in the task list.

Verify the task now surfaces in `pzk_get_todays_tasks` if `due_date` was set to today.

---

## Section 3 — Knowledge Note Management

### `pzk_create_note`

Creates knowledge notes of each type. All non-area notes must include either `area_id` or `project_id`. If `project_id` is supplied, the note inherits the project's `area_id`.

**Call (permanent):**

```json
{
  "title": "Atomic notes are the foundation of Zettelkasten",
  "content": "Each note contains exactly one idea. This constraint forces clarity and enables flexible recombination.",
  "note_type": "permanent",
  "tags": "zettelkasten,methodology,atomicity",
  "source": "transcript",
  "area_id": "{AREA_ID}"
}
```

**Expected output:**

```
Note created successfully with ID: {NOTE_ID}
```

Also test `note_type` values: `fleeting`, `literature`, `structure`, `hub`.

For project-scoped knowledge notes, swap `area_id` for `project_id`. The note will inherit the project's area and get the matching structural links.

---

### `pzk_update_note`

Updates an existing note's content, metadata, and project/area routing. A title-only rename rewrites the leading H1 instead of leaving a stale heading behind. If other notes link to the renamed note via wiki-links, their title aliases are refreshed automatically without bumping those source notes' timestamps.

**Call:**

```json
{
  "note_id": "{NOTE_ID}",
  "title": "Atomic notes are the foundation of a durable Zettelkasten",
  "tags": "zettelkasten,methodology,atomicity,core-principle",
  "project_id": "{PROJECT_ID}"
}
```

Use `parent_project_id` when you want to express project routing in parent-project terms:

```json
{
  "note_id": "{NOTE_ID}",
  "parent_project_id": "{PARENT_PROJECT_ID}"
}
```

**Expected output:**

```
Note updated successfully: {NOTE_ID}
```

After actually checking a note's claim, record what was checked. `verified_basis`, `verified_scope` and `verified_by` are each optional, and are accepted only with `mark_verified: true`. The record is stored under `verification` in the note's frontmatter. A later `mark_verified: true` replaces the whole record, and `mark_verified: false` clears it with `last_verified`. `verified_by` is stored as given and shown as self-reported. Nothing else (opening, citing, searching) stamps a note.

```json
{
  "note_id": "{NOTE_ID}",
  "mark_verified": true,
  "verified_basis": "RFC 9110 section 9",
  "verified_scope": "the caching claim",
  "verified_by": "km-archivist"
}
```

---

### `pzk_create_link` — unidirectional

**Call:**

```json
{
  "source_id": "{NOTE_ID}",
  "target_id": "{PROJECT_ID}",
  "link_type": "supports",
  "description": "Atomic design principle applies to task decomposition"
}
```

**Expected output:**

```
Link created from {NOTE_ID} to {PROJECT_ID}
```

---

### `pzk_create_link` — bidirectional with part\_of

**Call:**

```json
{
  "source_id": "{TASK_ID}",
  "target_id": "{NOTE_ID}",
  "link_type": "reference",
  "bidirectional": true
}
```

**Expected output:**

```
Bidirectional link created between {TASK_ID} and {NOTE_ID}
```

---

### `pzk_remove_link`

**Call:**

```json
{
  "source_id": "{TASK_ID}",
  "target_id": "{NOTE_ID}",
  "bidirectional": true
}
```

**Expected output:**

```
Bidirectional link removed between {TASK_ID} and {NOTE_ID}
```

---

### `pzk_delete_note`

**Setup** — create a throwaway note:

```json
{
  "title": "Temporary note",
  "content": "This will be deleted.",
  "note_type": "fleeting",
  "source": "transcript",
  "area_id": "{AREA_ID}"
}
```

**Call:**

```json
{
  "note_id": "{TEMP_NOTE_ID}"
}
```

**Expected output:**

```
Note deleted successfully: {TEMP_NOTE_ID}
```

Verify deletion: `pzk_get_note {TEMP_NOTE_ID}` should return `Note not found: {TEMP_NOTE_ID}`.

**Link cleanup verification** — if any other note had an outgoing link to the deleted note, that link is automatically removed from its markdown file on deletion. Verify by calling `pzk_get_note` on any source note that linked to it — the reference should be gone.

**File already removed outside the server** — if `{TEMP_NOTE_ID}.md` was deleted by hand while the server was running, its index entry is still there until the next startup. The call removes that entry, scrubs references the same way, and starts with `Note file was already gone: {TEMP_NOTE_ID}`. A note with no file and no index entry is `Note not found`.

---

## Section 4 — Discovery and Search

### `pzk_search_notes`

**Call (by text query):**

```json
{
  "query": "atomic",
  "limit": 10
}
```

**Expected output:**

```
Found 1 matching notes:

1. Atomic notes are the foundation of Zettelkasten (ID: {NOTE_ID})
   Relevance: 1.842
   Tags: zettelkasten, methodology, atomicity, core-principle
   Created: 2026-03-26
   Match: Title: Atomic notes are the foundation of Zettelkasten

```

For a text `query`, results are ranked by the SQLite FTS5 full-text **BM25 relevance score** (porter stemming, English stopwords; digits are searchable, and query text is quoted so it can't inject FTS syntax), and each hit shows a `Relevance:` line (higher = stronger match) so a strong match is distinguishable from a weak one. The `Match:` line shows *why* the note matched and is prefixed with the field it matched — `Title: …` when the query hits the title (as above, since "atomic" is in the title) or `Content: …<snippet>…` when it hits the body. It replaces the `Preview:` line, which is only shown when there is no matched context (e.g. a tag- or type-only filter with no text query).

**Call (by note\_type):**

```json
{
  "note_type": "task",
  "limit": 10
}
```

Returns only task-type notes.

**Call (by tags):**

```json
{
  "tags": "zettelkasten"
}
```

Returns notes tagged with `zettelkasten`.
Use `pzk_get_notes_by_tag` instead when you want full note bodies rather than search previews.

**Call (combined filters):**

```json
{
  "query": "python",
  "tags": "python,javascript",
  "note_type": "task",
  "status": "ready",
  "project_id": "{PROJECT_ID}",
  "area_id": "{AREA_ID}",
  "limit": 10
}
```

All provided filters are combined with `AND`, except `tags`, which still match when any supplied tag is present.

**Call (invalid status — error path):**

```json
{
  "status": "flying"
}
```

**Expected output:**

```
Invalid status: flying. Valid: inbox, ready, scheduled, active, waiting, someday, done, cancelled, archived, evergreen
```

---

### `pzk_get_linked_notes`

**Call:**

```json
{
  "note_id": "{NOTE_ID}",
  "direction": "both"
}
```

**Expected output:**

```
Found N both linked notes for {NOTE_ID}:

1. Parazettel MCP (ID: {PROJECT_ID})
   Link type: supports
   Description: Atomic design principle applies to task decomposition

```

---

### `pzk_get_all_tags`

**Call:** *(no parameters)*

**Expected output:**

```
Found N tags:

1. @computer
2. high-energy
3. atomicity
4. core-principle
5. methodology
6. zettelkasten
...
```

Tags are sorted alphabetically.

---

### `pzk_find_similar_notes`

**Call:**

```json
{
  "note_id": "{NOTE_ID}",
  "threshold": 0.1,
  "limit": 5
}
```

**Expected output:**

```
Found N similar notes for {NOTE_ID}:

1. Some Related Note (ID: ...)
   Similarity: 0.35
   Tags: zettelkasten
   Preview: ...

```

Similarity is **content-aware**: it blends a length-aware lexical overlap of the notes' titles and content with the structural signal (shared tags and knowledge links, excluding PARA routing links). So a note can surface as similar through topical word overlap even when it shares no tags or links — which means freshly created notes with no links yet can still be matched. Returns empty only when nothing clears the `threshold`.

---

### `pzk_find_central_notes`

**Call:**

```json
{
  "limit": 10
}
```

**Expected output:**

```
Central notes in the Zettelkasten (most connected):

1. Parazettel MCP (ID: {PROJECT_ID})
   Connections: 3
   Tags: ...
   Preview: Build and ship the parazettel fork...

```

---

### `pzk_find_orphaned_notes`

Notes with no incoming or outgoing links.

**Setup** — create an area note without linking it to anything:

```json
{
  "title": "Orphaned test area",
  "content": "This area intentionally has no links.",
  "note_type": "area"
}
```

**Call:** *(no parameters)*

**Expected output:**

```
Found 1 orphaned notes:

1. Orphaned test area (ID: {ORPHAN_ID})
   Preview: # Orphaned test area  This area intentionally has no links.

```

> **Note:** Every non-area note in the test run is auto-linked by PARA routing. An area note is the simplest way to create an intentionally orphaned note for this check.

---

### `pzk_list_notes_by_date`

**Call (single day):**

```json
{
  "start_date": "2026-03-26",
  "end_date": "2026-03-26",
  "limit": 5
}
```

**Expected output:**

```
Notes created between 2026-03-26 and 2026-03-26 (showing N results):

1. Orphaned test note (ID: {ORPHAN_ID})
   Created: 2026-03-26 19:05
   Preview: # Orphaned test note  This note has no links...

```

**Call (multi-day range):**

```json
{
  "start_date": "2026-03-01",
  "end_date": "2026-03-31",
  "limit": 10
}
```

Returns all notes created during March 2026. Use a range that spans your actual note creation dates — if the vault is new, a single-day range that matches your test session is sufficient.

**Call (recently updated — use `use_updated=true`):**

```json
{
  "use_updated": true,
  "start_date": "2026-03-26",
  "limit": 10
}
```

Returns notes *updated* on or after the start date, sorted by `updated_at`. Useful for finding recently revised notes regardless of when they were created.

---

## Section 5 — Maintenance

### `pzk_rebuild_index`

Rebuilds the SQLite index from the Markdown files on disk. Use after manually editing `.md` files. A timestamped `<index>.<timestamp>.bak` backup is taken first via SQLite's online backup API (the newest `PARAZETTEL_INDEX_BACKUP_KEEP`, default 5, are kept); then the index is refilled from the files inside a single write transaction, so readers in any process keep seeing the previous index until it commits and a failure rolls back untouched. Stored embedding vectors are reused when the model and embedded text are unchanged. Because the rebuilt index contains exactly what the files declare, it also reconciles hand edits to tags/links and drops orphaned tags.

In daemon mode, rebuild runs as an explicit maintenance operation. Other chats and clients can still connect to the daemon, but normal RPC calls are rejected until the rebuild finishes.

**Call:** *(no parameters)*

**Expected output:**

```
Database index rebuilt successfully.
Backup created: {BACKUP_PATH}
Notes processed: N
Change in note count: 0
```

If any `.md` files fail to parse, they are reported (directly after the backup line) instead of being silently dropped, e.g.:

```
Database index rebuilt successfully.
Backup created: {BACKUP_PATH}
WARNING: 2 file(s) failed to parse and were skipped: broken-one.md, broken-two.md
Notes processed: N
Change in note count: 0
```

> **Note:** the `WARNING:` line only appears in **direct (in-process) mode**. In daemon-backed mode the facade can't read the skipped-file list back across the RPC boundary, so skipped files are recorded in the **daemon log** rather than the returned message. The rebuild itself still skips and reports them the same way internally.

If the index held no notes yet (e.g. a fresh vault), no backup is taken and the backup line reports `none`.

`Change in note count` will be non-zero only if `.md` files were added or removed outside the MCP server.

### `pzk_check_consistency`

Read-only audit that compares the Markdown files (the source of truth) against the SQLite index and reports the ways they can silently disagree. Unlike `pzk_rebuild_index`, it never modifies either store — run it to decide *whether* a rebuild is needed.

**Call:** *(no parameters)*

**Expected output:** a human-readable summary. When everything matches:

```
Files and index are consistent.
Files: N, Indexed: N, In sync: N
```

When there is drift, each non-empty category is listed with a capped preview of the offending note IDs:

```
Drift detected between files and index.
Files: N, Indexed: N, In sync: N

Files missing from index (1): 20260516T234131539013000
Content drift (file != index) (2): 20260101T000000000000000, 20260102T000000000000000

Run pzk_rebuild_index to reconcile.
```

The categories are: **Files missing from index** (a `{id}.md` exists on disk but no Note node is indexed), **Indexed notes with no file** (a Note node is indexed but its file is gone), **Content drift (file != index)** (both exist but the file body differs from the index), and **Unreadable files**. Run `pzk_rebuild_index` to reconcile.

### `pzk_status`

Reports whether the vault is healthy and what is running. The answer comes from the process that owns the index (the daemon in daemon mode), so it describes what a search will really use.

**Call:** *(no parameters)*

**Expected output**, healthy:

```
No problems found.

Version: 0.6.2 (commit 4b80eca)
MCP SDK: 2.3.0, Python: 3.13.12
Notes indexed: 10420
Embeddings: enabled, model fastembed:mixedbread-ai/mxbai-embed-large-v1:1024
Vectors stored: 10420
Embedding device: asked for cuda, in use: cuda
```

`in use` reads `not loaded yet` until the first semantic call loads the model.

When something is wrong the text starts with `Problems (N):` and one line per problem. The problems are: embeddings disabled on the server; notes without a vector beyond a small margin (more than 10 and more than 2% of notes); embeddings asked to run on the GPU and running on the CPU; the daemon on a different commit than this MCP server; an index that could not be read. A daemon started before this tool existed answers `Vault health could not be checked (...)`.

`pzk_briefing` shows the same problems in a `Vault health` section under its title, and shows nothing about health when there are none.

When `pzk_find_similar_to_text`, `pzk_suggest_tags` or `pzk_suggest_areas` come back empty while semantic search is off or most notes have no vector, they say so instead of reporting "nothing similar".

---

## Section 6 — AI-memory ergonomics

These tools make the vault easier to drive as persistent AI memory: one-call orientation, batch ingestion, neighborhood mapping, semantic recall, and tension surfacing.

### `pzk_briefing`

**Call:**

```json
{}
```

One call returns active projects, today's + overdue tasks, due reminders, and recently touched notes, with a `Vault health` section first when `pzk_status` would report a problem — the session-start orientation that replaces separate `pzk_list_projects` / `pzk_get_todays_tasks` / `pzk_get_reminders` / `pzk_list_notes_by_date` calls.

### `pzk_find_similar_to_text`

**Call:**

```json
{
  "text": "Atomic notes hold exactly one idea so they can be linked precisely.",
  "threshold": 0.5,
  "limit": 10
}
```

Embeds arbitrary text (no existing note needed) and returns notes by calibrated cosine similarity (0–1), highest first — use it to check a *draft* for near-duplicates before creating. Phrase the query as a full claim, not keywords. Requires embeddings enabled; otherwise fall back to `pzk_search_notes`. The result ends with a calibrated verdict (low top score ≈ novel; high ≈ same topic — confirm same atomic claim before folding).

### `pzk_get_neighborhood`

**Call:**

```json
{
  "note_id": "{NOTE_ID}",
  "depth": 2,
  "max_nodes": 25,
  "include_routing": false
}
```

Maps the knowledge-link neighborhood around a note, grouped by hop distance (includes inline prose refs). Each entry names the note it was reached from (`via`) and every edge between the two, with the stored link description when there is one. Neighbors are visited in note-ID order, so the output is stable. PARA routing links (`part_of`/`has_part`/`blocks`, a note's plain reference to its own area, a note's inline `[[id]]` to its own area or project, and an area's or project's inline `[[id]]` to a note filed under it, such as a lane map naming its members) are not traversed; the center's own routing neighbors are listed once under "Routing (not expanded)", with an inline edge still shown in the label. That list shares the `max_nodes` budget with the map (linked notes fill it first), and whatever doesn't fit is counted on a "… N more" line. A typed link to the area (`supports`, `extends`, ...) is knowledge and is followed. The header counts both: "N connected, M routing". Pass `include_routing: true` to traverse them too. Use for synthesis ("what do I know around X?") instead of chaining `pzk_get_linked_notes` calls.

### `pzk_find_tensions`

**Call:**

```json
{
  "note_id": "{NOTE_ID}",
  "limit": 8
}
```

Returns same-topic notes **not yet linked** to the given note, framed for a fold / link / contradict judgment. Run after creating or substantially updating a note: similarity finds same-topic, so a duplicate and a counter-claim look alike — you judge each and act (`pzk_update_note` to fold, `pzk_create_link` with the judged relation, or leave it).

When the server has no embeddings, `pzk_find_tensions` and `pzk_find_similar_notes` compare shared words, tags and links instead. Their output then starts with `Semantic search is off: embeddings are disabled on the server. Notes were compared by shared words, tags and links only...`, `pzk_find_similar_notes` leaves out its `Verdict:` line (its thresholds are for semantic scores), and an empty result adds that it does not mean nothing similar exists. When embeddings are on but most notes have no vector, the output starts with `Semantic search covers only N of M notes...`.

### `pzk_ingest_batch`

**Call:**

```json
{
  "notes": [
    {"title": "Spaced repetition fights forgetting", "content": "...", "area_id": "{AREA_ID}"},
    {"title": "Active recall beats re-reading", "content": "...", "area_id": "{AREA_ID}"}
  ],
  "links": [
    {"source": "#0", "target": "#1", "type": "related"}
  ],
  "tasks": [],
  "default_source": "chat"
}
```

Creates many notes, links, and tasks in one call — links reference notes by position (`#0`, `#1`, …) or real IDs. Each note passes the same dedup probe as `pzk_create_note`; by default (`on_duplicate="flag"`) a likely duplicate is still created and flagged in a "Duplicate review" section for you to fold or link. Pass `on_duplicate="skip"` for unattended pipelines (the duplicate is not created and its references attach to the existing note).

---

## Quick Reference

| Tool | Required params | Key optional params |
| --- | --- | --- |
| `pzk_create_area` | title, content | cadence, tags |
| `pzk_get_area` | area\_id | — |
| `pzk_list_areas` | — | limit |
| `pzk_create_project` | title, content, source, area\_id or parent\_project\_id | outcome, deadline, tags |
| `pzk_create_subproject` | parent\_project\_id, title, content, source | outcome, deadline, tags |
| `pzk_list_projects` | — | include\_done, limit |
| `pzk_get_project` | project\_id | — |
| `pzk_get_project_notes` | project\_id | limit |
| `pzk_get_project_tasks` | project\_id | status, limit |
| `pzk_create_task` | title, content, project\_id | status, due\_date, priority, energy\_level, context, remind\_at, recurrence\_rule |
| `pzk_update_task` | task\_id | project\_id, parent\_project\_id, due\_date, priority, status, remind\_at, estimated\_minutes, recurrence\_rule, tags |
| `pzk_get_tasks` | — | status, project\_id, due\_date, overdue\_only, priority, limit |
| `pzk_get_todays_tasks` | — | include\_overdue |
| `pzk_get_reminders` | — | limit |
| `pzk_create_note` | title, content | note\_type, source, area\_id, project\_id, tags |
| `pzk_get_note` | identifier | — |
| `pzk_update_note` | note\_id | title, content, note\_type, tags, status, project\_id, parent\_project\_id, area\_id |
| `pzk_delete_note` | note\_id | — |
| `pzk_create_link` | source\_id, target\_id | link\_type, description, bidirectional |
| `pzk_remove_link` | source\_id, target\_id | bidirectional |
| `pzk_search_notes` | — | query, tags, note\_type, status, project\_id, area\_id, limit |
| `pzk_get_linked_notes` | note\_id | direction |
| `pzk_get_all_tags` | — | — |
| `pzk_find_similar_notes` | note\_id | threshold, limit |
| `pzk_find_central_notes` | — | limit |
| `pzk_find_orphaned_notes` | — | — |
| `pzk_list_notes_by_date` | — | start\_date, end\_date, use\_updated, limit |
| `pzk_rebuild_index` | — | — |
| `pzk_check_consistency` | — | — |
| `pzk_status` | — | — |
| `pzk_get_notes` | identifiers | detail |
| `pzk_get_notes_by_tag` | tag | limit, detail |
| `pzk_note_signals` | ids | — |
| `pzk_briefing` | — | — |
| `pzk_find_similar_to_text` | text | threshold, limit |
| `pzk_get_neighborhood` | note\_id | depth, max\_nodes, include\_routing |
| `pzk_find_tensions` | note\_id | limit |
| `pzk_ingest_batch` | one of notes/links/tasks | default\_project\_id, default\_area\_id, default\_source, on\_duplicate |
