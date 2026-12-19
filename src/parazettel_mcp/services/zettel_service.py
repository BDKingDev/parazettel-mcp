"""Service layer for Zettelkasten operations."""

import datetime
import logging
import re
import threading
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Set, Tuple

from parazettel_mcp.config import config
from parazettel_mcp.runtime_info import RUNTIME_INFO
from parazettel_mcp.services.reranker import (
    RerankerNotConfiguredError,
    build_reranker,
)
from parazettel_mcp.models.schema import (
    Link,
    LinkType,
    Note,
    NoteSource,
    NoteStatus,
    NoteType,
    Tag,
    normalize_tag,
)
from parazettel_mcp.storage.file_lock import file_lock
from parazettel_mcp.storage.note_repository import (
    WIKI_TARGET_SUFFIX,
    NoteRepository,
    has_links_heading,
    text_before_links_section,
)

logger = logging.getLogger(__name__)
_UNSET = object()
# Frontmatter key (in note.metadata) of the record written by an explicit
# "mark verified": its date, basis, scope and the self-reported verifier.
VERIFICATION_KEY = "verification"
# Why a note's file gave no note, by the ``reason`` get_note_signals reports for
# an ``unreadable`` entry. One wording for the service's error and the tool's
# header.
UNREADABLE_NOTE_REASONS = {
    "read_failed": "its file couldn't be read",
    "parse_failed": "its file doesn't parse",
}
# How long a write waits for another process's write to finish. Generous: a full
# rebuild of a large vault (re-embedding on CPU) can hold the lock for minutes.
_WRITE_LOCK_TIMEOUT_SECONDS = 600.0
_INVERSE_LINK_TYPES = {
    LinkType.REFERENCE: LinkType.REFERENCE,
    LinkType.EXTENDS: LinkType.EXTENDED_BY,
    LinkType.EXTENDED_BY: LinkType.EXTENDS,
    LinkType.REFINES: LinkType.REFINED_BY,
    LinkType.REFINED_BY: LinkType.REFINES,
    LinkType.CONTRADICTS: LinkType.CONTRADICTED_BY,
    LinkType.CONTRADICTED_BY: LinkType.CONTRADICTS,
    LinkType.QUESTIONS: LinkType.QUESTIONED_BY,
    LinkType.QUESTIONED_BY: LinkType.QUESTIONS,
    LinkType.SUPPORTS: LinkType.SUPPORTED_BY,
    LinkType.SUPPORTED_BY: LinkType.SUPPORTS,
    LinkType.RELATED: LinkType.RELATED,
    LinkType.PART_OF: LinkType.HAS_PART,
    LinkType.HAS_PART: LinkType.PART_OF,
    LinkType.BLOCKS: LinkType.BLOCKED_BY,
    LinkType.BLOCKED_BY: LinkType.BLOCKS,
}


class ZettelService:
    """Service for managing Zettelkasten notes."""

    def __init__(self, repository: Optional[NoteRepository] = None):
        """Initialize the service."""
        self.repository = repository or NoteRepository()
        # One write lock serializes ALL mutating operations — within this process
        # (the daemon dispatches RPC calls on separate threads) AND across
        # processes (every Claude session can open the vault directly). Writes
        # are markdown read-modify-writes (e.g. adding a counter-link to a hub
        # note), so two writers interleaving would lose one update even though
        # the index itself stays consistent. A reentrant lock lets a mutator call
        # another mutator (e.g. update_task -> update_task_status, or a routing
        # helper that also rewrites the parent) without self-deadlocking, and it
        # blocks (queues) rather than failing, so overlapping callers run in turn.
        self._write_lock = threading.RLock()
        # Nesting depth of _write_locked on the thread holding _write_lock; the
        # cross-process lock is taken only by the outermost level. Only read or
        # written while _write_lock is held, so it needs no lock of its own.
        self._write_depth = 0
        # The dedup cross-encoder lives HERE, in the data-owning service, not in
        # every per-session facade. In daemon mode that means it is built once and
        # the facade reaches it over RPC (:meth:`rerank`) instead of importing
        # fastembed itself — a facade that imports fastembed's C-extensions on its
        # worker thread deadlocks on the Windows loader lock. Built cheaply here
        # (no model load); loaded eagerly on the main thread in :meth:`initialize`.
        self._reranker = build_reranker(config)
        # initialize() is idempotent: the daemon calls it AND SearchService.initialize
        # forwards to the same shared instance, so the pre-warm must run once only.
        self._initialized = False

    @contextmanager
    def _write_locked(self) -> Iterator[None]:
        """Serialize a mutating operation against all other writers.

        Held across the whole read-modify-write (and any nested mutators) so a
        note's get -> mutate -> update can't interleave with another writer in
        this process or any other. Callers block until the lock is free rather
        than erroring (a cross-process wait longer than the timeout raises).
        """
        with self._write_lock:
            if self._write_depth > 0:
                self._write_depth += 1
                try:
                    yield
                finally:
                    self._write_depth -= 1
                return
            with file_lock(
                self.repository.write_lock_path, timeout=_WRITE_LOCK_TIMEOUT_SECONDS
            ):
                self._write_depth = 1
                try:
                    yield
                finally:
                    self._write_depth = 0

    def initialize(self) -> None:
        """Initialize the service and dependencies (idempotent).

        The repository is initialized in its constructor; the only work here is
        pre-warming the dedup reranker on THIS (startup) thread. Guarded so the
        daemon's call and SearchService's forwarded call don't pre-warm twice.
        """
        if self._initialized:
            return
        self._initialized = True
        self._prewarm_reranker()

    def _prewarm_reranker(self) -> None:
        """Load the dedup cross-encoder eagerly, on the startup/main thread.

        Must run on the main thread, before the daemon spawns request-handler
        threads (or, in direct mode, before the facade's asyncio loop starts):
        fastembed's C-extension import deadlocks on the Windows loader lock when
        it first runs on a worker thread of an already-multi-threaded process.
        No-op when the reranker is disabled; never raises (a failed pre-warm logs
        and leaves the lazy load as a fallback).
        """
        if self._reranker is None:
            return
        prewarm = getattr(self._reranker, "prewarm", None)
        if prewarm is None:  # a provider without eager-load support
            return
        started = time.perf_counter()
        logger.info("dedup reranker: pre-warming model on startup thread...")
        # FastEmbedReranker.prewarm() already swallows its own errors, but an
        # alternate RerankerProvider (or a test double) might not — and a raise
        # here would abort daemon startup with _initialized already flipped, so
        # honour the "never raises" contract for ANY provider.
        try:
            warmed = prewarm()
        except BaseException as exc:  # noqa: BLE001 - startup must survive a bad pre-warm
            logger.warning(
                "dedup reranker: pre-warm raised (%s) — falling back to lazy load",
                exc,
            )
            return
        if warmed:
            logger.info(
                "dedup reranker: pre-warm complete in %.2fs",
                time.perf_counter() - started,
            )

    def rerank(self, query: str, documents: List[str]) -> List[float]:
        """Score each document against *query* with the dedup cross-encoder.

        The reranker is owned by this service so the heavy model loads ONCE in
        this process (pre-warmed on the main thread). In daemon mode the facade
        invokes this over RPC instead of importing fastembed itself. Raises
        :class:`RerankerNotConfiguredError` when this service runs without a
        reranker (the caller keeps its candidates unconfirmed), and
        :class:`RerankerError` when the load/scoring fails — the caller
        surfaces that loudly rather than silently degrading dedup.
        """
        if self._reranker is None:
            raise RerankerNotConfiguredError(
                "dedup reranker is not configured on this server: embeddings "
                "are disabled, PARAZETTEL_DEDUP_RERANK_MODEL is empty, or "
                "fastembed is not installed"
            )
        return self._reranker.score(query, list(documents))

    @staticmethod
    def _normalize_tags(tags: Optional[List[str]]) -> List[Tag]:
        """Normalize and de-duplicate a raw tag list into Tag objects.

        All tag writes funnel through here so the vault converges on one
        canonical spelling per tag (see :func:`normalize_tag`) instead of
        accumulating case/separator variants.
        """
        normalized: List[Tag] = []
        seen: Set[str] = set()
        for raw in tags or []:
            name = normalize_tag(raw)
            if not name or name in seen:
                continue
            seen.add(name)
            normalized.append(Tag(name=name))
        return normalized

    def close(self) -> None:
        """Release resources held by the service."""
        self.repository.close()

    def _get_area_for_routing(self, area_id: str) -> Note:
        """Return a validated area note for PARA routing."""
        area = self.repository.get(area_id)
        if not area:
            raise ValueError(f"Area note with ID {area_id} not found")
        if area.note_type != NoteType.AREA:
            raise ValueError(
                f"Note {area_id} is not an area (type: {area.note_type.value})"
            )
        return area

    def _get_project_for_routing(self, project_id: str) -> Note:
        """Return a validated project note for PARA routing."""
        project = self.repository.get(project_id)
        if not project:
            raise ValueError(f"Project note with ID {project_id} not found")
        if project.note_type != NoteType.PROJECT:
            raise ValueError(
                f"Note {project_id} is not a project (type: {project.note_type.value})"
            )
        return project

    def _seed_routing_links(self, note: Note, parent_id: Optional[str] = None) -> Note:
        """Attach stable routing links before the first file write."""
        if note.area_id and note.note_type != NoteType.AREA and note.area_id != note.id:
            note.add_link(note.area_id, LinkType.REFERENCE)
        if parent_id:
            note.add_link(parent_id, LinkType.PART_OF)
        return note

    def _routing_link_keys(self, note: Note) -> List[Tuple[str, LinkType]]:
        """The (target_id, link_type) routing links a note must carry given its
        current frontmatter routing.

        These are generated from ``area_id``/``project_id`` — not free-form — so
        they are the canonical set to seed at create and to preserve across a
        ``## Links`` reconciliation. A non-area note references its area and is
        ``part_of`` its container (its project, else the area); a project routed
        under a parent project is additionally ``part_of`` its inherited area.
        """
        if note.note_type == NoteType.AREA:
            return []
        keys: List[Tuple[str, LinkType]] = []
        if note.area_id and note.area_id != note.id:
            keys.append((note.area_id, LinkType.REFERENCE))
        container = note.project_id or note.area_id
        if container and container != note.id:
            keys.append((container, LinkType.PART_OF))
        if (
            note.note_type == NoteType.PROJECT
            and note.project_id
            and note.area_id
            and note.area_id != note.id
        ):
            keys.append((note.area_id, LinkType.PART_OF))
        return keys

    def _ensure_parent_has_part_link(self, parent_id: Optional[str], child_id: str) -> None:
        """Update the parent note once so it reflects the child relationship.

        Serialized by the global write lock (reentrant, so this is safe whether
        or not the caller already holds it) so the parent's HAS_PART
        read-modify-write isn't clobbered by a concurrent writer.
        """
        if not parent_id:
            return
        with self._write_locked():
            parent = self.repository.get(parent_id)
            if not parent:
                raise ValueError(f"Parent note with ID {parent_id} not found")
            if any(
                link.target_id == child_id and link.link_type == LinkType.HAS_PART
                for link in parent.links
            ):
                return
            parent.add_link(child_id, LinkType.HAS_PART)
            self.repository.update(parent)

    def _sync_part_of_link(
        self, note_id: str, previous_parent_id: Optional[str], parent_id: Optional[str]
    ) -> Note:
        """Synchronize PART_OF/HAS_PART links with the note's current parent routing.

        The counter HAS_PART link is materialized in the parent's markdown for
        BOTH project and area parents, so reading the container's file shows
        every member. (Large areas get long ## Links sections by design — the
        owner prefers file-visible membership; embeddings strip the links
        section so the list never pollutes the area's semantic vector.)
        """
        note = self.repository.get(note_id)
        if not note:
            raise ValueError(f"Note with ID {note_id} not found")

        if previous_parent_id and previous_parent_id != parent_id:
            note.remove_link(previous_parent_id, LinkType.PART_OF)
            note = self.repository.update(note)
            previous_parent = self.repository.get(previous_parent_id)
            if previous_parent:
                previous_parent.remove_link(note.id, LinkType.HAS_PART)
                self.repository.update(previous_parent)

        if parent_id and previous_parent_id != parent_id:
            note, _ = self._create_link_locked(
                note.id, parent_id, LinkType.PART_OF, bidirectional=True
            )
        return note

    def _sync_project_area_links(
        self, note_id: str, previous_area_id: Optional[str], area_id: Optional[str]
    ) -> Note:
        """Synchronize REFERENCE/PART_OF area links for project notes after routing changes."""
        note = self.repository.get(note_id)
        if not note:
            raise ValueError(f"Note with ID {note_id} not found")

        if previous_area_id and previous_area_id != area_id:
            note.remove_link(previous_area_id, LinkType.REFERENCE)
            note.remove_link(previous_area_id, LinkType.PART_OF)
            note = self.repository.update(note)
            previous_area = self.repository.get(previous_area_id)
            if previous_area:
                previous_area.remove_link(note.id, LinkType.HAS_PART)
                self.repository.update(previous_area)

        if area_id and previous_area_id != area_id:
            note.add_link(area_id, LinkType.REFERENCE)
            note.add_link(area_id, LinkType.PART_OF)
            note = self.repository.update(note)
            self._ensure_parent_has_part_link(area_id, note.id)

        return note

    def _sync_area_reference_link(
        self, note_id: str, previous_area_id: Optional[str], area_id: Optional[str]
    ) -> Note:
        """Keep a note's REFERENCE link to its area in sync after re-routing.

        Applies to any non-area, non-project note (permanent, literature,
        fleeting, task, etc.). Such a note carries a single REFERENCE link to its
        area, seeded at creation in _seed_routing_links. When the note is later
        re-routed to a different area (directly via area_id, or indirectly via a
        project whose area differs), the stale REFERENCE must be removed and a
        fresh one added so the markdown ## Links section matches the note's
        area_id. Projects use _sync_project_area_links instead and are not
        handled here.
        """
        note = self.repository.get(note_id)
        if not note:
            raise ValueError(f"Note with ID {note_id} not found")
        if previous_area_id == area_id:
            return note

        if previous_area_id and previous_area_id != note.id:
            note.remove_link(previous_area_id, LinkType.REFERENCE)
            note = self.repository.update(note)

        if area_id and area_id != note.id:
            note, _ = self._create_link_locked(note.id, area_id, LinkType.REFERENCE)

        return note

    def create_note(
        self,
        title: str,
        content: str,
        note_type: NoteType = NoteType.PERMANENT,
        tags: Optional[List[str]] = None,
        metadata: Optional[Dict[str, Any]] = None,
        source: NoteSource = NoteSource.MANUAL,
        status: Optional[NoteStatus] = None,
        project_id: Optional[str] = None,
        area_id: Optional[str] = None,
        origin: Optional[str] = None,
    ) -> Note:
        """Create a new note."""
        if not title:
            raise ValueError("Title is required")
        if not content:
            raise ValueError("Content is required")

        # Hold the write lock across routing validation AND the create, so a
        # concurrent re-route of the project/area between resolving the inherited
        # area_id and persisting the note can't make it inherit stale routing
        # (TOCTOU). Reentrant, so the nested create/link calls don't re-deadlock.
        with self._write_locked():
            if area_id and note_type != NoteType.AREA:
                self._get_area_for_routing(area_id)

            resolved_area_id = area_id
            if project_id:
                project = self._get_project_for_routing(project_id)
                project_area_id = project.area_id
                if project_area_id:
                    if resolved_area_id and resolved_area_id != project_area_id:
                        raise ValueError(
                            f"area_id {resolved_area_id} does not match project "
                            f"{project_id} area_id {project_area_id}"
                        )
                    resolved_area_id = project_area_id
                elif not resolved_area_id:
                    raise ValueError(
                        f"Project {project_id} does not have an area_id to inherit"
                    )

            # Create note object
            note = Note(
                title=title,
                content=content,
                note_type=note_type,
                tags=self._normalize_tags(tags),
                metadata=metadata or {},
                source=source,
                status=status,
                project_id=project_id,
                area_id=resolved_area_id,
                origin=origin,
            )

            if note_type == NoteType.AREA:
                note.area_id = note.id
            else:
                # Seed the canonical routing links (area reference + part_of to
                # the container, plus area part_of for a project under a parent
                # project) so membership is bidirectional in both layers — the
                # same set create_project_note produces.
                note = self._seed_routing_links(
                    note, parent_id=project_id or resolved_area_id
                )
                if note_type == NoteType.PROJECT and project_id and resolved_area_id:
                    note.add_link(resolved_area_id, LinkType.PART_OF)

            note = self.repository.create(note)
            # Materialize the has_part counter link on every container the note
            # is a member of. A project routed under a parent project belongs to
            # both that parent project and its inherited area.
            if note_type == NoteType.PROJECT and project_id and resolved_area_id:
                self._ensure_parent_has_part_link(project_id, note.id)
                self._ensure_parent_has_part_link(resolved_area_id, note.id)
            elif note_type != NoteType.AREA:
                self._ensure_parent_has_part_link(
                    project_id or resolved_area_id, note.id
                )
        return note

    def get_note(self, note_id: str) -> Optional[Note]:
        """Retrieve a note by ID."""
        return self.repository.get(note_id)

    def get_note_by_title(self, title: str) -> Optional[Note]:
        """Retrieve a note by title."""
        return self.repository.get_by_title(title)

    def record_retrieval(self, note_ids: List[str]) -> None:
        """Record that *note_ids* were explicitly retrieved (recency/frequency).

        Best-effort and never raises: retrieval tracking is an enhancement to
        the read path and must not be able to break a read. Deliberately NOT
        under the write lock: it is one atomic index upsert (no markdown
        read-modify-write), and taking the cross-process lock here would make
        every search wait behind another session's long write or rebuild.
        """
        ids = [str(nid) for nid in note_ids if nid]
        if not ids:
            return
        recorder = getattr(self.repository, "record_retrieval", None)
        if not callable(recorder):
            return
        try:
            recorder(ids)
        except Exception as exc:  # pragma: no cover - advisory only
            logger.debug("Could not record retrieval for %s: %s", ids, exc)

    def get_retrieval_signals(
        self, note_ids: List[str]
    ) -> Dict[str, Dict[str, Any]]:
        """Return retrieval signals (last_retrieved_at, hit_count) per note id."""
        getter = getattr(self.repository, "get_retrieval_signals", None)
        if not callable(getter):
            return {}
        try:
            return getter([str(nid) for nid in note_ids if nid])
        except Exception:  # pragma: no cover - advisory only
            return {}

    def get_note_signals(self, note_ids: List[str]) -> Dict[str, Dict[str, Any]]:
        """Usage and verification evidence per note id, read without counting.

        Never records a retrieval and never writes Markdown, so inspecting the
        signals can't change them. A note that doesn't exist is
        ``{"status": "not_found"}``; one whose file won't parse or can't be
        read is ``"unreadable"``, with ``"reason"`` saying which
        (``"read_failed"`` or ``"parse_failed"``; its index
        signals are still read). Each part
        (``retrievals``, ``citations``, ``verification``) has its own status, so
        a signal that was never recorded (``none``) is not confused with one
        that couldn't be read (``unavailable``, with the error).
        """
        ids = list(dict.fromkeys(str(nid) for nid in note_ids if nid))
        result: Dict[str, Dict[str, Any]] = {}
        for note_id in ids:
            try:
                note = self.repository.get(note_id)
            except Exception as exc:
                # The read error names the file's absolute path; keep it in
                # the log, not in what the tool shows.
                logger.warning("Could not read note %s for its signals: %s", note_id, exc)
                # repository.get wraps every failure in IOError; an OS-level
                # one (permissions, a directory in the file's place) is its cause.
                reason = (
                    "read_failed"
                    if isinstance(exc.__cause__, OSError)
                    else "parse_failed"
                )
                result[note_id] = {
                    "status": "unreadable",
                    "reason": reason,
                    "title": None,
                    "verification": {
                        "status": "unavailable",
                        "error": UNREADABLE_NOTE_REASONS[reason],
                    },
                }
                continue
            if note is None:
                result[note_id] = {"status": "not_found"}
                continue
            result[note_id] = {
                "status": "found",
                "title": note.title,
                "verification": self._verification_signal(note),
            }
        present = [nid for nid, entry in result.items() if entry["status"] != "not_found"]
        if not present:
            return result

        try:
            retrievals = self.repository.get_retrieval_signals(present)
        except Exception as exc:
            retrievals = exc
        try:
            citations = self.repository.get_citation_signals(
                present, [link_type.value for link_type in self._ROUTING_LINK_TYPES]
            )
        except Exception as exc:
            citations = exc
        for note_id in present:
            entry = result[note_id]
            if isinstance(retrievals, Exception):
                entry["retrievals"] = {"status": "unavailable", "error": str(retrievals)}
            elif note_id in retrievals:
                entry["retrievals"] = {"status": "recorded", **retrievals[note_id]}
            else:
                entry["retrievals"] = {"status": "none"}
            if isinstance(citations, Exception):
                entry["citations"] = {"status": "unavailable", "error": str(citations)}
            elif note_id in citations:
                entry["citations"] = {"status": "recorded", **citations[note_id]}
            else:
                entry["citations"] = {"status": "none"}
        return result

    @staticmethod
    def _verification_signal(note: Note) -> Dict[str, Any]:
        """The note's last_verified and verification record, values as text."""
        record = note.metadata.get(VERIFICATION_KEY)
        if note.last_verified is None and record is None:
            return {"status": "none"}
        signal: Dict[str, Any] = {
            "status": "recorded",
            "last_verified": (
                note.last_verified.isoformat() if note.last_verified else None
            ),
            "record": None,
        }
        if isinstance(record, dict):
            # Hand edits or YAML may turn values into dates or numbers.
            signal["record"] = {
                str(key): (value.isoformat() if hasattr(value, "isoformat") else str(value))
                for key, value in record.items()
                if value is not None
            }
        elif record is not None:
            signal["record"] = {"unrecognized": str(record)}
        return signal

    def update_note(
        self,
        note_id: str,
        title: Optional[str] = None,
        content: Optional[str] = None,
        note_type: Optional[NoteType] = None,
        tags: Optional[List[str]] = None,
        status: Any = _UNSET,
        metadata: Optional[Dict[str, Any]] = None,
        project_id: Any = _UNSET,
        area_id: Any = _UNSET,
        origin: Any = _UNSET,
        last_verified: Any = _UNSET,
        verification: Any = _UNSET,
    ) -> Note:
        """Update an existing note.

        Serialized against all other writers by the global write lock, so the
        whole read-modify-write (including the cross-note routing updates that
        rewrite a parent's HAS_PART link, and the incoming-link alias refresh)
        runs atomically with respect to other mutations.

        *verification* replaces the note's verification record in its metadata
        (``None`` removes it), merged here rather than by the caller so a
        concurrent metadata change isn't lost.
        """
        with self._write_locked():
            return self._update_note_locked(
                note_id,
                title=title,
                content=content,
                note_type=note_type,
                tags=tags,
                status=status,
                metadata=metadata,
                project_id=project_id,
                area_id=area_id,
                origin=origin,
                last_verified=last_verified,
                verification=verification,
            )

    def _reconcile_links_from_content(self, note: Note, content: str) -> None:
        """Honor a ``## Links`` section hand-edited into updated *content*.

        Historically the ``## Links`` section was a one-way render of
        ``note.links`` — body edits to it were silently discarded on the next
        write. Instead, when the new content carries a ``## Links`` heading, its
        entries are parsed and become the note's links: lines removed are
        unlinked, lines added are linked. Links that survive keep their original
        ``created_at``/description. When the new content has NO ``## Links``
        heading the existing links are kept unchanged (so passing just a new
        body never wipes the link graph). Only a real heading line counts: the
        text "## Links" in prose, a code span or fenced code, or a longer heading
        such as "## Links to read", is not a Links section (``has_links_heading``).

        Routing-derived links (area ``reference``/``part_of``) are NOT free-form
        — they are generated from the note's frontmatter routing — so they are
        re-added after parsing even when the hand-edited section omits them.
        Otherwise a ## Links edit could silently de-route the note from its
        area/project (the later routing sync only repairs links when
        ``area_id``/``project_id`` themselves change).
        """
        if not has_links_heading(content):
            return
        parsed = self.repository.parse_links_in_content(note.id, content)
        existing_by_key = {
            (link.target_id, link.link_type): link for link in note.links
        }
        # Take each surviving link from the parsed (edited) content so a
        # description edit in the ## Links line is honored, but carry over the
        # durable ``created_at`` from the stored link (the hand-edit may have
        # dropped the invisible provenance comment).
        reconciled: List[Link] = []
        for link in parsed:
            existing = existing_by_key.get((link.target_id, link.link_type))
            if existing is not None:
                link = link.model_copy(update={"created_at": existing.created_at})
            reconciled.append(link)
        note.links = reconciled
        present = {(link.target_id, link.link_type) for link in note.links}
        for key in self._routing_link_keys(note):
            if key in present:
                continue
            target_id, link_type = key
            note.links.append(
                existing_by_key.get(key)
                or Link(
                    source_id=note.id, target_id=target_id, link_type=link_type
                )
            )

    def _update_note_locked(
        self,
        note_id: str,
        title: Optional[str] = None,
        content: Optional[str] = None,
        note_type: Optional[NoteType] = None,
        tags: Optional[List[str]] = None,
        status: Any = _UNSET,
        metadata: Optional[Dict[str, Any]] = None,
        project_id: Any = _UNSET,
        area_id: Any = _UNSET,
        origin: Any = _UNSET,
        last_verified: Any = _UNSET,
        verification: Any = _UNSET,
    ) -> Note:
        """Update implementation; caller holds the write lock."""
        note = self.repository.get(note_id)
        if not note:
            raise ValueError(f"Note with ID {note_id} not found")
        title_changed = title is not None and title != note.title
        previous_project_id = note.project_id
        previous_area_id = note.area_id

        # Update fields
        if title is not None:
            note.title = title
        if content is not None:
            self._reconcile_links_from_content(note, content)
            note.content = content
        if note_type is not None:
            note.note_type = note_type
        if tags is not None:
            note.tags = self._normalize_tags(tags)
        if status is not _UNSET:
            note.status = status
        if metadata is not None:
            note.metadata = metadata
        if project_id is not _UNSET:
            note.project_id = project_id
        if area_id is not _UNSET:
            note.area_id = area_id
        if origin is not _UNSET:
            note.origin = origin
        if last_verified is not _UNSET:
            note.last_verified = last_verified
        if verification is not _UNSET:
            note.metadata = {
                key: value
                for key, value in note.metadata.items()
                if key != VERIFICATION_KEY
            }
            if verification is not None:
                note.metadata[VERIFICATION_KEY] = verification

        if note.note_type == NoteType.AREA:
            if note.project_id:
                raise ValueError("Area notes cannot belong to a project")
            note.project_id = None
            note.area_id = note.id
        elif note.note_type == NoteType.PROJECT:
            if note.project_id:
                project = self._get_project_for_routing(note.project_id)
                if not project.area_id:
                    raise ValueError(
                        f"Project {note.project_id} does not have an area_id to inherit"
                    )
                if (
                    area_id is not _UNSET
                    and note.area_id
                    and note.area_id != project.area_id
                ):
                    raise ValueError(
                        f"area_id {note.area_id} does not match project "
                        f"{note.project_id} area_id {project.area_id}"
                    )
                note.area_id = project.area_id
            elif not note.area_id:
                raise ValueError(
                    "Projects must be associated with an area (area_id required)"
                )
            else:
                self._get_area_for_routing(note.area_id)
        else:
            if note.area_id:
                self._get_area_for_routing(note.area_id)
            if note.project_id:
                project = self._get_project_for_routing(note.project_id)
                if not project.area_id:
                    raise ValueError(
                        f"Project {note.project_id} does not have an area_id to inherit"
                    )
                if (
                    area_id is not _UNSET
                    and note.area_id
                    and note.area_id != project.area_id
                ):
                    raise ValueError(
                        f"area_id {note.area_id} does not match project "
                        f"{note.project_id} area_id {project.area_id}"
                    )
                note.area_id = project.area_id

        note.updated_at = datetime.datetime.now()

        # Save to repository
        note = self.repository.update(note)
        if note.note_type == NoteType.PROJECT:
            note = self._sync_project_area_links(
                note.id, previous_area_id, note.area_id
            )
            note = self._sync_part_of_link(
                note.id, previous_project_id, note.project_id
            )
        elif note.note_type != NoteType.AREA:
            if previous_area_id != note.area_id:
                note = self._sync_area_reference_link(
                    note.id, previous_area_id, note.area_id
                )
            # The PART_OF link follows the note's container: its project when
            # routed through one, otherwise the area itself. This keeps direct
            # area membership bidirectional (part_of + derived has_part) and
            # moves the link when routing changes in either dimension.
            previous_container = previous_project_id or previous_area_id
            new_container = note.project_id or note.area_id
            note = self._sync_part_of_link(
                note.id, previous_container, new_container
            )
        if title_changed:
            self._refresh_incoming_link_aliases(note.id)
        return note

    def _refresh_incoming_link_aliases(self, note_id: str) -> None:
        """Rewrite incoming source notes so aliases follow the target title.

        Covers both representations: the regenerated ``## Links`` section (whose
        aliases are re-resolved from the graph on rewrite) and aliased inline
        ``[[id|old title]]`` wiki-links in prose, which are rewritten in place to
        the new title. Any ``.md``/``#fragment`` suffix on the target is
        preserved. Bare inline ``[[id]]`` refs need no refresh.
        """
        target = self.repository.get(note_id)
        new_title = target.title if target else None
        # Match aliased inline refs in any normalizing form (id, id.md, id#frag,
        # id.md#frag), capturing the suffix so it survives the rewrite.
        inline_alias_pattern = re.compile(
            r"\[\[\s*" + re.escape(note_id)
            + r"(?P<sfx>" + WIKI_TARGET_SUFFIX + r")\s*\|[^\]]*\]\]"
        )

        def _rewrite_alias(match: "re.Match[str]") -> str:
            """Rewrite an aliased inline ref to the new title, preserving any .md/#fragment suffix."""
            return f"[[{note_id}{match.group('sfx')}|{new_title}]]"

        incoming_notes = self.repository.find_linked_notes(note_id, "incoming")
        for incoming_note in incoming_notes:
            source_note = self.repository.get(incoming_note.id)
            if not source_note:
                continue
            existing_source = source_note.model_copy(deep=True)
            if new_title and "|" not in new_title and "]]" not in new_title:
                source_note.content = inline_alias_pattern.sub(
                    _rewrite_alias, source_note.content
                )
            self.repository.update_preserving_updated_at(
                source_note,
                existing_note=existing_source,
                existing_links_source=incoming_note,
            )

    def delete_note(self, note_id: str) -> bool:
        """Delete a note (serialized against all writers by the global write lock).

        An area that still has members is refused: they'd be left filed under
        a note that no longer exists.

        Deleting a project keeps its members: each note, task or subproject
        routed to it has its ``project_id`` cleared first, through the normal
        update path, so it falls back to its area's routing and stays editable.

        A note whose file can't be parsed must still be deletable. It can't be
        known to be a project, so it has no members to clear, but it gets the
        area membership check, which reads the members, not the note.

        Returns whether a file was removed: False means the file was already
        gone and only its stale index entry was removed.
        """
        with self._write_locked():
            try:
                note = self.repository.get(note_id)
            except IOError:
                note = None
            if note and note.note_type == NoteType.PROJECT:
                for member in self.repository.search(project_id=note_id):
                    if member.id == note_id:
                        continue
                    # Best-effort, like the reference scrub in repository.delete:
                    # an unreadable member is left byte-for-byte as it is rather
                    # than blocking the delete. Only the read is guarded, so a
                    # failed write still aborts.
                    try:
                        self.repository.get(member.id)
                    except IOError as exc:
                        logger.warning(
                            "Could not clear project %s from member %s during "
                            "delete: %s",
                            note_id,
                            member.id,
                            exc,
                        )
                        continue
                    self._update_note_locked(member.id, project_id=None)
            if note is None or note.note_type == NoteType.AREA:
                members = [
                    member
                    for member in self.repository.search(area_id=note_id)
                    if member.id != note_id
                ]
                if members:
                    if note is None and not self.repository.has_note(note_id):
                        # Nothing left to delete, but the members still name it.
                        raise ValueError(
                            f"{len(members)} note(s) are still filed under area "
                            f"{note_id}, which no longer exists on disk or in the "
                            "index; reassign them before this id can be cleared."
                        )
                    raise ValueError(
                        f"Area {note_id} still has {len(members)} note(s) filed under it; "
                        "reassign them to another area first, then delete it."
                    )
            return self.repository.delete(note_id)

    def get_all_notes(self) -> List[Note]:
        """Get all notes."""
        return self.repository.get_all()

    def search_notes(self, **kwargs: Any) -> List[Note]:
        """Search for notes based on criteria."""
        return self.repository.search(**kwargs)

    def get_notes_by_tag(self, tag: str) -> List[Note]:
        """Get notes by tag.

        Returns the de-duplicated union of the raw-tag and normalized-tag
        matches, so a mixed vault (some notes under a legacy raw spelling, some
        under the canonical normalized one) surfaces both for a query like 'AI'
        — not just whichever set happens to match first.
        """
        notes = list(self.repository.find_by_tag(tag))
        normalized = normalize_tag(tag)
        if normalized and normalized != tag:
            seen = {note.id for note in notes}
            for note in self.repository.find_by_tag(normalized):
                if note.id not in seen:
                    seen.add(note.id)
                    notes.append(note)
        return notes

    def add_tag_to_note(self, note_id: str, tag: str) -> Note:
        """Add a tag to a note (serialized against all writers by the global write lock)."""
        with self._write_locked():
            note = self.repository.get(note_id)
            if not note:
                raise ValueError(f"Note with ID {note_id} not found")
            normalized = normalize_tag(tag)
            if normalized:
                note.add_tag(normalized)
            return self.repository.update(note)

    def remove_tag_from_note(self, note_id: str, tag: str) -> Note:
        """Remove a tag from a note (serialized against all writers by the global write lock)."""
        with self._write_locked():
            note = self.repository.get(note_id)
            if not note:
                raise ValueError(f"Note with ID {note_id} not found")
            # Remove both the raw and the normalized spelling so legacy
            # (pre-normalization) tags on old notes can still be removed.
            note.remove_tag(tag)
            normalized = normalize_tag(tag)
            if normalized and normalized != tag:
                note.remove_tag(normalized)
            return self.repository.update(note)

    def get_all_tags(self) -> List[Tag]:
        """Get all tags in the system."""
        return self.repository.get_all_tags()

    def create_link(
        self,
        source_id: str,
        target_id: str,
        link_type: LinkType = LinkType.REFERENCE,
        description: Optional[str] = None,
        bidirectional: bool = False,
        bidirectional_type: Optional[LinkType] = None,
    ) -> Tuple[Note, Optional[Note]]:
        """Create a link between notes (serialized by the global write lock).

        The global write lock makes the whole read-modify-write of both notes
        atomic against any other writer. Internal callers that already hold the
        write lock use _create_link_locked instead.
        """
        with self._write_locked():
            return self._create_link_locked(
                source_id,
                target_id,
                link_type=link_type,
                description=description,
                bidirectional=bidirectional,
                bidirectional_type=bidirectional_type,
            )

    def _create_link_locked(
        self,
        source_id: str,
        target_id: str,
        link_type: LinkType = LinkType.REFERENCE,
        description: Optional[str] = None,
        bidirectional: bool = False,
        bidirectional_type: Optional[LinkType] = None,
    ) -> Tuple[Note, Optional[Note]]:
        """Create-link implementation; caller holds the global write lock.

        Args:
            source_id: ID of the source note
            target_id: ID of the target note
            link_type: Type of link from source to target
            description: Optional description of the link
            bidirectional: Whether to create a link in both directions
            bidirectional_type: Optional custom link type for the reverse direction
                If not provided, an appropriate inverse relation will be used

        Returns:
            Tuple of (source_note, target_note or None)
        """
        if link_type == LinkType.INLINE or bidirectional_type == LinkType.INLINE:
            raise ValueError(
                "'inline' links are derived from [[wiki-links]] in note prose "
                "and cannot be created directly. Edit the note content, or use "
                "an explicit link type (reference, extends, supports, ...)."
            )
        source_note = self.repository.get(source_id)
        if not source_note:
            raise ValueError(f"Source note with ID {source_id} not found")
        target_note = self.repository.get(target_id)
        if not target_note:
            raise ValueError(f"Target note with ID {target_id} not found")

        # Check if this link already exists before attempting to add it
        for link in source_note.links:
            if link.target_id == target_id and link.link_type == link_type:
                # Link already exists, no need to add it again
                if not bidirectional:
                    return source_note, None
                break
        else:
            # Only add the link if it doesn't exist
            source_note.add_link(target_id, link_type, description)
            source_note = self.repository.update(source_note)

        # If bidirectional, add link from target to source with appropriate semantics
        reverse_note = None
        if bidirectional:
            # If no explicit bidirectional type is provided, determine appropriate inverse
            if bidirectional_type is None:
                bidirectional_type = _INVERSE_LINK_TYPES.get(link_type, link_type)

            # Check if the reverse link already exists before adding it
            for link in target_note.links:
                if link.target_id == source_id and link.link_type == bidirectional_type:
                    # Reverse link already exists, no need to add it again
                    return source_note, target_note

            # Only add the reverse link if it doesn't exist
            target_note.add_link(source_id, bidirectional_type, description)
            reverse_note = self.repository.update(target_note)

        return source_note, reverse_note

    def remove_link(
        self,
        source_id: str,
        target_id: str,
        link_type: Optional[LinkType] = None,
        bidirectional: bool = False,
        bidirectional_type: Optional[LinkType] = None,
    ) -> Tuple[Note, Optional[Note]]:
        """Remove a link between notes (serialized by the global write lock).

        The global write lock makes the whole read-modify-write of both notes
        atomic against any other writer.
        """
        with self._write_locked():
            source_note = self.repository.get(source_id)
            if not source_note:
                raise ValueError(f"Source note with ID {source_id} not found")

            # Remove link from source to target
            source_note.remove_link(target_id, link_type)
            source_note = self.repository.update(source_note)

            # If bidirectional, remove link from target to source
            reverse_note = None
            if bidirectional:
                target_note = self.repository.get(target_id)
                if target_note:
                    if bidirectional_type is None and link_type is not None:
                        bidirectional_type = _INVERSE_LINK_TYPES.get(
                            link_type, link_type
                        )
                    target_note.remove_link(source_id, bidirectional_type)
                    reverse_note = self.repository.update(target_note)

            return source_note, reverse_note

    def get_linked_notes(self, note_id: str, direction: str = "outgoing") -> List[Note]:
        """Get notes linked to/from a note."""
        note = self.repository.get(note_id)
        if not note:
            raise ValueError(f"Note with ID {note_id} not found")
        return self.repository.find_linked_notes(note_id, direction)

    def _get_project_note(self, project_id: str) -> Note:
        """Backward-compatible alias for project routing validation."""
        return self._get_project_for_routing(project_id)

    def rebuild_index(self) -> Optional[Path]:
        """Rebuild the index from files.

        Serialized by the write lock so a rebuild (which re-reads every file)
        can't interleave with another write in any process. In daemon mode the
        facade additionally rejects overlapping writes via maintenance mode.
        """
        with self._write_locked():
            return self.repository.rebuild_index()

    def vault_status(self) -> Dict[str, Any]:
        """What this backend is running and how healthy its index is.

        The facts behind ``pzk_status`` and the briefing's health line: package
        version, the commit this process started on, and the repository's index
        and embedding status. Always answers; an index that can't be read is
        reported under ``index_error``.
        """
        status: Dict[str, Any] = {"version": config.server_version, **RUNTIME_INFO}
        try:
            status.update(self.repository.index_status())
        except Exception as exc:  # status must answer regardless
            status["index_error"] = repr(exc)
        return status

    def rebuild_status(self) -> Dict[str, Any]:
        """Status of the most recent rebuild.

        Only the daemon runs rebuilds asynchronously (and overrides this via its
        own state machine). In direct (in-process) mode a rebuild is synchronous
        and ``pzk_rebuild_index`` returns its result inline, so there is never a
        background rebuild to report here.
        """
        return {
            "status": "idle",
            "mode": "direct",
            "detail": (
                "Direct (non-daemon) mode runs rebuilds synchronously; "
                "pzk_rebuild_index returns the result directly."
            ),
        }

    def check_consistency(self) -> Dict[str, Any]:
        """Report drift between the markdown files and the graph index (read-only)."""
        return self.repository.check_consistency()

    def export_note(self, note_id: str, format: str = "markdown") -> str:
        """Export a note in the specified format."""
        note = self.repository.get(note_id)
        if not note:
            raise ValueError(f"Note with ID {note_id} not found")

        if format.lower() == "markdown":
            return note.to_markdown()
        else:
            raise ValueError(f"Unsupported export format: {format}")

    def find_similar_notes(
        self, note_id: str, threshold: float = 0.5
    ) -> List[Tuple[Note, float]]:
        """Find notes similar to the given note.

        Similarity blends two signals so that notes about the same idea are found
        even when they share no tags or links yet (the common case for a freshly
        created note):

        * **Structural** — overlap of tags and *knowledge* links (PARA/GTD routing
          links to a note's area/project are excluded; every sibling shares those,
          so they carry no similarity signal).
        * **Lexical** — title+content word overlap, scored with a length-aware
          coefficient (see ``_lexical_overlap``) rather than raw Jaccard, so two
          notes that merely share a few common words do not clear the bar while
          notes with substantial, distinctive overlap do.

        The final score is ``max(structural, lexical_weight * lexical)`` so a
        strong structural match still ranks at full strength, while a note with no
        structural overlap can still surface on content alone. Lexical is weighted
        below 1.0 so a pure word-overlap match does not outrank a genuine
        tag/link relationship. Backwards compatible: same signature, same default
        threshold, same return shape (list of ``(Note, score)`` sorted desc).
        """
        note = self.repository.get(note_id)
        if not note:
            raise ValueError(f"Note with ID {note_id} not found")
        # Gate on the public config flag (not a repository internal). Guard on the
        # vector API so an alternate/mock repository without it cleanly falls back.
        if config.embedding_enabled and hasattr(
            self.repository, "vector_search_by_vector"
        ):
            return self._find_similar_semantic(note, threshold)
        return self._find_similar_lexical(note, threshold)

    def find_similar_to_text(
        self, text: str, threshold: float = 0.5, limit: int = 10
    ) -> List[Tuple[Note, float]]:
        """Find existing notes semantically similar to raw *text* (no note needed).

        Unlike :meth:`find_similar_notes`, the input need not be a stored note:
        the text is embedded as a search query and existing notes are returned as
        ``(Note, cosine_similarity)`` sorted high→low. Use this for a pre-create
        cross-vocabulary duplicate/overlap check on a *draft* candidate, which
        note-to-note similarity can't do because the draft has no ID yet.

        Returns ``[]`` when embeddings are disabled or the repository has no vector
        search, so callers fall back to BM25 (``search_combined`` / search_notes).
        """
        if not text or not text.strip() or limit <= 0:
            return []
        if not (config.embedding_enabled and hasattr(self.repository, "vector_search")):
            return []
        results: List[Tuple[Note, float]] = []
        for note_id, distance in self.repository.vector_search(text, limit):
            note = self.repository.get(note_id)
            if note is None:
                continue
            similarity = self._semantic_similarity(float(distance))
            if similarity >= threshold:
                results.append((note, similarity))
        results.sort(key=lambda x: x[1], reverse=True)
        return results[:limit]

    @staticmethod
    def _cosine(a: List[float], b: List[float]) -> float:
        """Cosine similarity of two provider vectors, clamped to [0, 1].

        Provider embeddings are L2-normalized, so cosine reduces to the dot
        product; the clamp keeps thresholds well-defined against tiny negatives.
        """
        return max(0.0, min(1.0, sum(x * y for x, y in zip(a, b))))

    def suggest_tags(self, text: str, limit: int = 10) -> List[Tuple[str, float]]:
        """Return existing tags most semantically similar to *text*, high→low.

        Embeds *text* and every existing tag name and ranks by cosine similarity,
        so an agent can reuse the closest existing tag instead of minting a near
        duplicate (a free-text counterpart to pzk_get_all_tags' flat list).
        Returns ``[]`` when embeddings are disabled or the vault has no tags, so
        callers fall back to get_all_tags.
        """
        if not text or not text.strip() or limit <= 0:
            return []
        if not config.embedding_enabled:
            return []
        query_vec = self.repository.embed_query(text)
        if not query_vec:
            return []
        names = [tag.name for tag in self.repository.get_all_tags()]
        if not names:
            return []
        vectors = self.repository.embed_tags(names)
        scored = [
            (name, self._cosine(query_vec, vectors[name]))
            for name in names
            if name in vectors
        ]
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:limit]

    def suggest_areas(self, text: str, limit: int = 5) -> List[Tuple[Note, float]]:
        """Return existing AREA notes most semantically similar to *text*, high→low.

        Ranks the PARA areas against *text* so a new note can be routed to the
        closest area. Reuses each area's stored document vector (the exact vector
        the index holds) and embeds the title of any area lacking a current-model
        vector. Returns ``[]`` when embeddings are disabled, so callers fall back
        to list_areas.
        """
        if not text or not text.strip() or limit <= 0:
            return []
        if not config.embedding_enabled:
            return []
        query_vec = self.repository.embed_query(text)
        if not query_vec:
            return []
        areas = self.search_notes(note_type=NoteType.AREA)
        if not areas:
            return []
        scored: List[Tuple[Note, float]] = []
        needs_embed: List[Note] = []
        for area in areas:
            stored = self.repository.get_note_embedding(area.id)
            if stored:
                scored.append((area, self._cosine(query_vec, stored)))
            else:
                needs_embed.append(area)
        if needs_embed:
            fallback_vecs = self.repository.embed_documents(
                [area.title for area in needs_embed]
            )
            if len(fallback_vecs) != len(needs_embed):
                logger.warning(
                    "Area fallback embedding count mismatch: expected %d, got %d "
                    "(unembedded areas are skipped from ranking)",
                    len(needs_embed),
                    len(fallback_vecs),
                )
            for area, vec in zip(needs_embed, fallback_vecs):
                if vec:
                    scored.append((area, self._cosine(query_vec, vec)))
        scored.sort(key=lambda item: item[1], reverse=True)
        return scored[:limit]

    def _similarity_context(
        self, note: Note
    ) -> Tuple[Set[str], Set[str], Set[str]]:
        """Return (tag names, knowledge-link targets, incoming-link ids) for *note*.

        PARA/GTD routing links are excluded from both the link targets and the
        incoming set: a parent area/project links to every child via has_part, so
        counting those gives unrelated siblings a spurious structural floor.
        """
        note_tags = {tag.name for tag in note.tags}
        note_links = self._knowledge_link_targets(note)
        # Incoming *knowledge* links only — routing edges (part_of/has_part/...,
        # and member->area references for an area) are excluded so scaffolding
        # parents don't make every child look structurally similar.
        note_incoming = self.repository.incoming_knowledge_link_ids(
            note.id,
            [link_type.value for link_type in self._ROUTING_LINK_TYPES],
            exclude_reference=(note.note_type == NoteType.AREA),
        )
        routing_ids = {note.area_id, note.project_id} - {None}
        note_incoming = note_incoming - routing_ids
        return note_tags, note_links, note_incoming

    @staticmethod
    def _semantic_similarity(distance: float) -> float:
        """Convert a vector index *distance* to a cosine similarity in [0, 1].

        Provider embeddings are L2-normalized, so cosine similarity is recoverable
        from any configured metric: cosine distance is ``1 - cos``; an L2 distance
        ``d`` gives ``cos = 1 - d^2/2``; a dot-product distance is ``-cos``. Result
        is clamped to [0, 1] so blending and thresholding stay well-defined.
        """
        metric = (config.embedding_metric or "cosine").strip().lower()
        if metric == "l2":
            similarity = 1.0 - (distance * distance) / 2.0
        elif metric == "dotproduct":
            similarity = -distance
        else:  # cosine
            similarity = 1.0 - distance
        return max(0.0, min(1.0, similarity))

    def _structural_similarity(
        self,
        other: Note,
        note_tags: Set[str],
        note_links: Set[str],
        note_incoming: Set[str],
    ) -> float:
        """Structural overlap (tags + knowledge links) of *other* with the ref note."""
        other_tags = {tag.name for tag in other.tags}
        tag_overlap = len(note_tags & other_tags)
        other_links = self._knowledge_link_targets(other)
        link_overlap = len(note_links & other_links)
        incoming_overlap = 1 if other.id in note_incoming else 0
        outgoing_overlap = 1 if other.id in note_links else 0
        total_possible = (
            max(len(note_tags), len(other_tags)) * 0.4
            + max(len(note_links), len(other_links)) * 0.2
            + 1 * 0.2  # possible incoming link
            + 1 * 0.2  # possible outgoing link
        )
        if total_possible == 0:
            return 0.0
        return (
            (tag_overlap * 0.4)
            + (link_overlap * 0.2)
            + (incoming_overlap * 0.2)
            + (outgoing_overlap * 0.2)
        ) / total_possible

    def _find_similar_lexical(
        self, note: Note, threshold: float
    ) -> List[Tuple[Note, float]]:
        """Structural + length-aware lexical overlap over all notes (no embeddings).

        Lexical is capped below a full structural match (``_LEXICAL_WEIGHT``) so a
        pure word-overlap neighbour cannot outrank a real tag/link relationship.
        """
        note_tags, note_links, note_incoming = self._similarity_context(note)
        note_tokens = self._content_tokens(note)
        results: List[Tuple[Note, float]] = []
        for other in self.repository.get_all():
            if other.id == note.id:
                continue
            structural = self._structural_similarity(
                other, note_tags, note_links, note_incoming
            )
            lexical = self._lexical_overlap(note_tokens, self._content_tokens(other))
            similarity = max(structural, self._LEXICAL_WEIGHT * lexical)
            if similarity >= threshold:
                results.append((other, similarity))
        results.sort(key=lambda x: x[1], reverse=True)
        return results

    def _find_similar_semantic(
        self, note: Note, threshold: float
    ) -> List[Tuple[Note, float]]:
        """Structural + embedding-cosine similarity over a bounded candidate set.

        Candidates are the union of the note's structural neighbourhood (notes
        sharing a tag or knowledge link) and its HNSW semantic top-K, so the rest
        of the vault is never scanned. The semantic signal uses the note's own
        stored document vector; if it has none yet (embeddings just enabled, no
        rebuild) the result simply degrades to the structural signal.
        """
        note_tags, note_links, note_incoming = self._similarity_context(note)

        semantic_sim: Dict[str, float] = {}
        query_vector = self.repository.get_note_embedding(note.id)
        if query_vector:
            for other_id, distance in self.repository.vector_search_by_vector(
                query_vector, self._SEMANTIC_TOPK
            ):
                if other_id == note.id:
                    continue
                semantic_sim[other_id] = self._semantic_similarity(float(distance))

        candidates = self._structural_candidate_notes(note, note_links, note_incoming)
        for other_id in semantic_sim:
            if other_id not in candidates:
                other = self.repository.get(other_id)
                if other is not None:
                    candidates[other_id] = other

        results: List[Tuple[Note, float]] = []
        for other in candidates.values():
            structural = self._structural_similarity(
                other, note_tags, note_links, note_incoming
            )
            semantic = semantic_sim.get(other.id, 0.0)
            similarity = max(structural, self._SEMANTIC_WEIGHT * semantic)
            if similarity >= threshold:
                results.append((other, similarity))
        results.sort(key=lambda x: x[1], reverse=True)
        return results

    def _structural_candidate_notes(
        self, note: Note, note_links: Set[str], note_incoming: Set[str]
    ) -> Dict[str, Note]:
        """Notes sharing a tag or *knowledge* link with *note* (struct. neighbourhood).

        Uses the already routing-filtered knowledge-link sets (``note_links`` /
        ``note_incoming``) rather than raw ``find_linked_notes`` edges, so an
        area/project parent does not pull every child into the candidate set.
        """
        candidates: Dict[str, Note] = {}
        for tag in note.tags:
            for other in self.repository.search(tag=tag.name):
                candidates[other.id] = other
        for other_id in note_links | note_incoming:
            if other_id == note.id or other_id in candidates:
                continue
            other = self.repository.get(other_id)
            if other is not None:
                candidates[other_id] = other
        candidates.pop(note.id, None)
        return candidates

    # Link types that express PARA/GTD routing rather than a knowledge
    # relationship. These connect a note to its area/project (shared by every
    # sibling), so they carry no similarity signal and are excluded from the
    # structural overlap in find_similar_notes.
    _ROUTING_LINK_TYPES = frozenset(
        {LinkType.PART_OF, LinkType.HAS_PART, LinkType.BLOCKS, LinkType.BLOCKED_BY}
    )

    @classmethod
    def is_routing_link(cls, note: Note, link: Link) -> bool:
        """True for a PARA/GTD routing edge rather than a written connection:
        part_of/has_part/blocks*, or the plain reference *note* carries to its
        own area. Any other link type to the area (supports, extends, ...) is
        still knowledge.
        """
        if link.link_type in cls._ROUTING_LINK_TYPES:
            return True
        return (
            link.link_type == LinkType.REFERENCE
            and bool(note.area_id)
            and link.target_id == note.area_id
        )

    @staticmethod
    def is_routing_inline_ref(source: Note, target: Note) -> bool:
        """True when an inline ``[[id]]`` ref only says where a note is filed:
        an area or project naming a note filed under it (a lane map naming its
        own members), or a note naming its own area or project in its prose.

        This mirrors the member's plain reference to its own area in
        ``is_routing_link``: each says "this note is filed here", not "these two
        ideas connect", so no sibling is reached only through the container.
        ``_knowledge_link_targets`` is broader on purpose (it drops every link
        type to the note's own area, for similarity scoring); the two rules
        answer different questions, so don't unify them.
        """
        if target.id == source.id:
            return False
        if target.id in (source.area_id, source.project_id):
            return True
        return source.note_type in (
            NoteType.AREA,
            NoteType.PROJECT,
        ) and source.id in (target.area_id, target.project_id)

    @classmethod
    def _knowledge_link_targets(cls, note: Note) -> Set[str]:
        """Return target ids of a note's genuine knowledge links.

        Excludes PARA/GTD routing links (part_of/has_part/blocks) and the note's
        own reference to its area, both of which are shared by all siblings and
        would otherwise inflate structural similarity between unrelated notes.
        """
        targets: Set[str] = set()
        for link in note.links:
            if link.link_type in cls._ROUTING_LINK_TYPES:
                continue
            # The area reference link uses REFERENCE type but points at the area.
            if note.area_id and link.target_id == note.area_id:
                continue
            targets.add(link.target_id)
        return targets

    # Lightweight English stopwords — enough to keep Jaccard overlap meaningful
    # without pulling in an NLP dependency.
    _SIMILARITY_STOPWORDS = frozenset(
        """
        a an the and or but if then else for to of in on at by with without from into
        over under again further is are was were be been being do does did doing have
        has had having this that these those it its as so than too very can will just
        not no nor only own same out up down off about above below i you he she we they
        them his her their our your my me us him
        """.split()
    )

    # Minimum shared content words before lexical overlap counts at all. Two
    # short notes sharing one or two common words should not register as similar;
    # real topical overlap shows several shared distinctive terms.
    _LEXICAL_MIN_SHARED = 3

    # Content-signal weights for find_similar_notes: the content score is capped
    # below a full structural (tag/link) match so a content-only neighbour cannot
    # outrank a real relationship. Semantic (embeddings) is weighted a little
    # higher than lexical since it captures meaning, not just shared words.
    _LEXICAL_WEIGHT = 0.6
    _SEMANTIC_WEIGHT = 0.75
    # How many HNSW neighbours to pull as semantic candidates.
    _SEMANTIC_TOPK = 50

    @classmethod
    def _lexical_overlap(cls, tokens_a: Set[str], tokens_b: Set[str]) -> float:
        """Length-aware lexical similarity in [0, 1] for two content-word sets.

        Plain Jaccard over-rewards tiny notes (a 6-word and 8-word note sharing 2
        common words score ~0.2 even when unrelated). Instead:

        * require at least ``_LEXICAL_MIN_SHARED`` shared words before scoring
          anything, so incidental one/two-word overlaps read as 0; and
        * normalise the shared count by the *smaller* token set (overlap
          coefficient), so a focused note that is largely a topical subset of a
          longer note scores high, while a couple of shared stopword-survivors in
          otherwise disjoint notes stay low.
        """
        if not tokens_a or not tokens_b:
            return 0.0
        shared = len(tokens_a & tokens_b)
        if shared < cls._LEXICAL_MIN_SHARED:
            return 0.0
        return shared / min(len(tokens_a), len(tokens_b))

    @classmethod
    def _content_tokens(cls, note: Note) -> Set[str]:
        """Return the set of lowercased content words from a note's title + body.

        Strips the rendered ``## Links`` section, wiki-link IDs, punctuation, very
        short tokens, and stopwords so the overlap reflects topical words.
        """
        import re

        title = note.title or ""
        body = note.content or ""
        # Drop the generated ## Links section so link IDs don't dominate overlap.
        # Only a real heading counts, never the text in prose or a fenced example.
        body = text_before_links_section(body)
        text = f"{title} {body}".lower()
        tokens = re.findall(r"[a-z0-9]+", text)
        return {
            tok
            for tok in tokens
            if len(tok) >= 3 and tok not in cls._SIMILARITY_STOPWORDS
        }

    # ------------------------------------------------------------------
    # Action-item methods (PARA / GTD)
    # ------------------------------------------------------------------

    def create_task(
        self,
        title: str,
        content: str,
        status: NoteStatus = NoteStatus.INBOX,
        tags: Optional[List[str]] = None,
        project_id: Optional[str] = None,
        area_id: Optional[str] = None,
        due_date: Optional[datetime.date] = None,
        priority: Optional[int] = None,
        recurrence_rule: Optional[str] = None,
        estimated_minutes: Optional[int] = None,
        remind_at: Optional[datetime.date] = None,
        source: NoteSource = NoteSource.MANUAL,
    ) -> Note:
        """Create a task note.

        project_id is required. area_id is auto-filled from the project if not provided.
        """
        if not project_id:
            raise ValueError(
                "Tasks must be associated with a project (project_id required)"
            )
        # Hold the write lock across routing validation AND the create so a
        # concurrent re-route of the project can't make the task inherit a stale
        # area_id between resolution and persistence (TOCTOU).
        with self._write_locked():
            project = self._get_project_for_routing(project_id)
            if project.area_id:
                if area_id and area_id != project.area_id:
                    raise ValueError(
                        f"area_id {area_id} does not match project "
                        f"{project_id} area_id {project.area_id}"
                    )
                area_id = project.area_id
            elif not area_id:
                raise ValueError(
                    "Tasks must resolve to an area from the linked project or explicit area_id"
                )
            if area_id:
                self._get_area_for_routing(area_id)
            task = Note(
                title=title,
                content=content,
                note_type=NoteType.TASK,
                tags=self._normalize_tags(tags),
                status=status,
                source=source,
                due_date=due_date,
                priority=priority,
                recurrence_rule=recurrence_rule,
                estimated_minutes=estimated_minutes,
                remind_at=remind_at,
                project_id=project_id,
                area_id=area_id,
            )
            task = self._seed_routing_links(task, parent_id=project_id)
            task = self.repository.create(task)
            self._ensure_parent_has_part_link(project_id, task.id)
        return task

    def update_task(
        self,
        note_id: str,
        *,
        status: Any = _UNSET,
        project_id: Any = _UNSET,
        due_date: Any = _UNSET,
        remind_at: Any = _UNSET,
        priority: Any = _UNSET,
        estimated_minutes: Any = _UNSET,
        recurrence_rule: Any = _UNSET,
        tags: Any = _UNSET,
    ) -> Note:
        """Update task fields (serialized by the global write lock).

        The global write lock makes the whole read-modify-write atomic against
        other writers, including the cross-note routing update that rewrites the
        project's HAS_PART link on reassignment.
        """
        with self._write_locked():
            return self._update_task_locked(
                note_id,
                status=status,
                project_id=project_id,
                due_date=due_date,
                remind_at=remind_at,
                priority=priority,
                estimated_minutes=estimated_minutes,
                recurrence_rule=recurrence_rule,
                tags=tags,
            )

    def _update_task_locked(
        self,
        note_id: str,
        *,
        status: Any = _UNSET,
        project_id: Any = _UNSET,
        due_date: Any = _UNSET,
        remind_at: Any = _UNSET,
        priority: Any = _UNSET,
        estimated_minutes: Any = _UNSET,
        recurrence_rule: Any = _UNSET,
        tags: Any = _UNSET,
    ) -> Note:
        """Update-task implementation; caller holds the write lock."""
        task = self.repository.get(note_id)
        if not task:
            raise ValueError(f"Note with ID {note_id} not found")
        if task.note_type != NoteType.TASK:
            raise ValueError(
                f"Note {note_id} is not a task (type: {task.note_type.value})"
            )

        previous_project_id = task.project_id
        previous_area_id = task.area_id
        if project_id is not _UNSET:
            if not project_id:
                raise ValueError(
                    "Tasks must be associated with a project (project_id required)"
                )
            project = self._get_project_for_routing(project_id)
            if not project.area_id:
                raise ValueError(
                    f"Project {project_id} does not have an area_id to inherit"
                )
            task.project_id = project_id
            task.area_id = project.area_id

        pending_updates = {
            "due_date": due_date,
            "remind_at": remind_at,
            "priority": priority,
            "estimated_minutes": estimated_minutes,
            "recurrence_rule": recurrence_rule,
            "tags": tags,
            "project_id": project_id,
        }
        if due_date is not _UNSET:
            task.due_date = due_date
        if remind_at is not _UNSET:
            task.remind_at = remind_at
        if priority is not _UNSET:
            task.priority = priority
        if estimated_minutes is not _UNSET:
            task.estimated_minutes = estimated_minutes
        if recurrence_rule is not _UNSET:
            task.recurrence_rule = recurrence_rule
        if tags is not _UNSET:
            task.tags = self._normalize_tags(tags)

        if any(value is not _UNSET for value in pending_updates.values()):
            task.updated_at = datetime.datetime.now()
            task = self.repository.update(task)
            if previous_area_id != task.area_id:
                task = self._sync_area_reference_link(
                    task.id, previous_area_id, task.area_id
                )
            # Like _update_note_locked, PART_OF follows the effective container:
            # the project, or the area for a task whose project was deleted.
            task = self._sync_part_of_link(
                task.id,
                previous_project_id or previous_area_id,
                task.project_id or task.area_id,
            )

        if status is not _UNSET:
            # Already inside the held write lock — call the impl directly.
            return self._update_task_status_locked(note_id, status)
        return task

    def update_task_status(self, note_id: str, new_status: NoteStatus) -> Note:
        """Update task status (serialized against all writers by the global write lock)."""
        with self._write_locked():
            return self._update_task_status_locked(note_id, new_status)

    def _update_task_status_locked(
        self, note_id: str, new_status: NoteStatus
    ) -> Note:
        """Status-update implementation; caller holds the write lock.

        Spawns a new task when a recurring one is completed.
        """
        note = self.repository.get(note_id)
        if not note:
            raise ValueError(f"Note with ID {note_id} not found")
        if note.note_type != NoteType.TASK:
            raise ValueError(
                f"Note {note_id} is not a task (type: {note.note_type.value})"
            )
        note.status = new_status
        note.updated_at = datetime.datetime.now()
        updated = self.repository.update(note)
        if new_status == NoteStatus.DONE and note.recurrence_rule:
            self._spawn_recurring_task(updated)
        return updated

    def _spawn_recurring_task(self, done_note: Note) -> Note:
        """Create the next instance of a recurring task."""
        deltas = {
            "daily": datetime.timedelta(days=1),
            "weekly": datetime.timedelta(weeks=1),
            "monthly": datetime.timedelta(days=30),
            "quarterly": datetime.timedelta(days=91),
            "yearly": datetime.timedelta(days=365),
        }
        rule = (done_note.recurrence_rule or "").lower()
        delta = deltas.get(rule)
        next_due = (
            (done_note.due_date + delta) if (done_note.due_date and delta) else None
        )
        next_remind_at = (
            (done_note.remind_at + delta) if (done_note.remind_at and delta) else None
        )

        new_task = self.create_task(
            title=done_note.title,
            content=done_note.content,
            status=NoteStatus.READY,
            tags=[tag.name for tag in done_note.tags],
            project_id=done_note.project_id,
            area_id=done_note.area_id,
            due_date=next_due,
            priority=done_note.priority,
            recurrence_rule=done_note.recurrence_rule,
            estimated_minutes=done_note.estimated_minutes,
            remind_at=next_remind_at,
            source=NoteSource.RECURRING,
        )

        # Link back to completed instance for audit trail
        new_task.add_link(done_note.id, LinkType.REFERENCE, "recurring from")
        return self.repository.update(new_task)

    def get_tasks(
        self,
        status: Optional[NoteStatus] = None,
        project_id: Optional[str] = None,
        due_date_before: Optional[datetime.date] = None,
        due_date_after: Optional[datetime.date] = None,
        priority: Optional[int] = None,
        limit: int = 50,
    ) -> List[Note]:
        """Query tasks with optional filters."""
        kwargs: Dict[str, Any] = {"note_type": NoteType.TASK}
        if status is not None:
            kwargs["status"] = status
        if due_date_before is not None:
            kwargs["due_date_before"] = due_date_before
        if due_date_after is not None:
            kwargs["due_date_after"] = due_date_after
        if priority is not None:
            kwargs["priority"] = priority
        tasks = self.repository.search(**kwargs)
        if status is None:
            tasks = [
                task
                for task in tasks
                if task.status not in {NoteStatus.DONE, NoteStatus.ARCHIVED}
            ]
        if project_id:
            project_task_ids = {
                n.id
                for n in self.repository.find_linked_notes(project_id, "outgoing")
                if n.note_type == NoteType.TASK
            }
            tasks = [t for t in tasks if t.id in project_task_ids]
        return tasks[:limit]

    def get_todays_tasks(self, include_overdue: bool = True) -> List[Note]:
        """Return tasks due today (and optionally overdue), sorted by priority then due date."""
        today = datetime.date.today()
        cutoff = today if include_overdue else today
        tasks = self.repository.search(
            note_type=NoteType.TASK,
            due_date_before=cutoff,
        )
        active_statuses = {
            NoteStatus.INBOX,
            NoteStatus.READY,
            NoteStatus.ACTIVE,
            NoteStatus.WAITING,
            NoteStatus.SCHEDULED,
        }
        tasks = [t for t in tasks if t.status in active_statuses]
        tasks.sort(
            key=lambda t: (
                -(t.priority or 0),
                t.due_date or datetime.date.max,
            )
        )
        return tasks

    def create_project_note(
        self,
        title: str,
        content: str,
        outcome: Optional[str] = None,
        deadline: Optional[datetime.date] = None,
        area_id: Optional[str] = None,
        project_id: Optional[str] = None,
        tags: Optional[List[str]] = None,
        source: NoteSource = NoteSource.MANUAL,
    ) -> Note:
        """Create a PROJECT-type note.

        Top-level projects require an ``area_id``. Subprojects pass a parent project
        through ``project_id`` and inherit that parent project's ``area_id``.
        """
        # Hold the write lock across routing validation AND the create so a
        # concurrent re-route of the parent project can't make this project/
        # subproject inherit stale routing between resolution and persistence.
        with self._write_locked():
            if project_id:
                parent_project = self._get_project_for_routing(project_id)
                if not parent_project.area_id:
                    raise ValueError(
                        f"Project {project_id} does not have an area_id to inherit"
                    )
                if area_id and area_id != parent_project.area_id:
                    raise ValueError(
                        f"area_id {area_id} does not match project "
                        f"{project_id} area_id {parent_project.area_id}"
                    )
                area_id = parent_project.area_id
            if not area_id:
                raise ValueError(
                    "Projects must be associated with an area (area_id required)"
                )
            self._get_area_for_routing(area_id)
            metadata: Dict[str, Any] = {}
            if outcome:
                metadata["outcome"] = outcome
            project = Note(
                title=title,
                content=content,
                note_type=NoteType.PROJECT,
                tags=[Tag(name=t) for t in (tags or [])],
                metadata=metadata,
                due_date=deadline,
                project_id=project_id,
                area_id=area_id,
                source=source,
            )
            project = self._seed_routing_links(project, parent_id=area_id)
            if project_id:
                project.add_link(project_id, LinkType.PART_OF)
            project = self.repository.create(project)
            self._ensure_parent_has_part_link(area_id, project.id)
            self._ensure_parent_has_part_link(project_id, project.id)
        return project

    def get_parent_project(self, project_id: str) -> Optional[Note]:
        """Return the direct parent project for a project, if any."""
        project = self._get_project_for_routing(project_id)
        if not project.project_id:
            return None
        parent = self.repository.get(project.project_id)
        if parent and parent.note_type == NoteType.PROJECT:
            return parent
        return None

    def get_subprojects(self, project_id: str) -> List[Note]:
        """Return direct child projects routed to the given project."""
        self._get_project_for_routing(project_id)
        notes = self.repository.search(project_id=project_id)
        subprojects = [
            note
            for note in notes
            if note.id != project_id and note.note_type == NoteType.PROJECT
        ]
        return sorted(subprojects, key=lambda note: note.title.lower())

    def get_project_tasks(
        self, project_id: str, status: Optional[NoteStatus] = None
    ) -> List[Note]:
        """Return all tasks linked PART_OF a project."""
        linked = self.repository.find_linked_notes(project_id, "outgoing")
        tasks = [n for n in linked if n.note_type == NoteType.TASK]
        if status is not None:
            tasks = [t for t in tasks if t.status == status]
        return tasks

    def get_project_notes(self, project_id: str) -> List[Note]:
        """Return non-task notes explicitly routed to a project."""
        self._get_project_for_routing(project_id)
        notes = self.repository.search(project_id=project_id)
        notes = [
            note
            for note in notes
            if note.id != project_id
            and note.note_type not in {NoteType.TASK, NoteType.PROJECT}
        ]
        return sorted(notes, key=lambda note: note.title.lower())

    def get_linked_projects(self, project_id: str) -> List[Note]:
        """Return directly connected projects using PART_OF/HAS_PART relationships."""
        project = self._get_project_for_routing(project_id)
        linked_projects: Dict[str, Note] = {}

        for link in project.links:
            if link.link_type not in {LinkType.PART_OF, LinkType.HAS_PART}:
                continue
            target = self.repository.get(link.target_id)
            if target and target.note_type == NoteType.PROJECT and target.id != project.id:
                linked_projects[target.id] = target

        for incoming in self.repository.find_linked_notes(project_id, "incoming"):
            if incoming.note_type != NoteType.PROJECT or incoming.id == project.id:
                continue
            if any(
                link.target_id == project_id
                and link.link_type in {LinkType.PART_OF, LinkType.HAS_PART}
                for link in incoming.links
            ):
                linked_projects[incoming.id] = incoming

        return sorted(linked_projects.values(), key=lambda note: note.title.lower())

    def create_area_note(
        self,
        title: str,
        content: str,
        cadence: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ) -> Note:
        """Create an AREA-type note (ongoing responsibility)."""
        metadata: Dict[str, Any] = {}
        if cadence:
            metadata["cadence"] = cadence
        return self.create_note(
            title=title,
            content=content,
            note_type=NoteType.AREA,
            tags=tags,
            metadata=metadata,
        )

    def get_reminders(self, limit: int = 20) -> List[Note]:
        """Return notes/tasks with remind_at <= today, sorted by remind_at ASC."""
        today = datetime.date.today()
        notes = self.repository.search(remind_at_before=today)
        notes.sort(key=lambda n: (n.remind_at or datetime.date.min))
        return notes[:limit]
