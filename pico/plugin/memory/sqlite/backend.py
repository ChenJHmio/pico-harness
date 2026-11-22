"""Offline factual memory: explicit user statements, SQLite/WAL, lexical FTS5.

This is not an LLM fact extractor; local embeddings are an optional retrieval lane. Assistant
claims, tool outputs and arbitrary conversation text are not promoted to facts.
Explicit key=value updates supersede old revisions; semantic contradictions are
not guessed. Each backend is bound to a trusted user and project at construction.
"""

from __future__ import annotations

import asyncio
import hashlib
import re
import sqlite3
import unicodedata
import uuid
from contextlib import closing
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from pydantic import BaseModel, ConfigDict, Field

from pico.memory_engine.backend import Memory
from pico.plugin.context import PluginContext
from pico.plugin.memory.sqlite.embedding import (
    Embedder,
    EmbeddingConfig,
    FastEmbedder,
    normalized,
    pack_vector,
    unpack_vector,
)
from pico.plugin.memory.sqlite.governance import (
    PersistentMemoryBudgetError,
    effective_rows,
    file_evidence,
    is_descendant,
    relative_directory,
    utc_time,
    working_path,
)
from pico.plugin.memory.sqlite.retrieval import candidate_priority, matches_required_aspects, plan_query
from pico.product import get_project_state_dir
from pico.utils.helpers import estimate_message_tokens
from pico.utils.persisted_payload import sanitize_persisted_text
from pico.utils.portable_lock import file_lock

_CATEGORIES = {"fact", "preference", "convention", "decision"}
_SCHEMA_VERSION = 2
_PREFIXES = (
    ("convention", r"^(?:长期约定|协作约定|persistent agreement)\s*[:：]\s*(.+)$"),
    ("convention", r"^(?:项目约定|项目规范|project convention)\s*[:：]\s*(.+)$"),
    ("decision", r"^(?:设计决策|项目决策|decision)\s*[:：]\s*(.+)$"),
    ("preference", r"^(?:偏好|preference)\s*[:：]\s*(.+)$"),
    ("fact", r"^(?:请记住|记住|长期记住|please remember\b|remember\b)\s*[:：]?\s*(.+)$"),
    ("preference", r"^((?:(?:以后|今后)\s*(?:请|先|不要|别|默认|都|用|回复|回答|必须)|我偏好|我更喜欢|i prefer\b).+)$"),
)
_PATTERNS = [(category, re.compile(pattern, re.IGNORECASE)) for category, pattern in _PREFIXES]
_STOP_WORDS = {"a", "an", "the", "is", "are", "i", "my", "what", "how", "please", "remember", "to", "of"}


class SQLiteMemoryConfig(BaseModel):
    model_config = ConfigDict(extra="forbid")
    database: str | None = None
    recall_max_tokens: int = Field(default=1500, ge=128, le=8192)
    max_fact_chars: int = Field(default=2000, ge=64, le=16000)
    max_facts_per_store: int = Field(default=32, ge=1, le=256)
    persistent_max_tokens: int = Field(default=512, ge=128, le=8192)
    persistent_max_items: int = Field(default=8, ge=1, le=100)
    embedding: EmbeddingConfig = Field(default_factory=EmbeddingConfig)


def _normalize(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).split())


def _tokens(text: str) -> list[str]:
    """English/code words plus CJK bigrams, without a native segmentation package."""
    text = unicodedata.normalize("NFKC", text).casefold()
    words = re.findall(r"[a-z0-9_]+", text)
    for run in re.findall(r"[\u3400-\u9fff]+", text):
        words.extend([run] if len(run) == 1 else [run[index : index + 2] for index in range(len(run) - 1)])
    return list(dict.fromkeys(word for word in words if word not in _STOP_WORDS))


@dataclass(frozen=True)
class _Fact:
    text: str
    category: str
    key: str | None
    source_hash: str
    scope: str = "project"
    scope_path: str = ""
    source_kind: str = "user_declared"
    source_path: str | None = None
    source_sha256: str | None = None
    expires_at: str | None = None
    pinned: bool = False


class SQLiteMemoryBackend:
    def __init__(
        self,
        database: Path,
        *,
        user_id: str = "default",
        project_id: str = "default",
        config: SQLiteMemoryConfig | None = None,
        embedder: Embedder | None = None,
        workspace: Path | None = None,
        cwd: Path | None = None,
        now_fn: Callable[[], datetime] | None = None,
    ):
        if not user_id.strip() or not project_id.strip():
            raise ValueError("memory user_id and project_id must be non-empty")
        self.database = database
        self.user_id, self.project_id = user_id, project_id
        self.config = config or SQLiteMemoryConfig()
        self.workspace = workspace.resolve() if workspace is not None else None
        self.cwd = (cwd or workspace).resolve() if (cwd or workspace) is not None else None
        self.working_path = working_path(self.workspace, self.cwd)
        self._now = now_fn or (lambda: datetime.now(timezone.utc))
        if embedder is not None and not self.config.embedding.enabled:
            raise ValueError("an injected embedder requires embedding.enabled=true")
        self._embedder = embedder
        self._gate = asyncio.Lock()
        self._started = False

    async def _worker(self, function, *args):
        # A cancelled coroutine must not release the lifecycle lock while SQLite
        # is still committing in its worker thread. Drain before propagating cancel.
        task = asyncio.create_task(asyncio.to_thread(function, *args))
        cancelled = None
        while not task.done():
            try:
                await asyncio.shield(task)
            except asyncio.CancelledError as exc:
                cancelled = exc
            except Exception:
                break
        try:
            return task.result()
        finally:
            if cancelled is not None:
                raise cancelled

    def _connect(self):
        connection = sqlite3.connect(self.database, timeout=5, isolation_level=None)
        connection.row_factory = sqlite3.Row
        try:
            connection.execute("PRAGMA foreign_keys=ON")
            connection.execute("PRAGMA synchronous=FULL")
        except BaseException:
            connection.close()
            raise
        return connection

    def _initialize(self):
        self.database.parent.mkdir(parents=True, exist_ok=True)
        with file_lock(self.database.with_suffix(self.database.suffix + ".init.lock")):
            with closing(self._connect()) as db:
                version = db.execute("PRAGMA user_version").fetchone()[0]
                if version not in (0, 1, _SCHEMA_VERSION):
                    raise RuntimeError(f"unsupported SQLite memory schema version: {version}")
                db.execute("PRAGMA journal_mode=WAL")
                db.execute("BEGIN IMMEDIATE")
                try:
                    db.execute("""CREATE TABLE IF NOT EXISTS memories (
                        id INTEGER PRIMARY KEY, uid TEXT NOT NULL UNIQUE,
                        owner_id TEXT NOT NULL, project_id TEXT NOT NULL,
                        category TEXT NOT NULL, fact_slot TEXT NOT NULL, fact_key TEXT,
                        text TEXT NOT NULL, text_hash TEXT NOT NULL,
                        active INTEGER NOT NULL DEFAULT 1, revision INTEGER NOT NULL,
                        supersedes_id INTEGER REFERENCES memories(id),
                        source_session TEXT NOT NULL, created_at TEXT NOT NULL
                    )""")
                    columns = {row[1] for row in db.execute("PRAGMA table_info(memories)")}
                    additions = {
                        "scope": "TEXT NOT NULL DEFAULT 'project'",
                        "scope_path": "TEXT NOT NULL DEFAULT ''",
                        "source_kind": "TEXT NOT NULL DEFAULT 'legacy'",
                        "source_path": "TEXT",
                        "source_sha256": "TEXT",
                        "last_checked_at": "TEXT",
                        "expires_at": "TEXT",
                        "status": "TEXT NOT NULL DEFAULT 'active'",
                        "pinned": "INTEGER NOT NULL DEFAULT 0",
                    }
                    for name, definition in additions.items():
                        if name not in columns:
                            db.execute(f"ALTER TABLE memories ADD COLUMN {name} {definition}")
                    if version < 2:
                        db.execute("DROP INDEX IF EXISTS active_fact_slot")
                        db.execute("""UPDATE memories SET active=0 WHERE active=1 AND id NOT IN (
                            SELECT max(id) FROM memories WHERE active=1
                            GROUP BY owner_id, project_id, scope, scope_path, fact_slot)""")
                        db.execute("""UPDATE memories SET status=CASE WHEN EXISTS(
                            SELECT 1 FROM memories next WHERE next.supersedes_id=memories.id
                            OR (next.owner_id=memories.owner_id AND next.project_id=memories.project_id
                            AND next.scope=memories.scope AND next.scope_path=memories.scope_path
                            AND next.fact_slot=memories.fact_slot AND next.active=1))
                            THEN 'superseded' ELSE 'forgotten' END WHERE active=0""")
                    db.execute("""CREATE UNIQUE INDEX IF NOT EXISTS active_fact_slot
                        ON memories(owner_id, project_id, scope, scope_path, fact_slot) WHERE active=1""")
                    db.execute("""CREATE INDEX IF NOT EXISTS active_key_lookup
                        ON memories(owner_id, project_id, fact_slot) WHERE active=1""")
                    db.execute("""CREATE TABLE IF NOT EXISTS memory_sources (
                        fact_id INTEGER NOT NULL REFERENCES memories(id),
                        session_id TEXT NOT NULL, message_hash TEXT NOT NULL, observed_at TEXT NOT NULL,
                        PRIMARY KEY(fact_id, session_id, message_hash)
                    )""")
                    db.execute("CREATE VIRTUAL TABLE IF NOT EXISTS memories_fts USING fts5(terms)")
                    db.execute("DELETE FROM memories_fts WHERE rowid IN (SELECT id FROM memories WHERE active=0)")
                    db.execute("""CREATE TABLE IF NOT EXISTS memory_vectors (
                        memory_id INTEGER NOT NULL REFERENCES memories(id),
                        model_id TEXT NOT NULL, text_hash TEXT NOT NULL,
                        dimensions INTEGER NOT NULL, vector BLOB NOT NULL, vector_sha256 TEXT NOT NULL,
                        PRIMARY KEY(memory_id, model_id)
                    )""")
                    db.execute(f"PRAGMA user_version={_SCHEMA_VERSION}")
                    db.execute("COMMIT")
                except BaseException:
                    if db.in_transaction:
                        db.execute("ROLLBACK")
                    raise

    async def start(self) -> None:
        async with self._gate:
            if not self._started:
                await self._worker(self._initialize)
                await self._worker(self._refresh_validity)
                if self.config.embedding.enabled:
                    if self._embedder is None:
                        self._embedder = FastEmbedder(self.config.embedding, self.database.parent / "models")
                    await self._worker(self._embedder.start)
                    if not self._embedder.model_id:
                        raise ValueError("embedding model_id must be non-empty")
                    await self._worker(self._index_missing)
                self._started = True

    async def stop(self) -> None:
        async with self._gate:
            if self._embedder is not None:
                await self._worker(self._embedder.close)
            self._started = False

    def _require_started(self):
        if not self._started:
            raise RuntimeError("SQLite memory backend has not been started")

    def _fact(
        self,
        text: str,
        category: str,
        key: str | None,
        source_hash: str,
        *,
        scope: str = "project",
        scope_path: str = "",
        source_path: str | None = None,
        expires_at: str | datetime | None = None,
        pinned: bool | None = None,
    ) -> _Fact:
        text = sanitize_persisted_text(text).strip()
        if category not in _CATEGORIES or not text:
            raise ValueError("invalid memory category or empty fact")
        if len(text) > self.config.max_fact_chars:
            raise ValueError("memory fact exceeds max_fact_chars")
        if key is not None and (not key.strip() or len(key) > 80):
            raise ValueError("memory key must contain 1 to 80 characters")
        if scope not in {"user", "project", "directory"}:
            raise ValueError("memory scope must be user, project or directory")
        if scope == "directory":
            if self.workspace is None:
                raise ValueError("directory-scoped memory requires a trusted workspace")
            scope_path = relative_directory(scope_path)
        elif scope_path:
            raise ValueError("scope_path is only valid for directory memory")
        source_sha256, source_kind = None, "user_declared"
        if source_path is not None:
            if scope == "user":
                raise ValueError("file-backed facts require project or directory scope")
            source_path, source_sha256 = file_evidence(self.workspace, source_path)
            source_kind = "repository_file"
        expiry = utc_time(expires_at).isoformat() if expires_at is not None else None
        if expiry is not None and utc_time(expiry) <= utc_time(self._now()):
            raise ValueError("expires_at must be in the future")
        pin = (category == "preference" and source_kind == "user_declared") if pinned is None else pinned
        if not isinstance(pin, bool):
            raise ValueError("pinned must be a boolean")
        return _Fact(
            text,
            category,
            key.strip() if key else None,
            source_hash,
            scope,
            scope_path,
            source_kind,
            source_path,
            source_sha256,
            expiry,
            pin,
        )

    def _extract(self, messages: list[dict[str, Any]]) -> list[_Fact]:
        facts = []
        for message in messages:
            if message.get("role") != "user":
                continue
            content = message.get("content", "")
            if isinstance(content, list):
                content = "\n".join(
                    part.get("text", "")
                    for part in content
                    if isinstance(part, dict) and part.get("type") == "text" and isinstance(part.get("text"), str)
                )
            if not isinstance(content, str):
                continue
            source_hash = hashlib.sha256(content.encode("utf-8")).hexdigest()
            fenced = False
            for line in content.splitlines():
                if line.lstrip().startswith(("```", "~~~")):
                    fenced = not fenced
                    continue
                if fenced or line.lstrip().startswith(">"):
                    continue
                for sentence in re.findall(r"[^。！？]+[。！？]?", line.strip()):
                    question = sentence.rstrip().endswith(("?", "？"))
                    sentence = sentence.strip().rstrip("。！")
                    for category, pattern in _PATTERNS:
                        if pattern is _PATTERNS[-1][1] and question:
                            continue
                        matched = pattern.fullmatch(sentence.strip())
                        if matched is None:
                            continue
                        text = matched.group(1).strip()
                        key_value = re.fullmatch(r"([^=\n]{1,80})\s*=\s*(.+)", text)
                        key = key_value.group(1).strip() if key_value else None
                        agreement = pattern is _PATTERNS[0][1]
                        facts.append(self._fact(text, category, key, source_hash, pinned=True if agreement else None))
                        break
        if len(facts) > self.config.max_facts_per_store:
            raise ValueError("too many explicit facts in one store() call")
        return facts

    def _owned_rows(self, db):
        return db.execute(
            """SELECT * FROM memories WHERE owner_id=? AND active=1
            AND (scope='user' OR project_id=?)""",
            (self.user_id, self.project_id),
        ).fetchall()

    def _effective_visible(self, rows, path: str | None = None):
        path = self.working_path if path is None else path
        rows = [row for row in rows if row["scope"] != "directory" or is_descendant(path, row["scope_path"])]
        # Resolve scope overrides before status/relevance so an expired local
        # value cannot accidentally resurrect a broad, contradictory value.
        return [row for row in effective_rows(rows) if row["status"] == "active"]

    def _visible_rows(self, db):
        return self._effective_visible(self._owned_rows(db))

    def _install_visible_ids(self, db):
        db.execute("CREATE TEMP TABLE visible_memory_ids(id INTEGER PRIMARY KEY)")
        db.executemany("INSERT INTO visible_memory_ids VALUES(?)", ((row["id"],) for row in self._visible_rows(db)))

    def _refresh_validity(self):
        now = utc_time(self._now())
        with closing(self._connect()) as db:
            changes = []
            for row in self._owned_rows(db):
                if row["status"] != "active":
                    continue
                status = "active"
                if row["expires_at"] and utc_time(row["expires_at"]) <= now:
                    status = "expired"
                elif row["source_path"]:
                    try:
                        _, digest = file_evidence(self.workspace, row["source_path"])
                        if digest != row["source_sha256"]:
                            status = "needs_review"
                    except (OSError, ValueError):
                        status = "needs_review"
                if status != "active" or row["source_path"]:
                    changes.append((status, now.isoformat(), row["id"]))
            if changes:
                db.execute("BEGIN IMMEDIATE")
                try:
                    db.executemany(
                        "UPDATE memories SET status=?, last_checked_at=? WHERE id=? AND active=1 AND status='active'",
                        changes,
                    )
                    db.execute("COMMIT")
                except BaseException:
                    if db.in_transaction:
                        db.execute("ROLLBACK")
                    raise

    @staticmethod
    def _memory_text(row):
        label = "Repository-backed" if row["source_kind"] == "repository_file" else "User-provided"
        text = f"{label} {row['category']}: {row['text']}"
        if row["source_path"]:
            text += f" [source: {row['source_path']}]"
        return text

    def _assert_persistent_budget(self, db, *, all_directories: bool = False):
        # Check every directory represented by this project's current agreements.
        owned = self._owned_rows(db)
        paths = {self.working_path}
        if all_directories:
            paths |= {""} | {row["scope_path"] for row in owned if row["scope"] == "directory" and row["pinned"]}
        for path in paths:
            rows = [row for row in self._effective_visible(owned, path) if row["pinned"]]
            text = "\n".join(self._memory_text(row) for row in rows)
            if len(rows) > self.config.persistent_max_items or (
                text
                and estimate_message_tokens({"role": "system", "content": text}) > self.config.persistent_max_tokens
            ):
                raise PersistentMemoryBudgetError(
                    "persistent agreements exceed their budget; shorten/unpin an agreement or increase "
                    "persistent_max_items/persistent_max_tokens"
                )

    def _store(self, session_id: str, facts: list[_Fact]) -> list[str]:
        now = utc_time(self._now()).isoformat()
        ids = []
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                for fact in facts:
                    project_id = "" if fact.scope == "user" else self.project_id
                    digest = hashlib.sha256(_normalize(fact.text).encode("utf-8")).hexdigest()
                    slot = "key:" + _normalize(fact.key).casefold() if fact.key else "content:" + digest
                    old = db.execute(
                        """SELECT * FROM memories WHERE owner_id=? AND project_id=? AND scope=?
                        AND scope_path=? AND fact_slot=? AND active=1""",
                        (self.user_id, project_id, fact.scope, fact.scope_path, slot),
                    ).fetchone()
                    same_policy = old is not None and all(
                        old[name] == value
                        for name, value in (
                            ("source_kind", fact.source_kind),
                            ("source_path", fact.source_path),
                            ("source_sha256", fact.source_sha256),
                            ("expires_at", fact.expires_at),
                            ("pinned", int(fact.pinned)),
                            ("category", fact.category),
                        )
                    )
                    if old is not None and old["status"] == "active" and old["text_hash"] == digest and same_policy:
                        row_id, uid = old["id"], old["uid"]
                    else:
                        previous = (
                            old
                            or db.execute(
                                """SELECT id, revision FROM memories WHERE owner_id=? AND project_id=?
                            AND scope=? AND scope_path=? AND fact_slot=? ORDER BY revision DESC, id DESC LIMIT 1""",
                                (self.user_id, project_id, fact.scope, fact.scope_path, slot),
                            ).fetchone()
                        )
                        if old is not None:
                            db.execute("UPDATE memories SET active=0, status='superseded' WHERE id=?", (old["id"],))
                            db.execute("DELETE FROM memories_fts WHERE rowid=?", (old["id"],))
                        uid = f"mem_{uuid.uuid4().hex}"
                        cursor = db.execute(
                            """INSERT INTO memories(uid, owner_id, project_id, category, fact_slot, fact_key,
                            text, text_hash, revision, supersedes_id, source_session, created_at,
                            scope, scope_path, source_kind, source_path, source_sha256, last_checked_at,
                            expires_at, pinned)
                            VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                            (
                                uid,
                                self.user_id,
                                project_id,
                                fact.category,
                                slot,
                                fact.key,
                                fact.text,
                                digest,
                                previous["revision"] + 1 if previous else 1,
                                previous["id"] if previous else None,
                                session_id,
                                now,
                                fact.scope,
                                fact.scope_path,
                                fact.source_kind,
                                fact.source_path,
                                fact.source_sha256,
                                now if fact.source_path else None,
                                fact.expires_at,
                                int(fact.pinned),
                            ),
                        )
                        row_id = cursor.lastrowid
                        terms = " ".join(_tokens(fact.text + " " + (fact.key or "")))
                        db.execute("INSERT INTO memories_fts(rowid, terms) VALUES(?,?)", (row_id, terms))
                    db.execute(
                        "INSERT OR IGNORE INTO memory_sources VALUES(?,?,?,?)",
                        (row_id, session_id, fact.source_hash, now),
                    )
                    ids.append(uid)
                self._assert_persistent_budget(db, all_directories=True)
                db.execute("COMMIT")
            except BaseException:
                if db.in_transaction:
                    db.execute("ROLLBACK")
                raise
        return ids

    async def store(self, session_id: str, messages: list[dict[str, Any]]) -> None:
        if not session_id:
            raise ValueError("source session_id is required")
        facts = self._extract(messages)
        async with self._gate:
            self._require_started()
            if facts:
                await self._worker(self._refresh_validity)
                ids = await self._worker(self._store, session_id, facts)
                if self._embedder is not None:
                    await self._worker(self._index_missing, ids)

    async def remember(
        self,
        text: str,
        *,
        category: str = "fact",
        key: str | None = None,
        source_session: str = "manual",
        scope: str = "project",
        scope_path: str = "",
        source_path: str | None = None,
        expires_at: str | datetime | None = None,
        pinned: bool | None = None,
    ) -> str:
        """Explicit application API; ownership never comes from model-generated fields."""
        if not source_session:
            raise ValueError("source_session is required")
        fact = self._fact(
            text,
            category,
            key,
            hashlib.sha256(text.encode("utf-8")).hexdigest(),
            scope=scope,
            scope_path=scope_path,
            source_path=source_path,
            expires_at=expires_at,
            pinned=pinned,
        )
        async with self._gate:
            self._require_started()
            await self._worker(self._refresh_validity)
            ids = await self._worker(self._store, source_session, [fact])
            if self._embedder is not None:
                await self._worker(self._index_missing, ids)
            return ids[0]

    def _index_missing(self, uids: list[str] | None = None, force: bool = False) -> int:
        if self._embedder is None:
            return 0
        with closing(self._connect()) as db:
            rows = db.execute(
                """SELECT m.*, v.text_hash AS vector_text_hash FROM memories m
                LEFT JOIN memory_vectors v ON v.memory_id=m.id AND v.model_id=?
                WHERE m.owner_id=? AND (m.project_id=? OR m.scope='user')
                AND m.active=1 AND m.status='active' ORDER BY m.id LIMIT ?""",
                (self._embedder.model_id, self.user_id, self.project_id, self.config.embedding.max_scan_vectors + 1),
            ).fetchall()
        if len(rows) > self.config.embedding.max_scan_vectors:
            raise RuntimeError("embedding corpus exceeds max_scan_vectors; configure a larger limit or vector index")
        wanted = set(uids) if uids is not None else None
        rows = [
            row
            for row in rows
            if (wanted is None or row["uid"] in wanted) and (force or row["vector_text_hash"] != row["text_hash"])
        ]
        written = 0
        size = self.config.embedding.batch_size
        for offset in range(0, len(rows), size):
            batch = rows[offset : offset + size]
            vectors = self._embedder.documents([row["text"] for row in batch])
            if len(vectors) != len(batch):
                raise ValueError("embedding provider returned the wrong vector count")
            vectors = [normalized(vector) for vector in vectors]
            if len({len(vector) for vector in vectors}) > 1:
                raise ValueError("embedding provider returned inconsistent dimensions")
            with closing(self._connect()) as db:
                db.execute("BEGIN IMMEDIATE")
                try:
                    dimensions = db.execute(
                        """SELECT DISTINCT v.dimensions FROM memory_vectors v JOIN memories m ON m.id=v.memory_id
                        WHERE v.model_id=? AND m.owner_id=? AND (m.project_id=? OR m.scope='user')
                        AND m.active=1 AND m.status='active'
                        AND v.text_hash=m.text_hash""",
                        (self._embedder.model_id, self.user_id, self.project_id),
                    ).fetchall()
                    if any(value[0] != len(vectors[0]) for value in dimensions):
                        raise ValueError("embedding dimensions changed under the same model identity")
                    for row, vector in zip(batch, vectors, strict=True):
                        # Another runtime may have revised/forgotten this fact during inference.
                        live = db.execute("SELECT active, text_hash FROM memories WHERE id=?", (row["id"],)).fetchone()
                        if not live or not live["active"] or live["text_hash"] != row["text_hash"]:
                            continue
                        payload = pack_vector(vector)
                        db.execute(
                            "INSERT OR REPLACE INTO memory_vectors VALUES(?,?,?,?,?,?)",
                            (
                                row["id"],
                                self._embedder.model_id,
                                row["text_hash"],
                                len(vector),
                                payload,
                                hashlib.sha256(payload).hexdigest(),
                            ),
                        )
                        written += 1
                    db.execute("COMMIT")
                except BaseException:
                    if db.in_transaction:
                        db.execute("ROLLBACK")
                    raise
        return written

    async def sync_embeddings(self, *, force: bool = False) -> int:
        """Repair pending vectors; force=True also replaces current-model cached vectors."""
        async with self._gate:
            self._require_started()
            if self._embedder is None:
                raise RuntimeError("memory embeddings are disabled")
            await self._worker(self._refresh_validity)
            return await self._worker(self._index_missing, None, force)

    def _semantic_candidates(self, query: str, plan):
        if self._embedder is None:
            return []
        with closing(self._connect()) as db:
            self._install_visible_ids(db)
            rows = db.execute(
                """SELECT m.*, v.dimensions, v.vector, v.vector_sha256 FROM memories m
                JOIN memory_vectors v ON v.memory_id=m.id AND v.model_id=? AND v.text_hash=m.text_hash
                JOIN visible_memory_ids visible ON visible.id=m.id
                WHERE m.active=1 AND m.status='active' ORDER BY m.id LIMIT ?""",
                (self._embedder.model_id, self.config.embedding.max_scan_vectors + 1),
            ).fetchall()
        if len(rows) > self.config.embedding.max_scan_vectors:
            raise RuntimeError("embedding corpus exceeds max_scan_vectors")
        rows = [row for row in rows if matches_required_aspects(row, plan)]
        if not rows:
            return []
        query_vector = normalized(self._embedder.query(query[:4000]))
        candidates = []
        for row in rows:
            if hashlib.sha256(row["vector"]).hexdigest() != row["vector_sha256"]:
                raise ValueError("persisted embedding checksum mismatch; run sync_embeddings(force=True)")
            vector = unpack_vector(row["vector"], row["dimensions"])
            if len(vector) != len(query_vector):
                raise ValueError("embedding query/document dimensions differ")
            similarity = max(-1.0, min(1.0, sum(a * b for a, b in zip(vector, query_vector, strict=True))))
            if similarity >= self.config.embedding.min_similarity:
                candidates.append((similarity, row))
        candidates.sort(key=lambda pair: (-pair[0], -pair[1]["id"]))
        return candidates[: self.config.embedding.candidate_limit]

    def _recall(self, query: str, top_k: int) -> list[Memory]:
        self._refresh_validity()
        plan = plan_query(query, _tokens)
        if not plan.expanded_terms:
            return []
        expression = " OR ".join('"' + term + '"' for term in plan.expanded_terms)
        pool_size = min(max(top_k * 8, 32), 200)
        with closing(self._connect()) as db:
            self._install_visible_ids(db)
            by_id = {}
            slots = tuple(dict.fromkeys((*plan.exact_slots, *plan.alias_slots)))
            if slots:
                placeholders = ",".join("?" for _ in slots)
                keyed = db.execute(
                    f"""SELECT m.*, NULL AS rank FROM memories m JOIN visible_memory_ids visible ON visible.id=m.id
                    WHERE m.active=1 AND m.status='active' AND fact_slot IN ({placeholders}) ORDER BY m.id DESC LIMIT ?""",
                    (*slots, pool_size),
                ).fetchall()
                by_id.update((row["id"], row) for row in keyed)
            lexical = db.execute(
                """SELECT m.*, bm25(memories_fts) AS rank FROM memories_fts
                JOIN memories m ON m.id=memories_fts.rowid
                JOIN visible_memory_ids visible ON visible.id=m.id
                WHERE memories_fts MATCH ? AND m.active=1 AND m.status='active'
                ORDER BY rank, m.id DESC LIMIT ?""",
                (expression, pool_size),
            ).fetchall()
            by_id.update((row["id"], row) for row in lexical)
        ranked = [
            (priority, row)
            for row in by_id.values()
            if (priority := candidate_priority(row, plan, _tokens)) is not None
        ]
        ranked.sort(key=lambda item: item[0])
        similarities, fusion_scores = {}, {}
        pinned = [(priority, row) for priority, row in ranked if priority[0] < 2]
        covered_groups = {
            group.name
            for group in plan.groups
            if any(row["fact_slot"] in {"key:" + _normalize(key).casefold() for key in group.keys} for _, row in pinned)
        }
        structured_answer = bool(pinned) and (not plan.groups or len(covered_groups) == len(plan.groups))
        if self._embedder is not None and not structured_answer:
            semantic = self._semantic_candidates(query, plan)
            if semantic:
                priorities = {row["id"]: priority for priority, row in ranked}
                fused_rows = {row["id"]: row for _, row in ranked}
                # Reciprocal rank fusion combines ranks, never incomparable BM25/cosine scales.
                for position, (_, row) in enumerate(ranked, 1):
                    fusion_scores[row["id"]] = 1.0 / (60 + position)
                for position, (similarity, row) in enumerate(semantic, 1):
                    similarities[row["id"]] = similarity
                    fused_rows.setdefault(row["id"], row)
                    fusion_scores[row["id"]] = fusion_scores.get(row["id"], 0) + 1.0 / (60 + position)
                ranked = []
                for memory_id, row in fused_rows.items():
                    old = priorities.get(memory_id)
                    if old is not None and old[0] < 2:
                        priority = old
                    else:
                        method = "hybrid" if old and memory_id in similarities else (old[-1] if old else "semantic")
                        priority = (2, -fusion_scores[memory_id], 0, -memory_id, method)
                    ranked.append((priority, row))
                ranked.sort(key=lambda item: item[0])
        hits = []
        for priority, row in ranked:
            text = self._memory_text(row)
            # Return whole facts only, so truncation cannot drop a negation.
            combined = "\n".join([hit.text for hit in hits] + [text])
            if estimate_message_tokens({"role": "system", "content": combined}) > self.config.recall_max_tokens:
                continue
            hits.append(
                Memory(
                    text=text,
                    score=1.0 / (len(hits) + 1),
                    metadata={
                        "id": row["uid"],
                        "category": row["category"],
                        "fact_key": row["fact_key"],
                        "source_session": row["source_session"],
                        "revision": row["revision"],
                        "created_at": row["created_at"],
                        "user_provided": row["source_kind"] in {"user_declared", "legacy"},
                        "verified": False,
                        **self._governance_metadata(row),
                        "retrieval_method": priority[-1],
                        "query_groups": [group.name for group in plan.groups],
                        "semantic_similarity": similarities.get(row["id"]),
                        "fusion_score": fusion_scores.get(row["id"]),
                        "embedding_model_id": self._embedder.model_id if row["id"] in similarities else None,
                    },
                )
            )
            if len(hits) >= min(top_k, 50):
                break
        return hits

    @staticmethod
    def _governance_metadata(row):
        return {
            name: row[name]
            for name in (
                "scope",
                "scope_path",
                "source_kind",
                "source_path",
                "source_sha256",
                "last_checked_at",
                "expires_at",
                "status",
                "pinned",
            )
        }

    def _persistent_memories(self):
        self._refresh_validity()
        with closing(self._connect()) as db:
            self._assert_persistent_budget(db)
            rows = sorted((row for row in self._visible_rows(db) if row["pinned"]), key=lambda row: row["fact_slot"])
        return [
            Memory(
                text=self._memory_text(row),
                score=1.0,
                metadata={
                    "id": row["uid"],
                    "category": row["category"],
                    "fact_key": row["fact_key"],
                    "source_session": row["source_session"],
                    "revision": row["revision"],
                    "user_provided": row["source_kind"] in {"user_declared", "legacy"},
                    "verified": False,
                    "retrieval_method": "persistent",
                    **self._governance_metadata(row),
                },
            )
            for row in rows
        ]

    async def persistent_memories(self, *, user_id: str) -> list[Memory]:
        """Query-independent agreements with a separate, non-dropping body budget."""
        if user_id != self.user_id:
            return []
        async with self._gate:
            self._require_started()
            return await self._worker(self._persistent_memories)

    async def inspect(self, memory_id: str) -> dict | None:
        """Read provenance/status for this trusted owner, including retired revisions."""

        def read():
            self._refresh_validity()
            with closing(self._connect()) as db:
                row = db.execute(
                    """SELECT * FROM memories WHERE uid=? AND owner_id=?
                    AND (project_id=? OR scope='user')""",
                    (memory_id, self.user_id, self.project_id),
                ).fetchone()
                return dict(row) if row else None

        async with self._gate:
            self._require_started()
            return await self._worker(read)

    async def recall(
        self,
        query: str,
        *,
        user_id: str | None = None,
        agent_id: str | None = None,
        top_k: int,
    ) -> list[Memory]:
        # User-track only. Unknown/ambiguous owners never receive another user's facts.
        if user_id != self.user_id or agent_id is not None or top_k <= 0:
            return []
        async with self._gate:
            self._require_started()
            return await self._worker(self._recall, query, top_k)

    def _forget(self, memory_id: str) -> bool:
        with closing(self._connect()) as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                row = db.execute(
                    """SELECT id FROM memories WHERE uid=? AND owner_id=?
                    AND (project_id=? OR scope='user') AND active=1""",
                    (memory_id, self.user_id, self.project_id),
                ).fetchone()
                if row:
                    db.execute("UPDATE memories SET active=0, status='forgotten' WHERE id=?", (row["id"],))
                    db.execute("DELETE FROM memories_fts WHERE rowid=?", (row["id"],))
                db.execute("COMMIT")
                return row is not None
            except BaseException:
                if db.in_transaction:
                    db.execute("ROLLBACK")
                raise

    async def forget(self, memory_id: str) -> bool:
        """Soft-delete a scoped fact; keep historical provenance for inspection."""
        async with self._gate:
            self._require_started()
            return await self._worker(self._forget, memory_id)

    async def feedback(self, signals: dict[str, Any]) -> None:
        pass


def make_backend(ctx: PluginContext) -> SQLiteMemoryBackend:
    config = SQLiteMemoryConfig.model_validate(ctx.config)
    state = ctx.services.state or get_project_state_dir(ctx.services.workspace)
    database = Path(config.database).expanduser() if config.database else Path("user_memory/sqlite/memory.db")
    if not database.is_absolute():
        database = state / database
    project = str(ctx.services.workspace.expanduser().resolve())
    project_id = hashlib.sha256(project.encode("utf-8")).hexdigest()
    return SQLiteMemoryBackend(
        database,
        user_id=ctx.services.memory_user_id,
        project_id=project_id,
        config=config,
        workspace=ctx.services.workspace,
        cwd=ctx.services.working_directory,
    )
