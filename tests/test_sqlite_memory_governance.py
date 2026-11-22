"""Behavioral checks for memory scope, expiry, provenance and persistent agreements."""

from __future__ import annotations

import asyncio
import hashlib
import os
import sqlite3
from datetime import datetime, timedelta, timezone

import pytest

from pico.agent.context import ContextBuilder
from pico.context_engine.base import AssemblyContext
from pico.context_engine.segments.memory import MemorySegmentBuilder
from pico.memory_engine import TokenBudget
from pico.plugin.context import PluginContext, ServiceLocator
from pico.plugin.memory.sqlite.backend import SQLiteMemoryBackend, SQLiteMemoryConfig, make_backend
from pico.plugin.memory.sqlite.embedding import EmbeddingConfig, pack_vector
from pico.plugin.memory.sqlite.governance import PersistentMemoryBudgetError


class Vectors:
    model_id = "governance-contract:v1"

    def __init__(self):
        self.queries = []

    def start(self):
        pass

    def close(self):
        pass

    def documents(self, texts):
        return [[1, 0] for _ in texts]

    def query(self, text):
        self.queries.append(text)
        return [1, 0]


def context(query):
    return AssemblyContext(
        session_key="next-session",
        current_message=query,
        media=None,
        channel="cli",
        chat_id="alice",
        session_messages=[],
        budget=TokenBudget(100_000, 4_000, 2_000, 1_000, 93_000),
    )


@pytest.mark.parametrize("embedding", [False, True])
async def test_shared_database_user_project_and_directory_scope_with_overrides(tmp_path, embedding):
    root = tmp_path / "repo"
    (root / "src" / "nested").mkdir(parents=True)
    (root / "src-other").mkdir()
    path = tmp_path / "shared.db"
    views = [
        SQLiteMemoryBackend(
            path, user_id=user, project_id=project, workspace=root, cwd=root / directory,
            config=SQLiteMemoryConfig(embedding=EmbeddingConfig(enabled=embedding)),
            embedder=Vectors() if embedding else None,
        )
        for user, project, directory in (
            ("alice", "a", ""),
            ("alice", "a", "src/nested"),
            ("alice", "a", "src-other"),
            ("alice", "b", ""),
            ("bob", "a", ""),
        )
    ]
    for item in views:
        await item.start()
    try:
        uid = await views[0].remember("language=global", key="language", scope="user")
        await views[0].remember("language=project", key="language")
        await views[0].remember("language=directory", key="language", scope="directory", scope_path="src")
        expected = ["project", "directory", "project", "global", None]
        for view, value in zip(views, expected, strict=True):
            hits = await view.recall("language", user_id=view.user_id, top_k=5)
            assert len(hits) == (1 if value else 0)
            if value:
                assert hits[0].text.endswith("language=" + value)
            if embedding:
                semantic = await view.recall("opaque", user_id=view.user_id, top_k=5)
                assert len(semantic) == (1 if value else 0)
                if value:
                    assert semantic[0].text.endswith("language=" + value)
                    assert semantic[0].metadata["retrieval_method"] == "semantic"
        assert await views[-1].inspect(uid) is None
        assert not await views[-1].forget(uid)
        assert await views[3].forget(uid)  # same user's explicitly global record
        assert not await views[3].recall("language", user_id="alice", top_k=5)
    finally:
        for item in views:
            await item.stop()


async def test_local_override_is_resolved_before_keyword_or_semantic_matching(tmp_path):
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    item = SQLiteMemoryBackend(tmp_path / "memory.db", workspace=root, cwd=root / "src")
    await item.start()
    try:
        await item.remember("needle broad value", key="setting", scope="user")
        await item.remember("different local value", key="setting", scope="directory", scope_path="src")
        assert not await item.recall("needle", user_id="default", top_k=5)
        hits = await item.recall("setting", user_id="default", top_k=5)
        assert len(hits) == 1 and "local value" in hits[0].text
    finally:
        await item.stop()


@pytest.mark.parametrize("directory", ["", "../src", "/src", "\\src", "C:\\src", "a/../src", "a/./src"])
async def test_invalid_directory_scope_is_rejected_before_writing(tmp_path, directory):
    item = SQLiteMemoryBackend(tmp_path / "memory.db", workspace=tmp_path)
    await item.start()
    try:
        with pytest.raises(ValueError):
            await item.remember("fact", scope="directory", scope_path=directory)
        with sqlite3.connect(item.database) as db:
            assert db.execute("SELECT count(*) FROM memories").fetchone()[0] == 0
    finally:
        await item.stop()


async def test_factory_uses_host_granted_directory_and_keeps_workspace_boundary(tmp_path):
    root = tmp_path / "repo"
    (root / "src").mkdir(parents=True)
    item = make_backend(
        PluginContext(
            config={},
            services=ServiceLocator(
                workspace=root,
                state=tmp_path / "state",
                working_directory=root / "src",
                memory_user_id="alice",
            ),
        )
    )
    assert item.working_path == "src"
    await item.start()
    try:
        await item.remember("setting=local", key="setting", scope="directory", scope_path="src")
        assert await item.recall("setting", user_id="alice", top_k=1)
        with pytest.raises(ValueError, match="within the workspace"):
            SQLiteMemoryBackend(tmp_path / "other.db", workspace=root, cwd=tmp_path)
    finally:
        await item.stop()


async def test_persistent_agreements_survive_unrelated_query_and_do_not_duplicate(tmp_path):
    path = tmp_path / "memory.db"
    item = SQLiteMemoryBackend(path)
    await item.start()
    await item.store("first-session", [{"role": "user", "content": "以后先沟通方案再修改代码"}])
    await item.stop()
    second = SQLiteMemoryBackend(path)
    await second.start()
    try:
        assert not await second.recall("修一下 README", user_id="default", top_k=5)
        hits = await second.persistent_memories(user_id="default")
        assert len(hits) == 1 and hits[0].text.endswith("以后先沟通方案再修改代码")
        assert hits[0].metadata["retrieval_method"] == "persistent"
        assert not await second.persistent_memories(user_id="another-user")
        builder = MemorySegmentBuilder(ContextBuilder(workspace=tmp_path).memory, second)
        for query in ("修一下 README", "动代码之前应该做什么？"):
            segment = await builder.build(context(query))
            assert segment.text.count("以后先沟通方案再修改代码") == 1
            assert "recalled memory" in segment.text
            assert segment.meta == {"memory_hits": 1, "memory_persistent_hits": 1}
    finally:
        await second.stop()


async def test_pinning_is_explicit_for_general_facts_and_agreement_prefix_is_supported(tmp_path):
    item = SQLiteMemoryBackend(tmp_path / "memory.db")
    await item.start()
    try:
        await item.store(
            "s", [{"role": "user", "content": "项目约定：测试命令=pytest\n长期约定：修改文件前先讨论方案"}]
        )
        hits = await item.persistent_memories(user_id="default")
        assert len(hits) == 1 and "修改文件前先讨论方案" in hits[0].text
        uid = await item.remember("reply=Chinese", category="preference", key="reply", pinned=False)
        assert not (await item.inspect(uid))["pinned"]
        assert len(await item.persistent_memories(user_id="default")) == 1
    finally:
        await item.stop()


async def test_persistent_budget_rejects_write_atomically_and_never_drops_an_agreement(tmp_path):
    path = tmp_path / "memory.db"
    config = SQLiteMemoryConfig(persistent_max_items=1)
    left, right = (SQLiteMemoryBackend(path, config=config) for _ in range(2))
    await left.start()
    await right.start()
    try:
        results = await asyncio.gather(
            left.remember("first", category="preference"),
            right.remember("second", category="preference"),
            return_exceptions=True,
        )
        assert sum(isinstance(result, PersistentMemoryBudgetError) for result in results) == 1
        assert len(await left.persistent_memories(user_id="default")) == 1
        with sqlite3.connect(path) as db:
            assert db.execute("SELECT count(*) FROM memories").fetchone()[0] == 1
            assert db.execute("SELECT count(*) FROM memory_sources").fetchone()[0] == 1
    finally:
        await left.stop()
        await right.stop()


async def test_persistent_token_budget_and_reduced_read_budget_fail_visibly(tmp_path):
    path = tmp_path / "memory.db"
    item = SQLiteMemoryBackend(path, config=SQLiteMemoryConfig(persistent_max_tokens=128))
    await item.start()
    with pytest.raises(PersistentMemoryBudgetError):
        await item.remember("word " * 200, category="preference")
    assert not await item.persistent_memories(user_id="default")
    await item.stop()
    large = SQLiteMemoryBackend(path, config=SQLiteMemoryConfig(persistent_max_tokens=1024))
    await large.start()
    await large.remember("word " * 200, category="preference")
    await large.stop()
    await item.start()
    try:
        with pytest.raises(PersistentMemoryBudgetError):
            await item.persistent_memories(user_id="default")
    finally:
        await item.stop()


@pytest.mark.parametrize("embedding", [False, True])
async def test_source_hash_change_invalidates_lexical_semantic_and_persistent_paths(tmp_path, embedding):
    source = tmp_path / "pyproject.toml"
    source.write_text("runner = 'pytest'", encoding="utf-8")
    model = Vectors()
    item = SQLiteMemoryBackend(
        tmp_path / "memory.db",
        workspace=tmp_path,
        config=SQLiteMemoryConfig(embedding=EmbeddingConfig(enabled=embedding)),
        embedder=model if embedding else None,
    )
    await item.start()
    try:
        uid = await item.remember(
            "测试命令=pytest", category="convention", key="测试命令", source_path="pyproject.toml", pinned=True
        )
        hits = await item.recall("测试命令", user_id="default", top_k=5)
        assert len(hits) == 1 and hits[0].metadata["source_kind"] == "repository_file"
        assert not hits[0].metadata["verified"]  # a current file hash is not proof of factual truth
        stat = source.stat()
        source.write_text("runner = 'tox -q'", encoding="utf-8")
        os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        assert source.stat().st_size == stat.st_size and source.stat().st_mtime_ns == stat.st_mtime_ns
        assert not await item.recall("测试命令", user_id="default", top_k=5)
        assert not await item.recall("opaque", user_id="default", top_k=5)
        assert not await item.persistent_memories(user_id="default")
        record = await item.inspect(uid)
        assert record["status"] == "needs_review" and record["active"] == 1
        assert record["text"] == "测试命令=pytest" and record["source_sha256"]
        fresh = await item.remember("测试命令=tox -q", key="测试命令", source_path="pyproject.toml")
        assert (await item.inspect(uid))["status"] == "superseded"
        assert (await item.inspect(fresh))["revision"] == 2
        assert "tox -q" in (await item.recall("测试命令", user_id="default", top_k=1))[0].text
    finally:
        await item.stop()


async def test_deleted_source_stays_pending_review_even_when_file_reappears(tmp_path):
    source = tmp_path / "README.md"
    source.write_text("source", encoding="utf-8")
    item = SQLiteMemoryBackend(tmp_path / "memory.db", workspace=tmp_path)
    await item.start()
    try:
        uid = await item.remember("setting=value", key="setting", source_path="README.md")
        source.unlink()
        assert not await item.recall("setting", user_id="default", top_k=5)
        source.write_text("source", encoding="utf-8")
        assert not await item.recall("setting", user_id="default", top_k=5)
        assert (await item.inspect(uid))["status"] == "needs_review"
        with pytest.raises(ValueError):
            await item.remember("escape", source_path="../README.md")
        with pytest.raises(ValueError):
            await item.remember("bad scope", scope="user", source_path="README.md")
    finally:
        await item.stop()


async def test_expiry_and_retirement_are_persisted_and_do_not_resurrect_a_global_value(tmp_path):
    now = [datetime(2026, 11, 16, tzinfo=timezone.utc)]
    item = SQLiteMemoryBackend(tmp_path / "memory.db", now_fn=lambda: now[0])
    await item.start()
    try:
        await item.remember("setting=global", key="setting", scope="user")
        uid = await item.remember(
            "setting=temporary", key="setting", pinned=True, expires_at=now[0] + timedelta(hours=1)
        )
        assert await item.persistent_memories(user_id="default")
        now[0] += timedelta(hours=2)
        assert not await item.recall("setting", user_id="default", top_k=5)
        assert not await item.persistent_memories(user_id="default")
        assert (await item.inspect(uid))["status"] == "expired"
        assert await item.forget(uid)
        assert (await item.inspect(uid))["status"] == "forgotten"
        assert "global" in (await item.recall("setting", user_id="default", top_k=1))[0].text
        with pytest.raises(ValueError, match="timezone"):
            await item.remember("bad expiry", expires_at=datetime(2026, 11, 17))
    finally:
        await item.stop()


async def test_same_key_revisions_are_not_split_by_category(tmp_path):
    item = SQLiteMemoryBackend(tmp_path / "memory.db")
    await item.start()
    try:
        old = await item.remember("测试命令=pytest", key="测试命令", category="convention")
        new = await item.remember("测试命令=unittest", key="测试命令", category="fact")
        hits = await item.recall("测试命令", user_id="default", top_k=5)
        assert [hit.metadata["id"] for hit in hits] == [new]
        assert hits[0].metadata["revision"] == 2
        assert (await item.inspect(old))["status"] == "superseded"
    finally:
        await item.stop()


async def test_version_one_database_migrates_without_losing_facts_sources_or_vectors(tmp_path):
    path = tmp_path / "old.db"
    vector = pack_vector([1, 0])
    with sqlite3.connect(path) as db:
        db.executescript("""
            CREATE TABLE memories(id INTEGER PRIMARY KEY, uid TEXT NOT NULL UNIQUE,
                owner_id TEXT NOT NULL, project_id TEXT NOT NULL, category TEXT NOT NULL,
                fact_slot TEXT NOT NULL, fact_key TEXT, text TEXT NOT NULL, text_hash TEXT NOT NULL,
                active INTEGER NOT NULL DEFAULT 1, revision INTEGER NOT NULL,
                supersedes_id INTEGER REFERENCES memories(id), source_session TEXT NOT NULL, created_at TEXT NOT NULL);
            CREATE UNIQUE INDEX active_fact_slot ON memories(owner_id, project_id, category, fact_slot) WHERE active=1;
            CREATE TABLE memory_sources(fact_id INTEGER NOT NULL REFERENCES memories(id), session_id TEXT NOT NULL,
                message_hash TEXT NOT NULL, observed_at TEXT NOT NULL, PRIMARY KEY(fact_id, session_id, message_hash));
            CREATE VIRTUAL TABLE memories_fts USING fts5(terms);
            CREATE TABLE memory_vectors(memory_id INTEGER NOT NULL REFERENCES memories(id), model_id TEXT NOT NULL,
                text_hash TEXT NOT NULL, dimensions INTEGER NOT NULL, vector BLOB NOT NULL, vector_sha256 TEXT NOT NULL,
                PRIMARY KEY(memory_id, model_id));
            PRAGMA user_version=1;
        """)
        for number, category, text in ((1, "convention", "setting=old"), (2, "fact", "setting=new")):
            digest = hashlib.sha256(text.encode()).hexdigest()
            db.execute(
                "INSERT INTO memories VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                (
                    number,
                    f"legacy-{number}",
                    "default",
                    "default",
                    category,
                    "key:setting",
                    "setting",
                    text,
                    digest,
                    1,
                    1,
                    None,
                    "legacy-session",
                    "2026-11-15T00:00:00+00:00",
                ),
            )
            db.execute("INSERT INTO memory_sources VALUES(?,?,?,?)", (number, "legacy-session", digest, "old"))
            db.execute("INSERT INTO memories_fts VALUES(?)", ("setting " + text,))
            db.execute(
                "INSERT INTO memory_vectors VALUES(?,?,?,?,?,?)",
                (number, Vectors.model_id, digest, 2, vector, hashlib.sha256(vector).hexdigest()),
            )
    item = SQLiteMemoryBackend(path)
    await item.start()
    try:
        assert [hit.metadata["id"] for hit in await item.recall("setting", user_id="default", top_k=5)] == ["legacy-2"]
        assert (await item.inspect("legacy-1"))["status"] == "superseded"
        assert (await item.inspect("legacy-2"))["source_kind"] == "legacy"
        with sqlite3.connect(path) as db:
            assert db.execute("PRAGMA user_version").fetchone()[0] == 2
            assert db.execute("SELECT count(*) FROM memories").fetchone()[0] == 2
            assert db.execute("SELECT count(*) FROM memory_sources").fetchone()[0] == 2
            assert db.execute("SELECT count(*) FROM memory_vectors").fetchone()[0] == 2
    finally:
        await item.stop()
