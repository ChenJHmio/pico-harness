"""Vector/index/fusion contracts. Scripted vectors do not prove semantic quality."""

from __future__ import annotations

import asyncio
import sqlite3
import sys
import threading
from types import SimpleNamespace

import pytest

from pico.plugin.memory.sqlite.backend import SQLiteMemoryBackend, SQLiteMemoryConfig
from pico.plugin.memory.sqlite.embedding import EmbeddingConfig, FastEmbedder, normalized


class ScriptedEmbedder:
    def __init__(self, model_id="scripted:v1", mapping=None, query=(1, 0)):
        self.model_id, self.mapping, self.query_vector = model_id, mapping or {}, query
        self.document_calls, self.query_calls = [], []
        self.failure = False

    def start(self):
        pass

    def close(self):
        pass

    def documents(self, texts):
        self.document_calls.extend(texts)
        if self.failure:
            raise RuntimeError("embedding fixture unavailable")
        return [self.mapping.get(text, [1, 0]) for text in texts]

    def query(self, text):
        self.query_calls.append(text)
        return list(self.query_vector)


def make(path, model, **kwargs):
    return SQLiteMemoryBackend(
        path,
        embedder=model,
        config=SQLiteMemoryConfig(embedding=EmbeddingConfig(enabled=True, **kwargs)),
    )


async def test_semantic_candidate_without_keyword_overlap(tmp_path):
    model = ScriptedEmbedder()
    item = make(tmp_path / "memory.db", model)
    await item.start()
    try:
        uid = await item.remember("先征求用户许可，不要直接编辑文件", key="editing")
        hits = await item.recall("opaque-query-with-no-shared-words", user_id="default", top_k=5)
        assert len(hits) == 1 and hits[0].metadata["id"] == uid
        assert hits[0].metadata["retrieval_method"] == "semantic"
        assert "不要直接编辑文件" in hits[0].text
        assert hits[0].metadata["embedding_model_id"] == "scripted:v1"
    finally:
        await item.stop()


async def test_rrf_fuses_ranks_and_keeps_a_shared_hit_first(tmp_path):
    model = ScriptedEmbedder(mapping={"alpha target": [0.6, 0.8], "unrelated": [0, 1]}, query=(0, 1))
    item = make(tmp_path / "memory.db", model)
    await item.start()
    try:
        desired = await item.remember("alpha target", key="first")
        await item.remember("unrelated", key="second")
        hits = await item.recall("alpha", user_id="default", top_k=5)
        assert hits[0].metadata["id"] == desired
        assert hits[0].metadata["retrieval_method"] == "hybrid"
        assert hits[0].metadata["fusion_score"] > hits[1].metadata["fusion_score"]
    finally:
        await item.stop()


async def test_precise_key_and_alias_do_not_trigger_query_embedding(tmp_path):
    model = ScriptedEmbedder()
    item = make(tmp_path / "memory.db", model)
    await item.start()
    try:
        await item.remember("回复语言=中文", key="回复语言")
        hits = await item.recall("response_language", user_id="default", top_k=5)
        assert hits[0].metadata["retrieval_method"] == "alias_key"
        assert model.query_calls == []
    finally:
        await item.stop()


async def test_low_similarity_and_wrong_attribute_are_rejected(tmp_path):
    model = ScriptedEmbedder(query=(0, 1))
    item = make(tmp_path / "memory.db", model, min_similarity=0.7)
    await item.start()
    try:
        await item.remember("数据库类型=SQLite", key="数据库类型")
        assert not await item.recall("opaque query", user_id="default", top_k=5)
        model.query_vector = (1, 0)
        assert not await item.recall("数据库密码", user_id="default", top_k=5)
    finally:
        await item.stop()


async def test_restart_uses_persisted_vectors_and_model_change_backfills(tmp_path):
    path = tmp_path / "memory.db"
    first = make(path, ScriptedEmbedder())
    await first.start()
    await first.remember("remembered fact")
    await first.stop()
    model = ScriptedEmbedder()
    second = make(path, model)
    await second.start()
    assert not model.document_calls
    assert await second.recall("opaque", user_id="default", top_k=5)
    await second.stop()
    third_model = ScriptedEmbedder("scripted:v2", mapping={"remembered fact": [0, 1]}, query=(0, 1))
    third = make(path, third_model)
    await third.start()
    try:
        hits = await third.recall("opaque", user_id="default", top_k=5)
        assert third_model.document_calls == ["remembered fact"]
        assert hits[0].metadata["embedding_model_id"] == "scripted:v2"
        with sqlite3.connect(path) as db:
            assert db.execute("SELECT count(DISTINCT model_id) FROM memory_vectors").fetchone()[0] == 2
    finally:
        await third.stop()


async def test_lexical_database_backfills_without_rewriting_facts(tmp_path):
    path = tmp_path / "memory.db"
    old = SQLiteMemoryBackend(path)
    await old.start()
    uid = await old.remember("old factual text")
    await old.stop()
    model = ScriptedEmbedder()
    new = make(path, model)
    await new.start()
    try:
        hits = await new.recall("opaque", user_id="default", top_k=5)
        assert hits[0].metadata["id"] == uid and model.document_calls == ["old factual text"]
    finally:
        await new.stop()


async def test_inactive_and_foreign_vectors_never_return(tmp_path):
    path = tmp_path / "shared.db"
    item = make(path, ScriptedEmbedder())
    await item.start()
    forgotten = await item.remember("forgotten value", key="key")
    await item.forget(forgotten)
    old = await item.remember("old revision", key="key")
    current = await item.remember("current revision", key="key")
    others = [
        SQLiteMemoryBackend(path, user_id=owner, project_id=project, config=item.config, embedder=ScriptedEmbedder())
        for owner, project in (("other", "default"), ("default", "other"))
    ]
    try:
        for other in others:
            await other.start()
            await other.remember("private value")
        hits = await item.recall("opaque", user_id="default", top_k=5)
        assert [hit.metadata["id"] for hit in hits] == [current]
        assert all(hit.metadata["id"] not in {old, forgotten} for hit in hits)
    finally:
        await item.stop()
        for other in others:
            await other.stop()


async def test_index_failure_preserves_fact_and_sync_repairs_it(tmp_path):
    model = ScriptedEmbedder()
    item = make(tmp_path / "memory.db", model)
    await item.start()
    try:
        model.failure = True
        with pytest.raises(RuntimeError, match="fixture unavailable"):
            await item.remember("durable pending fact")
        with sqlite3.connect(item.database) as db:
            assert db.execute("SELECT count(*) FROM memories").fetchone()[0] == 1
            assert db.execute("SELECT count(*) FROM memory_vectors").fetchone()[0] == 0
        model.failure = False
        assert await item.sync_embeddings() == 1
        assert await item.recall("opaque", user_id="default", top_k=5)
    finally:
        await item.stop()


@pytest.mark.parametrize("vectors", [[], [[0, 0]], [[float("nan"), 1]], [[1, float("inf")]], [["1", 2]]])
async def test_bad_provider_vectors_are_not_published(tmp_path, monkeypatch, vectors):
    model = ScriptedEmbedder()
    item = make(tmp_path / "memory.db", model)
    await item.start()
    monkeypatch.setattr(model, "documents", lambda _: vectors)
    try:
        with pytest.raises(ValueError):
            await item.remember("fact remains durable")
        with sqlite3.connect(item.database) as db:
            assert db.execute("SELECT count(*) FROM memory_vectors").fetchone()[0] == 0
    finally:
        await item.stop()


async def test_dimension_drift_and_corrupt_payload_fail_explicitly(tmp_path):
    model = ScriptedEmbedder()
    item = make(tmp_path / "memory.db", model)
    await item.start()
    try:
        await item.remember("first fact")
        model.query_vector = (1, 0, 0)
        with pytest.raises(ValueError, match="dimensions differ"):
            await item.recall("opaque", user_id="default", top_k=5)
        model.query_vector = (1, 0)
        with sqlite3.connect(item.database) as db:
            db.execute("UPDATE memory_vectors SET vector=X'00000000'")
        with pytest.raises(ValueError, match="checksum"):
            await item.recall("opaque", user_id="default", top_k=5)
        assert await item.sync_embeddings(force=True) == 1
        assert await item.recall("opaque", user_id="default", top_k=5)
        model.mapping["drifting fact"] = [1, 0, 0]
        with pytest.raises(ValueError, match="dimensions changed"):
            await item.remember("drifting fact")
    finally:
        await item.stop()


async def test_disabled_embeddings_need_no_optional_import(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "fastembed", None)
    item = SQLiteMemoryBackend(tmp_path / "memory.db")
    await item.start()
    await item.remember("language=Python", key="language")
    assert await item.recall("language", user_id="default", top_k=1)
    await item.stop()


async def test_enabled_missing_dependency_is_a_visible_startup_error(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "fastembed", None)
    item = SQLiteMemoryBackend(
        tmp_path / "memory.db", config=SQLiteMemoryConfig(embedding=EmbeddingConfig(enabled=True))
    )
    with pytest.raises(RuntimeError, match="memory-embeddings"):
        await item.start()
    await item.stop()


async def test_cancelled_embedding_write_finishes_before_stop(tmp_path, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    model = ScriptedEmbedder()
    item = make(tmp_path / "memory.db", model)
    await item.start()

    def slow(texts):
        entered.set()
        release.wait(timeout=5)
        return [[1, 0] for _ in texts]

    monkeypatch.setattr(model, "documents", slow)
    task = asyncio.create_task(item.remember("pending fact"))
    assert await asyncio.to_thread(entered.wait, 2)
    task.cancel()
    close = asyncio.create_task(item.stop())
    await asyncio.sleep(0)
    assert not close.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    await close
    with sqlite3.connect(item.database) as db:
        assert db.execute("SELECT count(*) FROM memory_vectors").fetchone()[0] == 1


async def test_corpus_limit_fails_instead_of_indexing_a_silent_subset(tmp_path):
    path = tmp_path / "memory.db"
    old = SQLiteMemoryBackend(path)
    await old.start()
    await old.remember("first fact")
    await old.remember("second fact")
    await old.stop()
    model = ScriptedEmbedder()
    item = make(path, model, max_scan_vectors=1)
    try:
        with pytest.raises(RuntimeError, match="exceeds max_scan_vectors"):
            await item.start()
        assert model.document_calls == []
        with sqlite3.connect(path) as db:
            assert db.execute("SELECT count(*) FROM memories WHERE active=1").fetchone()[0] == 2
            assert db.execute("SELECT count(*) FROM memory_vectors").fetchone()[0] == 0
    finally:
        await item.stop()


async def test_concurrent_revision_is_not_published_as_a_live_vector(tmp_path, monkeypatch):
    path = tmp_path / "memory.db"
    writer = SQLiteMemoryBackend(path)
    await writer.start()
    await writer.remember("old value", key="setting")
    entered, release = threading.Event(), threading.Event()
    model = ScriptedEmbedder()
    item = make(path, model)

    def slow(texts):
        entered.set()
        release.wait(timeout=5)
        return [[1, 0] for _ in texts]

    monkeypatch.setattr(model, "documents", slow)
    task = asyncio.create_task(item.start())
    try:
        assert await asyncio.to_thread(entered.wait, 2)
        current = await writer.remember("current value", key="setting")
        release.set()
        await task
        with sqlite3.connect(path) as db:
            assert db.execute("SELECT count(*) FROM memory_vectors").fetchone()[0] == 0
        assert await item.sync_embeddings() == 1
        hits = await item.recall("opaque", user_id="default", top_k=5)
        assert [hit.metadata["id"] for hit in hits] == [current]
    finally:
        release.set()
        await task
        await item.stop()
        await writer.stop()


def test_local_adapter_fingerprints_weights_and_obeys_offline_mode(tmp_path, monkeypatch):
    arguments = []

    class Tiny:
        def __init__(self, **kwargs):
            arguments.append(kwargs)
            from pathlib import Path

            path = Path(kwargs["cache_dir"]) / "model.onnx"
            path.parent.mkdir(parents=True, exist_ok=True)
            if not path.exists():
                path.write_bytes(b"fixture weights")

        def passage_embed(self, texts, **kwargs):
            return iter([[1, 0] for _ in texts])

        def query_embed(self, text):
            return iter([[0, 1]])

    monkeypatch.setitem(sys.modules, "fastembed", SimpleNamespace(TextEmbedding=Tiny))
    monkeypatch.setattr("pico.plugin.memory.sqlite.embedding.importlib.metadata.version", lambda _: "test-version")
    first = FastEmbedder(EmbeddingConfig(enabled=True), tmp_path)
    first.start()
    identity = first.model_id
    assert arguments[-1]["local_files_only"] is True
    assert arguments[-1]["providers"] == ["CPUExecutionProvider"]
    assert first.documents(["fact"]) == [[1, 0]] and first.query("query") == [0, 1]
    first.close()
    (first.cache / "model.onnx").write_bytes(b"changed fixture weights")
    second = FastEmbedder(EmbeddingConfig(enabled=True), tmp_path)
    second.start()
    assert second.model_id != identity
    second.close()


def test_normalization_supports_iterables_without_consuming_twice():
    assert normalized(iter([3.0, 4.0])) == [0.6, 0.8]
