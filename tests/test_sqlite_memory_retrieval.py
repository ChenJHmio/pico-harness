"""Key priority, bounded aliases, precision, isolation and old-database reuse."""

from __future__ import annotations

import sqlite3

import pytest

from pico.plugin.memory.sqlite.backend import SQLiteMemoryBackend, SQLiteMemoryConfig
from pico.utils.helpers import estimate_message_tokens


@pytest.fixture
async def backend(tmp_path):
    item = SQLiteMemoryBackend(tmp_path / "memory.db")
    await item.start()
    try:
        yield item
    finally:
        await item.stop()


@pytest.mark.parametrize(
    "query",
    ["回复语言", "回答语言", "response_language", "以后回答用什么语言？", "What language should you answer in?"],
)
async def test_reply_key_aliases_do_not_confuse_programming_language(backend, query):
    desired = await backend.remember("回复语言=中文", category="preference", key="回复语言")
    await backend.remember("编程语言=Python", category="convention", key="编程语言")
    hits = await backend.recall(query, user_id="default", top_k=5)
    assert hits and hits[0].metadata["id"] == desired
    assert all("Python" not in hit.text for hit in hits)
    assert hits[0].metadata["retrieval_method"] in {"exact_key", "alias_key"}


@pytest.mark.parametrize("query", ["测试命令", "test_command", "How do we run tests?", "这个项目怎么跑测试？"])
async def test_test_command_alias_ranks_before_similar_lint_command(backend, query):
    desired = await backend.remember("测试命令=pytest -q", category="convention", key="测试命令")
    await backend.remember("检查命令=ruff check", category="convention", key="检查命令")
    hits = await backend.recall(query, user_id="default", top_k=5)
    assert hits and hits[0].metadata["id"] == desired
    assert all("ruff" not in hit.text for hit in hits)


async def test_custom_exact_key_remains_available(backend):
    desired = await backend.remember("部署环境=staging", key="部署环境")
    hits = await backend.recall("我的部署环境是什么？", user_id="default", top_k=5)
    assert hits[0].metadata["id"] == desired
    assert hits[0].metadata["retrieval_method"] == "exact_key"


async def test_unkeyed_workflow_and_negation_are_preserved(backend):
    original = "以后不要直接修改代码，先沟通方案"
    await backend.store("s1", [{"role": "user", "content": original}])
    hits = await backend.recall("动代码之前应该做什么？", user_id="default", top_k=5)
    assert len(hits) == 1 and hits[0].text.endswith(original)
    assert hits[0].metadata["retrieval_method"] == "alias_text"


@pytest.mark.parametrize(
    "query",
    [
        "数据库连接密码是什么？",
        "数据库端口是多少？",
        "讲解SQLite事务隔离原理",
        "How is the response_language setting implemented?",
    ],
)
async def test_related_topic_does_not_answer_unknown_property(backend, query):
    await backend.remember("数据库类型=SQLite", key="数据库类型")
    await backend.remember("回复语言=中文", key="回复语言")
    assert not await backend.recall(query, user_id="default", top_k=5)


async def test_sensitive_property_can_still_be_recalled_if_explicitly_stored(backend):
    await backend.remember("数据库端口=15432", key="数据库端口")
    hits = await backend.recall("数据库端口是多少？", user_id="default", top_k=5)
    assert len(hits) == 1 and "15432" in hits[0].text


async def test_aliases_never_restore_expired_or_other_owner_values(tmp_path):
    path = tmp_path / "shared.db"
    current = SQLiteMemoryBackend(path, user_id="alice", project_id="a")
    others = [
        SQLiteMemoryBackend(path, user_id=user, project_id=project) for user, project in (("bob", "a"), ("alice", "b"))
    ]
    await current.start()
    await current.remember("回复语言=英文", key="回复语言", category="preference")
    uid = await current.remember("回复语言=中文", key="回复语言", category="preference")
    for item in others:
        await item.start()
        await item.remember("回复语言=private", key="回复语言", category="preference")
    try:
        hits = await current.recall("response_language", user_id="alice", top_k=5)
        assert [hit.metadata["id"] for hit in hits] == [uid]
        assert hits[0].metadata["revision"] == 2
    finally:
        await current.stop()
        for item in others:
            await item.stop()


async def test_multiple_topics_are_deduplicated_and_budgeted(backend):
    await backend.remember("回复语言=中文", key="回复语言")
    await backend.remember("测试命令=pytest", key="测试命令")
    hits = await backend.recall("回复语言和测试命令是什么？", user_id="default", top_k=5)
    assert len(hits) == 2 and len({hit.metadata["id"] for hit in hits}) == 2
    assert estimate_message_tokens({"role": "system", "content": "\n".join(hit.text for hit in hits)}) <= 1500
    assert len(await backend.recall("回复语言和测试命令", user_id="default", top_k=1)) == 1


async def test_budget_skips_oversized_fact_then_fills_from_more_candidates(tmp_path):
    item = SQLiteMemoryBackend(tmp_path / "budget.db", config=SQLiteMemoryConfig(recall_max_tokens=128))
    await item.start()
    try:
        await item.remember("keyword tiny")
        for index in range(6):
            await item.remember(f"keyword {index} " + "large " * 200)
        hits = await item.recall("keyword", user_id="default", top_k=1)
        assert len(hits) == 1 and "tiny" in hits[0].text
    finally:
        await item.stop()


async def test_new_index_does_not_rewrite_existing_facts(backend):
    uid = await backend.remember("回复语言=中文", key="回复语言")
    with sqlite3.connect(backend.database) as db:
        before = db.execute("SELECT * FROM memories").fetchall()
        db.execute("DROP INDEX active_key_lookup")
    await backend.stop()
    await backend.start()
    hits = await backend.recall("response_language", user_id="default", top_k=1)
    assert hits[0].metadata["id"] == uid
    with sqlite3.connect(backend.database) as db:
        assert db.execute("SELECT * FROM memories").fetchall() == before
        assert db.execute("SELECT name FROM sqlite_master WHERE name='active_key_lookup'").fetchone()
