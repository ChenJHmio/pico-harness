"""Search, redaction, rediscovery, retention and cross-process output contracts."""

from __future__ import annotations

import asyncio
import hashlib
import json
import multiprocessing
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from pico.agent.loop import AgentLoop
from pico.agent.tools.base import Tool, ToolResult
from pico.agent.tools.execution import ToolExecutionContext
from pico.agent.tools.output_redaction import MASK, redact_tool_text
from pico.agent.tools.output_store import OUTPUT_META_KEY, ToolOutputStore, text_tokens
from pico.agent.tools.read_tool_result import ReadToolResultTool
from pico.agent.tools.registry import ToolRegistry
from pico.session.manager import SessionManager
from pico.utils.portable_lock import LockTimeoutError, file_lock


def save(store, text, session="cli:a", failed=False):
    return store.save(text, session_key=session, tool_name="exec", call_id="call-1", failed=failed)


class TextTool(Tool):
    name = "text"
    description = "Return a fixture"
    parameters = {"type": "object", "properties": {}}

    def __init__(self, text):
        self.text = text

    async def execute(self, **kwargs):
        return ToolResult(self.text)


@pytest.fixture
def store(tmp_path):
    item = ToolOutputStore(tmp_path)
    try:
        yield item
    finally:
        item.close()


def test_short_output_is_exact_but_remains_recoverable_after_compression(store):
    meta = save(store, "clean working tree")
    preview = store.preview("clean working tree", meta)
    assert preview == "clean working tree"
    messages = [{"role": "user", "content": "inspect"}, {"role": "tool", "content": preview, OUTPUT_META_KEY: meta}]
    messages += [{"role": "tool", "content": f"recent {n}"} for n in range(3)]
    shrunk, count = AgentLoop._emergency_shrink(messages)
    assert count == 1 and meta["result_ref"] in shrunk[1]["content"]
    assert json.loads(store.read_page(meta["result_ref"], session_key="cli:a"))["text"] == preview


def test_short_failure_retains_a_visible_status_without_pointer_tax(store):
    meta = save(store, "operation refused", failed=True)
    preview = store.preview("operation refused", meta)
    assert preview == "[Execution failed]\noperation refused" and meta["result_ref"] not in preview


def test_construction_is_lazy_but_host_activation_blocks_gc(tmp_path):
    writer = ToolOutputStore(tmp_path)
    assert not writer.root.exists()
    writer.activate()
    collector = ToolOutputStore(tmp_path, maintenance_only=True)
    assert collector.collect_garbage()["blocked_by_active_runtime"]
    writer.close()
    assert not collector.collect_garbage()["blocked_by_active_runtime"]


def test_runtime_activation_waits_for_exclusive_maintenance(tmp_path):
    writer = ToolOutputStore(tmp_path, lock_timeout=0.03)
    try:
        with file_lock(writer.root / ".maintenance.lock"):
            with pytest.raises(LockTimeoutError):
                writer.activate()
            assert writer._lease_finalizer is None
        writer.activate()
        collector = ToolOutputStore(tmp_path, maintenance_only=True)
        assert collector.collect_garbage()["blocked_by_active_runtime"]
    finally:
        writer.close()


def test_gc_cli_defaults_to_preview_and_only_applies_when_explicit(tmp_path):
    writer = ToolOutputStore(tmp_path)
    meta = save(writer, "orphan output")
    writer.close()
    script = Path(__file__).resolve().parents[1] / "scripts" / "tool_output_gc.py"
    command = [sys.executable, str(script), "--state", str(tmp_path), "--min-age-days", "0"]
    preview = subprocess.run(command, capture_output=True, text=True, check=True, timeout=15)
    assert json.loads(preview.stdout)["dry_run"] is True
    assert (writer.root / "records" / f"{meta['result_ref']}.json").exists()
    applied = subprocess.run(command + ["--apply"], capture_output=True, text=True, check=True, timeout=15)
    result = json.loads(applied.stdout)
    assert result["dry_run"] is False and result["records"] == result["blobs"] == 1
    assert not (writer.root / "records" / f"{meta['result_ref']}.json").exists()


def test_failure_preview_anchors_middle_error_without_exceeding_budget(tmp_path):
    item = ToolOutputStore(tmp_path, preview_tokens=256)
    text = "initializing environment\n" * 1000 + "RuntimeError: MIDDLE_CAUSE\n" + "generic summary\n" * 1000
    try:
        meta = save(item, text, failed=True)
        preview = item.preview(text, meta)
        assert "MIDDLE_CAUSE" in preview and meta["result_ref"] in preview
        assert text_tokens(preview) <= 256
        assert "MIDDLE_CAUSE" not in item.preview(text, save(item, text, failed=False))
    finally:
        item.close()


def test_literal_search_returns_real_line_coordinates_and_context(store):
    text = "noise\n" * 1000 + "before\nError: needle.*\nafter\n" + "noise\n" * 1000
    meta = save(store, text)
    response = store.search(meta["result_ref"], session_key="cli:a", query="needle.*", context_lines=1)
    result = json.loads(response)
    assert len(result["matches"]) == 1 and not result["has_more"]
    hit = result["matches"][0]
    assert hit["text"] == "before\nError: needle.*\nafter\n"
    assert hit["start_line"] == 1001 and hit["end_line"] == 1003
    assert hit["text"] == text[hit["offset"] : hit["end_offset"]]
    assert text_tokens(response) <= 1500


def test_search_pages_and_non_overlapping_context_advance(store):
    text = "needle\ncontext\n" * 30
    meta = save(store, text)
    offset, found = 0, []
    for _ in range(40):
        result = json.loads(
            store.search(
                meta["result_ref"],
                session_key="cli:a",
                query="needle",
                context_lines=0,
                max_matches=2,
                offset=offset,
                max_tokens=256,
            )
        )
        found.extend(hit["offset"] for hit in result["matches"])
        if not result["has_more"]:
            break
        assert result["next_offset"] > offset
        offset = result["next_offset"]
    assert len(found) == 30 and len(set(found)) == 30


def test_long_unicode_line_search_keeps_target_and_budget(store):
    text = "超长日志🙂" * 10000 + "needle" + "结尾" * 10000
    meta = save(store, text)
    raw = store.search(meta["result_ref"], session_key="cli:a", query="needle", max_tokens=256)
    hit = json.loads(raw)["matches"][0]
    assert "needle" in hit["text"] and hit["clipped"] and text_tokens(raw) <= 256
    assert hit["text"] == text[hit["offset"] : hit["end_offset"]]


def test_regex_is_optional_bounded_and_reports_timeout(store):
    meta = save(store, "line42\nline99\n")
    assert json.loads(store.search(meta["result_ref"], session_key="cli:a", query=r"line\d+", use_regex=True))[
        "matches"
    ]
    assert not json.loads(store.search(meta["result_ref"], session_key="cli:a", query=r"line\d+"))["matches"]
    bad = save(store, "a" * 20000 + "!")
    with pytest.raises(ValueError, match="timed out"):
        store.search(bad["result_ref"], session_key="cli:a", query="(a|aa)+$", use_regex=True)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"query": ""},
        {"query": "x" * 257},
        {"query": "x", "context_lines": 11},
        {"query": "x", "max_matches": 0},
        {"query": "(", "use_regex": True},
    ],
)
def test_invalid_search_inputs_fail_explicitly(store, kwargs):
    meta = save(store, "x")
    with pytest.raises(ValueError):
        store.search(meta["result_ref"], session_key="cli:a", **kwargs)


def test_search_never_crosses_session_scope(store):
    meta = save(store, "private")
    with pytest.raises(PermissionError):
        store.search(meta["result_ref"], session_key="cli:b", query="private")
    assert not json.loads(store.list_results(session_key="cli:b"))["results"]


async def test_catalog_rediscovery_and_fork_inherits_only_copied_references(store, tmp_path):
    sessions = SessionManager(tmp_path)
    parent = sessions.get_or_create("cli:a")
    meta = save(store, "first", failed=True)
    parent.add_message("user", "inspect")
    parent.add_message("tool", "first", **{OUTPUT_META_KEY: meta})
    sessions.save(parent)
    child = sessions.fork(parent.key)
    future = save(store, "parent-future")
    reader = ReadToolResultTool(store, sessions)
    response = await reader.execute_with_context(ToolExecutionContext(session_key=child.key), mode="list")
    result = json.loads(response)
    assert [row["result_ref"] for row in result["results"]] == [meta["result_ref"]]
    assert future["result_ref"] not in str(response) and response.output_page and response.output_metadata is None
    response = await reader.execute_with_context(
        ToolExecutionContext(session_key=parent.key), mode="list", failed_only=True, result_ref=meta["result_ref"]
    )
    assert [row["result_ref"] for row in json.loads(response)["results"]] == [meta["result_ref"]]
    assert response.output_metadata is None  # Even an extra ref argument cannot turn a catalog into a body page.


def test_catalog_is_bounded_and_pageable(store):
    refs = {save(store, f"output {number}")["result_ref"] for number in range(7)}
    offset, seen = 0, set()
    while True:
        page = json.loads(store.list_results(session_key="cli:a", limit=2, offset=offset, max_tokens=512))
        seen.update(row["result_ref"] for row in page["results"])
        if not page["has_more"]:
            break
        assert page["next_offset"] > offset
        offset = page["next_offset"]
    assert seen == refs


@pytest.mark.parametrize(
    ("text", "secret"),
    [
        ("API_KEY=demo_sensitive_value", "demo_sensitive_value"),
        ('{"client_secret":"demo_secret","token_count":42}', "demo_secret"),
        ("DATABASE_PASSWORD='demo-password'", "demo-password"),
        ("Authorization: Bearer ABCDEFGHIJKLMNOPQRSTUV", "ABCDEFGHIJKLMNOPQRSTUV"),
        ("postgresql://alice:demo-password@db/app", "demo-password"),
        ("key shown: ghp_abcdefghijklmnopqrstuvwxyz123456", "ghp_abcdefghijklmnopqrstuvwxyz123456"),
        ("-----BEGIN PRIVATE KEY-----\ndemo-private-body\n-----END PRIVATE KEY-----", "demo-private-body"),
    ],
)
def test_redaction_precedes_hash_disk_preview_and_retrieval(store, text, secret):
    meta = save(store, text)
    preview = store.preview(text, meta)
    body = (store.root / "blobs" / (meta["sha256"] + ".txt")).read_text(encoding="utf-8")
    assert secret not in body and secret not in preview and MASK in body
    assert hashlib.sha256(body.encode()).hexdigest() == meta["sha256"]
    assert meta["redacted"] and meta["char_count"] == len(body)
    assert secret not in store.read_page(meta["result_ref"], session_key="cli:a")
    assert redact_tool_text(body) == body
    if text.startswith("{"):
        assert json.loads(body)["token_count"] == 42


def test_search_offsets_use_redacted_text(store):
    original = "API_KEY=long_demo_value_removed_before_storage\nneedle\n"
    meta = save(store, original)
    canonical = redact_tool_text(original)
    result = json.loads(store.search(meta["result_ref"], session_key="cli:a", query="needle", context_lines=0))
    assert result["matches"][0]["offset"] == canonical.index("needle")


def test_redaction_preserves_recognizable_code_expressions_and_placeholders():
    code = (
        'api_key = os.getenv("OPENAI_API_KEY")\ntoken = create_token(user)\npassword = self.password\nTOKEN=$API_KEY\n'
    )
    assert redact_tool_text(code) == code


def test_legacy_blob_is_masked_on_read_without_silently_rewriting_old_evidence(store):
    raw = "API_KEY=legacy_demo_value"
    meta = save(store, "temporary")
    digest = hashlib.sha256(raw.encode()).hexdigest()
    legacy_body = store.root / "blobs" / (digest + ".txt")
    legacy_body.write_text(raw, encoding="utf-8")
    meta.update(version=1, sha256=digest, byte_count=len(raw.encode()), char_count=len(raw))
    (store.root / "records" / (meta["result_ref"] + ".json")).write_text(json.dumps(meta), encoding="utf-8")
    assert "legacy_demo_value" not in store.read_page(meta["result_ref"], session_key="cli:a")
    assert legacy_body.read_text(encoding="utf-8") == raw  # Explicit migration/purge is a separate operation.


async def test_main_loop_rediscovery_then_search_and_session_redaction(tmp_path, monkeypatch):
    import pico.agent.context.builder as builder_module
    from pico.providers.base import LLMProvider, LLMResponse, ToolCallRequest

    real_catalog = builder_module.LocalSkillCatalog
    monkeypatch.setattr(
        builder_module, "LocalSkillCatalog", lambda *a, **k: real_catalog(*a, **{**k, "start_watcher": False})
    )

    class Provider(LLMProvider):
        def __init__(self):
            super().__init__(api_key="test")
            self.calls = 0

        def get_default_model(self):
            return "stub"

        async def chat(self, messages, tools=None, **kwargs):
            self.calls += 1
            arguments = {}
            if self.calls == 1:
                name = "text"
            elif self.calls == 2:
                name, arguments = "read_tool_result", {"mode": "list"}
            elif self.calls == 3:
                # Tool content is wrapped as untrusted; recover the JSON object by its known envelope.
                content = messages[-1]["content"]
                start, end = content.index('{"results"'), content.rindex("}") + 1
                ref = json.loads(content[start:end])["results"][0]["result_ref"]
                name, arguments = "read_tool_result", {"result_ref": ref, "query": "ROOT_CAUSE", "context_lines": 0}
            else:
                assert "ROOT_CAUSE=missing_import" in messages[-1]["content"]
                return LLMResponse(content="recovered")
            return LLMResponse(
                content="", tool_calls=[ToolCallRequest(id=f"call-{self.calls}", name=name, arguments=arguments)]
            )

    agent = AgentLoop(provider=Provider(), workspace=tmp_path, model="stub")
    body = "API_KEY=raw_demo_credential\n" + "noise\n" * 5000 + "ROOT_CAUSE=missing_import\n" + "noise\n" * 5000
    agent.tools.register(TextTool(body))
    try:
        answer, _, messages, outcome = await agent._run_agent_loop(
            [{"role": "system", "content": "inspect"}, {"role": "user", "content": "find root cause"}],
            session_key="cli:a",
        )
        assert answer == "recovered" and outcome.status == "completed"
        session = agent.sessions.get_or_create("cli:a")
        agent._save_turn(session, messages, 1)
        agent.sessions.save(session)
        assert len(list((agent.tool_outputs.root / "records").glob("*.json"))) == 1
        for path in tmp_path.rglob("*.txt"):
            assert "raw_demo_credential" not in path.read_text(encoding="utf-8")
        for path in tmp_path.rglob("*.jsonl"):
            assert "raw_demo_credential" not in path.read_text(encoding="utf-8")
    finally:
        await agent.close()


async def test_redaction_timeout_fails_closed_without_changing_execution_status(store, monkeypatch):
    import pico.agent.tools.output_redaction as module

    class TimedOut:
        def sub(self, *args, **kwargs):
            raise TimeoutError

    monkeypatch.setattr(module, "_ASSIGNMENT", TimedOut())
    registry = ToolRegistry(output_store=store)
    registry.register(TextTool("API_KEY=raw_should_never_be_written"))
    result = await registry.execute("text", {}, context=ToolExecutionContext(session_key="cli:a"))
    assert not result.failed and result.storage_error
    assert "raw_should_never_be_written" not in str(result)
    assert not list((store.root / "records").glob("*.json"))


async def test_lock_timeout_keeps_original_tool_status_and_does_not_hang(tmp_path):
    item = ToolOutputStore(tmp_path, lock_timeout=0.05)
    text = "successful output"
    digest = hashlib.sha256(text.encode()).hexdigest()
    registry = ToolRegistry(output_store=item)
    registry.register(TextTool(text))
    try:
        with file_lock(item.root / ".locks" / (digest + ".lock")):
            result = await registry.execute("text", {}, context=ToolExecutionContext(session_key="cli:a"))
        assert not result.failed and result.storage_error and result.output_metadata is None
    finally:
        item.close()


async def test_cancelled_capture_drains_worker_before_returning(store, monkeypatch):
    entered, release = threading.Event(), threading.Event()
    original = store.save

    def slow(*args, **kwargs):
        entered.set()
        release.wait(timeout=3)
        return original(*args, **kwargs)

    monkeypatch.setattr(store, "save", slow)
    registry = ToolRegistry(output_store=store)
    registry.register(TextTool("finished output"))
    task = asyncio.create_task(registry.execute("text", {}, context=ToolExecutionContext(session_key="cli:a")))
    assert await asyncio.to_thread(entered.wait, 2)
    task.cancel()
    await asyncio.sleep(0)
    assert not task.done()
    release.set()
    with pytest.raises(asyncio.CancelledError):
        await task
    assert len(list((store.root / "records").glob("*.json"))) == 1


def test_gc_is_dry_run_by_default_and_blocks_while_runtime_alive(tmp_path):
    writer = ToolOutputStore(tmp_path)
    meta = save(writer, "orphan")
    collector = ToolOutputStore(tmp_path, maintenance_only=True)
    future = time.time() + 8 * 86400
    blocked = collector.collect_garbage(now=future, dry_run=False)
    assert blocked["blocked_by_active_runtime"] and blocked["records"] == 0 and blocked["blobs"] == 0
    writer.close()
    plan = collector.collect_garbage(now=future)
    assert plan["dry_run"] and plan["records"] == 1 and plan["blobs"] == 1
    assert (collector.root / "records" / (meta["result_ref"] + ".json")).exists()
    collector.collect_garbage(now=future, dry_run=False)
    assert not list((collector.root / "blobs").glob("*.txt"))


def test_gc_preserves_saved_forks_and_shared_bodies(tmp_path):
    writer = ToolOutputStore(tmp_path)
    original = save(writer, "shared body")
    orphan = save(writer, "shared body", session="cli:orphan")
    sessions = SessionManager(tmp_path)
    parent = sessions.get_or_create("cli:a")
    parent.add_message("user", "inspect")
    parent.add_message("tool", "preview", **{OUTPUT_META_KEY: original})
    sessions.save(parent)
    child = sessions.fork(parent.key)
    sessions.delete(parent.key)
    writer.close()
    collector = ToolOutputStore(tmp_path, maintenance_only=True)
    plan = collector.collect_garbage(now=time.time() + 8 * 86400, dry_run=False)
    assert plan["records"] == 1 and plan["blobs"] == 0
    assert not (collector.root / "records" / (orphan["result_ref"] + ".json")).exists()
    assert (collector.root / "records" / (original["result_ref"] + ".json")).exists()
    assert original["result_ref"] == child.messages[-1][OUTPUT_META_KEY]["result_ref"]


def test_gc_aborts_on_partial_session_and_never_deletes_protected_data(tmp_path):
    writer = ToolOutputStore(tmp_path)
    meta = save(writer, "orphan")
    writer.close()
    folder = tmp_path / "sessions" / "cli"
    folder.mkdir(parents=True)
    (folder / "broken.jsonl").write_text('{"partial":', encoding="utf-8")
    collector = ToolOutputStore(tmp_path, maintenance_only=True)
    with pytest.raises(ValueError):
        collector.collect_garbage(dry_run=False, now=time.time() + 8 * 86400)
    assert (collector.root / "records" / (meta["result_ref"] + ".json")).exists()


def test_gc_delete_budget_keeps_receipts_for_deferred_bodies(tmp_path):
    writer = ToolOutputStore(tmp_path)
    small = save(writer, "abc")
    large = save(writer, "longer body")
    writer.close()
    collector = ToolOutputStore(tmp_path, maintenance_only=True)
    result = collector.collect_garbage(dry_run=False, now=time.time() + 8 * 86400, max_delete_bytes=3)
    assert result["records"] == 1 and result["blobs"] == 1 and result["body_bytes"] == 3
    assert not (collector.root / "records" / (small["result_ref"] + ".json")).exists()
    assert "longer body" in collector.read_page(large["result_ref"], session_key="cli:a")


def _writer_process(state, connection):
    item = ToolOutputStore(Path(state))
    meta = save(item, "cross-process identical body")
    connection.send(meta["result_ref"])
    if connection.poll(20):
        connection.recv()
    item.close()
    connection.close()


def test_cross_process_publication_crash_releases_locks_and_gc_lease(tmp_path):
    mp = multiprocessing.get_context("spawn")
    # A forcibly terminated waiter can corrupt a shared multiprocessing.Event.
    # Independent pipes keep the crash probe isolated from the other workers.
    pipes = [mp.Pipe() for _ in range(3)]
    processes = [mp.Process(target=_writer_process, args=(str(tmp_path), child)) for _, child in pipes]
    collector = ToolOutputStore(tmp_path, maintenance_only=True)
    try:
        for process in processes:
            process.start()
        refs = []
        for parent, _ in pipes:
            assert parent.poll(15), "writer did not publish a receipt"
            refs.append(parent.recv())
        assert len(set(refs)) == 3 and len(list((collector.root / "blobs").glob("*.txt"))) == 1
        assert collector.collect_garbage(now=time.time() + 8 * 86400)["blocked_by_active_runtime"]
        processes[0].terminate()  # Only this test's child process: simulate abnormal exit.
        processes[0].join(timeout=5)
        for parent, _ in pipes[1:]:
            parent.send("close")
        for process in processes[1:]:
            if process.pid is not None:
                process.join(timeout=5)
            assert process.exitcode == 0
        plan = collector.collect_garbage(now=time.time() + 8 * 86400)
        assert not plan["blocked_by_active_runtime"] and plan["records"] == 3
    finally:
        for process in processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)
        for parent, child in pipes:
            parent.close()
            child.close()


def test_lock_timeout_and_shared_reader_rules(tmp_path):
    path = tmp_path / "lock"
    with file_lock(path, shared=True):
        with file_lock(path, shared=True, timeout=0.05):
            pass
        with pytest.raises(LockTimeoutError):
            with file_lock(path, timeout=0.05):
                pass
