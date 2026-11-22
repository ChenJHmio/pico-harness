"""Contracts for original text capture, bounded retrieval and session continuity."""

from __future__ import annotations

import json
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from types import SimpleNamespace

import pytest

from pico.agent.context.builder import ContextBuilder
from pico.agent.loop import AgentLoop
from pico.agent.tools.base import Tool, ToolResult
from pico.agent.tools.execution import ToolExecutionContext, ToolInvocation
from pico.agent.tools.output_store import OUTPUT_META_KEY, ToolOutputStore, text_tokens
from pico.agent.tools.read_tool_result import ReadToolResultTool
from pico.agent.tools.registry import ToolRegistry
from pico.agent.tools.shell import ExecTool
from pico.providers.base import LLMProvider, LLMResponse, ToolCallRequest
from pico.providers.litellm_provider import LiteLLMProvider
from pico.sandbox.interfaces import ExecResult
from pico.session.manager import SessionManager


def _save(store, text, *, session="cli:a", failed=False):
    return store.save(text, session_key=session, tool_name="exec", call_id="call", failed=failed)


def test_unicode_single_line_pages_are_bounded_lossless_and_advance(tmp_path):
    store = ToolOutputStore(tmp_path, preview_tokens=256)
    text = "开头🙂" + "中文单行内容🔎" * 500 + "结束"
    meta = _save(store, text)
    preview = store.preview(text, meta)
    assert text_tokens(preview) <= 256
    assert meta["result_ref"] in preview
    offset, chunks = 0, []
    while True:
        raw = store.read_page(meta["result_ref"], session_key="cli:a", offset=offset, max_tokens=256)
        assert text_tokens(raw) <= 256
        page = json.loads(raw)
        chunks.append(page["text"])
        if not page["has_more"]:
            break
        assert page["next_offset"] > offset
        offset = page["next_offset"]
    assert "".join(chunks) == text


def test_duplicate_bodies_share_content_but_not_call_receipts(tmp_path):
    store = ToolOutputStore(tmp_path)
    first = _save(store, "same")
    second = _save(store, "same", session="cli:b", failed=True)
    assert first["sha256"] == second["sha256"]
    assert first["result_ref"] != second["result_ref"]
    assert len(list((store.root / "blobs").glob("*.txt"))) == 1
    with pytest.raises(PermissionError):
        store.read_page(first["result_ref"], session_key="cli:b")


def test_many_simultaneous_identical_bodies_publish_once_without_sharing_errors(tmp_path):
    store = ToolOutputStore(tmp_path)
    with ThreadPoolExecutor(max_workers=8) as workers:
        records = list(workers.map(lambda _: _save(store, "identical body" * 100), range(48)))
    assert len({record["result_ref"] for record in records}) == 48
    assert len(list((store.root / "blobs").glob("*.txt"))) == 1
    for record in records:
        assert json.loads(store.read_page(record["result_ref"], session_key="cli:a"))["text"] == "identical body" * 100


@pytest.mark.parametrize("reference", ["../secret", "/etc/passwd", "result_x", "result_" + "a" * 32 + "/x"])
def test_reference_is_not_a_filesystem_path(tmp_path, reference):
    with pytest.raises(ValueError, match="invalid result_ref"):
        ToolOutputStore(tmp_path).read_page(reference, session_key="cli:a")


def test_corrupt_and_missing_outputs_fail_explicitly(tmp_path):
    store = ToolOutputStore(tmp_path)
    meta = _save(store, "evidence")
    body = store.root / "blobs" / f"{meta['sha256']}.txt"
    body.write_text("corrupt", encoding="utf-8")
    with pytest.raises(ValueError, match="integrity"):
        store.read_page(meta["result_ref"], session_key="cli:a")
    body.unlink()
    with pytest.raises(FileNotFoundError):
        store.read_page(meta["result_ref"], session_key="cli:a")


@pytest.mark.parametrize("kwargs", [{"offset": -1}, {"offset": 999}, {"max_tokens": 1}, {"max_tokens": 9000}])
def test_invalid_page_limits_are_rejected(tmp_path, kwargs):
    store = ToolOutputStore(tmp_path)
    meta = _save(store, "short")
    with pytest.raises(ValueError):
        store.read_page(meta["result_ref"], session_key="cli:a", **kwargs)


class _TextTool(Tool):
    name = "text"
    description = "return fixed evidence"
    parameters = {"type": "object", "properties": {}}

    def __init__(self, text, *, failed=False):
        self.text, self.failed, self.calls = text, failed, 0

    async def execute(self, **kwargs):
        self.calls += 1
        return ToolResult(self.text, failed=self.failed)


@pytest.mark.asyncio
async def test_registry_captures_before_preview_and_read_does_not_reexecute(tmp_path):
    store = ToolOutputStore(tmp_path, preview_tokens=256)
    registry = ToolRegistry(output_store=store)
    original = "HEAD\n" + "x " * 2000 + "CRITICAL-MIDDLE" + " y" * 2000 + "\nTAIL"
    tool = _TextTool(original, failed=True)
    registry.register(tool)
    ctx = ToolExecutionContext(session_key="cli:a", call_id="call")
    result = await registry.execute("text", {}, context=ctx)
    assert result.failed and "CRITICAL-MIDDLE" not in result
    assert text_tokens(result) <= 256
    ref = result.output_metadata["result_ref"]
    page = await registry.execute(
        "read_tool_result", {"result_ref": ref, "offset": original.index("CRITICAL-MIDDLE")}, context=ctx
    )
    assert "CRITICAL-MIDDLE" in json.loads(page)["text"]
    assert page.failed is False and json.loads(page)["execution_failed"] is True
    assert tool.calls == 1
    assert len(list((store.root / "records").glob("*.json"))) == 1
    denied = await registry.execute(
        "read_tool_result", {"result_ref": ref}, context=ToolExecutionContext(session_key="cli:other")
    )
    assert denied.failed and "does not belong" in denied


@pytest.mark.asyncio
@pytest.mark.parametrize("failed", [False, True])
async def test_disk_failure_preserves_execution_status_and_creates_no_fake_reference(tmp_path, monkeypatch, failed):
    store = ToolOutputStore(tmp_path, preview_tokens=256)
    registry = ToolRegistry(output_store=store)
    tool = _TextTool("output " * 5000, failed=failed)
    registry.register(tool)

    def full_disk(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr(store, "save", full_disk)
    result = await registry.execute("text", {}, context=ToolExecutionContext(session_key="cli:a"))
    assert result.failed is failed
    assert result.storage_error == "disk full"
    assert result.output_metadata is None
    assert "No recoverable reference" in result and "result_" not in result
    assert f"execution_failed={failed}" in result
    assert text_tokens(result) <= 256 and tool.calls == 1


@pytest.mark.asyncio
async def test_receipt_write_failure_does_not_advertise_an_unpublished_reference(tmp_path, monkeypatch):
    store = ToolOutputStore(tmp_path)
    original_write = store._atomic_write

    def fail_receipt(path, payload):
        if path.parent.name == "records":
            raise OSError("receipt write failed")
        original_write(path, payload)

    monkeypatch.setattr(store, "_atomic_write", fail_receipt)
    registry = ToolRegistry(output_store=store)
    registry.register(_TextTool("executed successfully"))
    result = await registry.execute("text", {}, context=ToolExecutionContext(session_key="cli:a"))
    assert result.failed is False and result.output_metadata is None
    assert result.storage_error == "receipt write failed"
    assert len(list((store.root / "blobs").glob("*.txt"))) == 1
    assert not (store.root / "records").exists()


@pytest.mark.asyncio
async def test_missing_session_never_exposes_an_unbounded_raw_result(tmp_path):
    registry = ToolRegistry(output_store=ToolOutputStore(tmp_path, preview_tokens=256))
    registry.register(_TextTool("large " * 5000))
    result = await registry.execute("text", {})
    assert not result.failed and result.output_metadata is None
    assert "session key" in result.storage_error and text_tokens(result) <= 256


@pytest.mark.asyncio
async def test_parallel_capture_preserves_call_ids_and_result_order(tmp_path):
    registry = ToolRegistry(output_store=ToolOutputStore(tmp_path))
    tool = _TextTool("body")
    # Concurrency safety is an explicit capability, not inferred from a tool's name.
    from pico.agent.tools.execution import ToolCapability, ToolEffect

    tool.capability = ToolCapability(effect=ToolEffect.READ, concurrency_safe=True)
    registry.register(tool)
    calls = [ToolInvocation("text", {}, ToolExecutionContext(call_id=str(i), session_key="cli:a")) for i in range(8)]
    results = await registry.execute_many(calls)
    assert [item.result.output_metadata["tool_call_id"] for item in results] == [str(i) for i in range(8)]
    assert len({item.result.output_metadata["result_ref"] for item in results}) == 8


@pytest.mark.asyncio
async def test_shell_full_middle_is_captured_before_legacy_ten_thousand_char_limit(tmp_path):
    original = "A" * 12000 + "MIDDLE-ERROR" + "Z" * 12000
    assert "MIDDLE-ERROR" not in ExecResult(original, "stderr", 7).as_text(10000)

    class Executor:
        is_sandboxed = True

        async def exec(self, *args, **kwargs):
            return ExecResult(original, "stderr", 7)

    registry = ToolRegistry(output_store=ToolOutputStore(tmp_path))
    registry.register(ExecTool(executor=Executor(), preserve_output=True))
    ctx = ToolExecutionContext(session_key="cli:a")
    result = await registry.execute("exec", {"command": "build"}, context=ctx)
    assert result.failed
    page = await registry.execute(
        "read_tool_result", {"result_ref": result.output_metadata["result_ref"], "offset": 11995}, context=ctx
    )
    assert "MIDDLE-ERROR" in json.loads(page)["text"]


@pytest.mark.asyncio
async def test_emergency_compression_save_resume_and_fork_keep_references(tmp_path):
    store = ToolOutputStore(tmp_path)
    sessions = SessionManager(tmp_path)
    session = sessions.get_or_create("cli:a")
    messages = [{"role": "user", "content": "inspect"}]
    builder = object.__new__(ContextBuilder)
    refs = []
    for index in range(6):
        text = f"evidence {index}"
        metadata = _save(store, text)
        refs.append(metadata["result_ref"])
        messages.append({"role": "assistant", "tool_calls": [{"id": str(index)}], "content": ""})
        builder.add_tool_result(
            messages, str(index), "exec", ToolResult(store.preview(text, metadata), output_metadata=metadata)
        )
    compressed, count = AgentLoop._emergency_shrink(messages)
    assert count == 3
    assert refs[0] in compressed[2]["content"]
    again, count = AgentLoop._emergency_shrink(compressed)
    assert count == 0
    assert [m.get("tool_call_id") for m in compressed] == [m.get("tool_call_id") for m in messages]
    fake_loop = SimpleNamespace(tool_outputs=store, _TOOL_RESULT_MAX_CHARS=16000, _now_fn=datetime.now)
    AgentLoop._save_turn(fake_loop, session, again, 0)
    sessions.save(session)

    # A new manager/store stands in for a process restart.
    resumed = SessionManager(tmp_path)
    child = resumed.fork("cli:a")
    assert child is not None
    reader = ReadToolResultTool(ToolOutputStore(tmp_path), resumed)
    restored = resumed.peek("cli:a")
    assert restored.messages[2][OUTPUT_META_KEY]["result_ref"] == refs[0]
    from pico.context_engine.history_trimmer import HistoryTrimmer

    selected = HistoryTrimmer.history_from_ids(restored.messages, list(range(len(restored.messages))))
    assert selected[2][OUTPUT_META_KEY]["result_ref"] == refs[0]
    assert selected[2]["_tool_output_elided"] is True
    result = await reader.execute_with_context(ToolExecutionContext(session_key=child.key), refs[0])
    assert not result.failed and json.loads(result)["text"] == "evidence 0"
    # Forking does not authorize future parent artifacts absent from copied history.
    future = _save(store, "future parent evidence")
    denied = await reader.execute_with_context(ToolExecutionContext(session_key=child.key), future["result_ref"])
    assert denied.failed
    assert OUTPUT_META_KEY not in LiteLLMProvider._sanitize_messages(restored.messages)[2]


def test_body_size_limit_is_explicit(tmp_path):
    store = ToolOutputStore(tmp_path, max_body_bytes=4)
    with pytest.raises(ValueError, match="storage limit"):
        _save(store, "too large")
    assert not (store.root / "records").exists()


def test_legacy_large_message_is_saved_before_session_shortening(tmp_path):
    store = ToolOutputStore(tmp_path)
    session = SessionManager(tmp_path).get_or_create("cli:a")
    original = "legacy " * 4000
    message = {"role": "tool", "name": "legacy_tool", "tool_call_id": "old", "content": original}
    fake_loop = SimpleNamespace(tool_outputs=store, _TOOL_RESULT_MAX_CHARS=16000, _now_fn=datetime.now)
    saved = AgentLoop._save_turn(fake_loop, session, [message], 0)[0]
    metadata = saved[OUTPUT_META_KEY]
    assert saved["_tool_output_elided"] is True
    assert metadata["failed"] is None  # A legacy string cannot prove the old execution status.
    assert message["content"] == original
    recovered = json.loads(store.read_page(metadata["result_ref"], session_key="cli:a"))
    assert recovered["text"] == original[: recovered["next_offset"]]


def test_trace_links_original_output_without_confusing_storage_and_execution_failure(tmp_path):
    from pico.tracing.semconv import tool_call

    metadata = _save(ToolOutputStore(tmp_path), "evidence")
    attributes, errors = {}, []
    span = SimpleNamespace(
        set=attributes.update,
        elapsed_ms=lambda: 1,
        artifact=lambda *args: None,
        error=errors.append,
    )
    tool_call(
        span, {"name": "exec", "params": {}, "call_id": "call"}, ToolResult("preview", output_metadata=metadata), None
    )
    assert attributes["tool.output_ref"] == metadata["result_ref"]
    assert attributes["tool.output_sha256"] == metadata["sha256"]
    tool_call(span, {"name": "exec", "params": {}}, ToolResult("preview", storage_error="disk full"), None)
    assert attributes["tool.output_storage_error"] == "disk full" and not errors


class _RecoveryProvider(LLMProvider):
    """Scripted provider verifies protocol/dispatch, not real-model reasoning quality."""

    def __init__(self, initial_tool, arguments, offset):
        super().__init__(api_key="test")
        self.initial_tool, self.arguments, self.offset = initial_tool, arguments, offset
        self.calls = 0
        self.reference = None

    def get_default_model(self):
        return "stub"

    async def chat(self, messages, tools=None, **kwargs):
        assert "read_tool_result" in {item["function"]["name"] for item in tools}
        self.calls += 1
        if self.calls == 1:
            return LLMResponse(
                content="",
                tool_calls=[ToolCallRequest(id="original", name=self.initial_tool, arguments=self.arguments)],
            )
        if self.calls == 2:
            result = messages[-1]
            assert "CRITICAL-MIDDLE" not in result["content"]
            self.reference = result[OUTPUT_META_KEY]["result_ref"]
            return LLMResponse(
                content="",
                tool_calls=[
                    ToolCallRequest(
                        id="recover",
                        name="read_tool_result",
                        arguments={"result_ref": self.reference, "offset": self.offset, "max_tokens": 256},
                    )
                ],
            )
        assert "CRITICAL-MIDDLE" in messages[-1]["content"]
        return LLMResponse(content="recovered")


@pytest.mark.asyncio
async def test_main_loop_retrieves_omitted_text_and_persists_recovery(tmp_path, monkeypatch):
    import pico.agent.context.builder as builder_module

    real_catalog = builder_module.LocalSkillCatalog
    monkeypatch.setattr(
        builder_module,
        "LocalSkillCatalog",
        lambda *args, **kwargs: real_catalog(*args, **{**kwargs, "start_watcher": False}),
    )
    original = "head " * 5000 + "CRITICAL-MIDDLE" + " tail" * 5000
    provider = _RecoveryProvider("text", {}, original.index("CRITICAL-MIDDLE"))
    agent = AgentLoop(provider=provider, workspace=tmp_path, model="stub")
    tool = _TextTool(original)
    agent.tools.register(tool)
    try:
        answer, _, messages, outcome = await agent._run_agent_loop(
            [{"role": "system", "content": "inspect"}, {"role": "user", "content": "find evidence"}],
            session_key="cli:a",
        )
        assert answer == "recovered" and outcome.status == "completed"
        assert provider.calls == 3 and tool.calls == 1
        assert [m["tool_call_id"] for m in messages if m["role"] == "tool"] == ["original", "recover"]
        session = agent.sessions.get_or_create("cli:a")
        agent._save_turn(session, messages, 1)
        agent.sessions.save(session)
        reader = ReadToolResultTool(ToolOutputStore(tmp_path), SessionManager(tmp_path))
        result = await reader.execute_with_context(
            ToolExecutionContext(session_key="cli:a"), provider.reference, offset=original.index("CRITICAL-MIDDLE")
        )
        assert "CRITICAL-MIDDLE" in json.loads(result)["text"]
    finally:
        await agent.close()


@pytest.mark.asyncio
async def test_subagent_uses_same_capture_and_retrieval_contract(tmp_path):
    from pico.agent.subagent.manager import SubagentManager, SubagentStatus

    original = "head " * 5000 + "CRITICAL-MIDDLE" + " tail" * 5000
    provider = _RecoveryProvider("exec", {"command": "inspect"}, original.index("CRITICAL-MIDDLE"))

    class Executor:
        is_sandboxed = True
        calls = 0

        async def exec(self, *args, **kwargs):
            self.calls += 1
            return ExecResult(original, "", 0)

    executor = Executor()
    manager = SubagentManager(provider=provider, workspace=tmp_path)
    outcome = await manager._run_subagent_inner(
        "child", "inspect evidence", "inspect", {"channel": "cli", "chat_id": "a", "session_key": "cli:a"}, executor
    )
    assert outcome.status is SubagentStatus.COMPLETED and outcome.result == "recovered"
    assert executor.calls == 1 and provider.calls == 3
    # Parent can retrieve the child's evidence using its own session scope.
    page = manager.output_store.read_page(
        provider.reference, session_key="cli:a", offset=original.index("CRITICAL-MIDDLE")
    )
    assert "CRITICAL-MIDDLE" in json.loads(page)["text"]
