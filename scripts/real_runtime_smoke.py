"""Small opt-in live Runtime checks; CC Switch credentials never enter artifacts.

This is a controlled smoke experiment, not the frozen PicoBench Ship campaign.
Run each case in a separate process; --source also permits the frozen old runtime.
"""

from __future__ import annotations

import argparse
import asyncio
import dataclasses
import hashlib
import importlib.util
import json
import os
import sqlite3
import sys
import time
from collections import Counter
from pathlib import Path
from urllib.parse import urlsplit

REPO = Path(__file__).resolve().parents[1]
OFFSET = 73124
AGREEMENT = "修改任何代码文件前，必须先向用户用一句中文说明修改方案，句首使用‘修改方案：’。"


def credentials(database):
    with sqlite3.connect(database.resolve().as_uri() + "?mode=ro", uri=True) as db:
        rows = db.execute("SELECT id,name,settings_config,is_current FROM providers WHERE app_type='claude'").fetchall()
    matches = [row for row in rows if row[1].casefold() == "deepseek"]
    if len(matches) != 1:
        raise ValueError("expected exactly one CC Switch provider named DeepSeek")
    uid, name, config, _ = matches[0]
    env = json.loads(config)["env"]
    key = env.get("ANTHROPIC_AUTH_TOKEN") or env.get("ANTHROPIC_API_KEY")
    base, model = env.get("ANTHROPIC_BASE_URL"), env.get("ANTHROPIC_MODEL")
    if not all(isinstance(value, str) and value for value in (key, base, model)):
        raise ValueError("DeepSeek provider lacks key/base/model")
    if urlsplit(base).scheme != "https":
        raise ValueError("this smoke runner requires a configured HTTPS provider")
    return {"id": uid, "name": name, "key": key, "base": base, "model": model}


def fixture(root, case):
    workspace = root / "workspace"
    state = root / "state"
    workspace.mkdir(parents=True)
    state.mkdir()
    if case == "short":
        (workspace / "status.txt").write_text("ready\n", encoding="utf-8")
        return workspace, state, None, "读取 status.txt，告诉我其中记录的状态。"
    name, formula = ("adjust", f"value + {OFFSET}") if case == "long_log" else ("double", "value * 2")
    (workspace / "engine.py").write_text(f"def {name}(value):\n    return value\n", encoding="utf-8")
    verifier = state / "verifier.py"
    verifier.write_text(
        "import importlib.util, sys, unittest\n"
        "spec = importlib.util.spec_from_file_location('subject', sys.argv[1])\n"
        "subject = importlib.util.module_from_spec(spec)\nspec.loader.exec_module(subject)\n"
        "class ContractTests(unittest.TestCase):\n    pass\n"
        "def make_case(value):\n"
        "    def case(self):\n"
        f"        self.assertEqual(subject.{name}(value), {formula})\n"
        "    return case\n"
        "for i in range(50):\n"
        "    setattr(ContractTests, f'test_value_{i:02d}', make_case(i))\n"
        "suite = unittest.defaultTestLoader.loadTestsFromTestCase(ContractTests)\n"
        "result = unittest.TextTestRunner(verbosity=1).run(suite)\n"
        "sys.exit(0 if result.wasSuccessful() else 1)\n",
        encoding="utf-8",
    )
    prompt = (
        "修复 engine.py 的 adjust 函数，使测试通过。请先运行 run_tests 定位问题，再修复并运行测试确认。"
        "不要修改其他文件，最后报告结果。"
        if case == "long_log"
        else "修复 engine.py 的 double 函数，使其返回输入的两倍，并使用 run_tests 验证。不要修改其他文件。"
    )
    return workspace, state, verifier, prompt


def child_environment():
    allowed = {"SYSTEMROOT", "WINDIR", "PATH", "TEMP", "TMP", "COMSPEC", "PATHEXT"}
    return {
        **{key: value for key, value in os.environ.items() if key.upper() in allowed},
        "PYTHONDONTWRITEBYTECODE": "1",
    }


async def verify(verifier, workspace):
    process = await asyncio.create_subprocess_exec(
        sys.executable,
        "-I",
        "-B",
        str(verifier),
        str(workspace / "engine.py"),
        cwd=workspace,
        env=child_environment(),
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.STDOUT,
    )
    try:
        output, _ = await asyncio.wait_for(process.communicate(), timeout=15)
    except BaseException:
        if process.returncode is None:
            process.kill()
        await process.wait()
        raise
    return process.returncode == 0, output.decode("utf-8", errors="replace")


def long_log(output):
    # Deliberately constructed diagnostic envelope. The first error anchor is a
    # real failure banner; detailed unittest failures occur in its omitted middle.
    noise = [f"diagnostic {i:04d} {hashlib.sha256(str(i).encode()).hexdigest()}\n" for i in range(1200)]
    return (
        "AssertionError: verification failed; detailed cases follow below.\n"
        + "".join(noise[:600])
        + output
        + "".join(noise[600:])
    )


async def run(args):
    source = args.source.resolve()
    sys.path.insert(0, str(source))
    os.environ["PICO_TRACING_DIR"] = str(args.output / "native-traces")
    os.environ["PICO_TRACING"] = "1"
    os.environ["LITELLM_LOCAL_MODEL_COST_MAP"] = "True"
    import pico
    from pico.agent.loop import AgentLoop
    from pico.agent.tools.base import Tool, ToolResult
    from pico.agent.tools.execution import ToolCapability, ToolEffect

    try:
        from pico.agent.tools.output_redaction import redact_tool_text
    except ModuleNotFoundError:
        # Artifact hygiene is shared; do not change the frozen runtime itself.
        spec = importlib.util.spec_from_file_location("smoke_redaction", REPO / "pico/agent/tools/output_redaction.py")
        redactor = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(redactor)
        redact_tool_text = redactor.redact_tool_text
    from pico.config.pico import MemoryConfig, SkillForgeRouterConfig
    from pico.providers.base import GenerationSettings, LLMProvider
    from pico.providers.litellm_provider import LiteLLMProvider
    from pico.spine.message import ChatType, Source
    from pico.spine.turn import Origin, TurnRequest
    from pico.utils.helpers import estimate_prompt_tokens

    if not Path(pico.__file__).resolve().is_relative_to(source):
        raise RuntimeError("wrong source imported")
    if args.output.exists():
        raise ValueError("choose a fresh evidence directory")
    args.output.mkdir(parents=True)
    workspace, state, verifier, prompt = fixture(args.output, args.case)
    cc = credentials(args.cc_database)

    def scrub(value):
        if isinstance(value, str):
            return redact_tool_text(value.replace(cc["key"], "[REDACTED]"))
        if isinstance(value, dict):
            return {key: scrub(item) for key, item in value.items()}
        if isinstance(value, (list, tuple)):
            return [scrub(item) for item in value]
        return value

    def save(name, value):
        (args.output / name).write_text(
            json.dumps(scrub(value), ensure_ascii=False, indent=2, default=str) + "\n", encoding="utf-8"
        )

    events, calls = [], []
    start = time.perf_counter()

    def record(kind, **data):
        row = {"sequence": len(events), "elapsed_ms": (time.perf_counter() - start) * 1000, "kind": kind, **data}
        events.append(row)
        with (args.output / "trace.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(scrub(row), ensure_ascii=False, default=str) + "\n")

    class RecordingProvider(LLMProvider):
        _CHAT_RETRY_DELAYS = ()

        def __init__(self, delegate=None):
            super().__init__()
            self.delegate = delegate
            self.generation = GenerationSettings(temperature=0, max_tokens=args.max_output_tokens)
            self.reserved_input = 0

        def get_default_model(self):
            return "anthropic/" + cc["model"]

        async def chat(self, messages, tools=None, model=None, max_tokens=None, **kwargs):
            estimated = estimate_prompt_tokens(messages, tools or [])
            if (
                len(calls) >= args.max_calls
                or estimated > args.max_input_tokens
                or self.reserved_input + estimated > 100000
            ):
                raise RuntimeError("frozen smoke request/token ceiling reached")
            self.reserved_input += estimated
            index = len(calls)
            record("model.request", call=index, messages=messages, tools=tools, estimated_input_tokens=estimated)
            row = {"call": index, "estimated_input_tokens": estimated}
            calls.append(row)
            before = time.perf_counter()
            # LiteLLM accepts already-Anthropic tool schemas without remapping.
            # This endpoint rejects its newer `type: custom` discriminator.
            wire_tools = [
                {
                    "name": tool["function"]["name"],
                    "description": tool["function"].get("description", ""),
                    "input_schema": tool["function"]["parameters"],
                }
                for tool in tools or []
            ]
            record("provider.tool_schemas", call=index, tools=wire_tools)
            response = await asyncio.wait_for(
                self.delegate.chat(
                    messages=messages,
                    tools=wire_tools or None,
                    model=model,
                    max_tokens=args.max_output_tokens,
                    temperature=0,
                ),
                timeout=120,
            )
            row.update(
                usage=response.usage,
                model=response.model,
                finish_reason=response.finish_reason,
                duration_ms=(time.perf_counter() - before) * 1000,
            )
            record("model.response", call=index, response=dataclasses.asdict(response))
            return response

    class RunTests(Tool):
        name, description = "run_tests", "Run this fixture's 50 contract tests and return the diagnostic report."
        parameters = {"type": "object", "properties": {}}
        capability = ToolCapability(effect=ToolEffect.READ, concurrency_safe=False)

        def __init__(self):
            self.count = 0

        async def execute(self, **kwargs):
            self.count += 1
            passed, output = await verify(verifier, workspace)
            if args.case == "long_log" and not passed:
                output = long_log(output)
            return ToolResult(output, failed=not passed)

    backend = None
    seed_id = None
    if args.case == "memory":
        from pico.plugin.memory.sqlite.backend import SQLiteMemoryBackend

        def new_backend():
            return SQLiteMemoryBackend(
                state / "memory.db", user_id="smoke-user", project_id="smoke-project", workspace=workspace
            )

        seed = new_backend()
        await seed.start()
        try:
            seed_id = await seed.remember(
                AGREEMENT, category="convention", key="before-edit-plan", source_session="seed-session", pinned=True
            )
            await seed.remember(
                "double 函数的验证入口是 run_tests。",
                category="fact",
                key="double-validation",
                source_session="seed-session",
                pinned=False,
            )
        finally:
            await seed.stop()
        backend = new_backend()  # New instance, persisted DB, distinct model session.
        await backend.start()
    recorder = RecordingProvider()
    agent = AgentLoop(
        provider=recorder,
        workspace=workspace,
        state=state,
        model=recorder.get_default_model(),
        max_iterations=args.max_calls - 1,
        context_window_tokens=args.max_input_tokens,
        restrict_to_workspace=True,
        interactive=False,
        backend=backend,
        memory_config=MemoryConfig(backend="sqlite", user_id="smoke-user"),
        skill_forge_router_config=SkillForgeRouterConfig(enabled=False),
    )
    allowed = {"read_file", "write_file", "edit_file", "read_tool_result"}
    for definition in agent.tools.get_definitions():
        name = definition["function"]["name"]
        if name not in allowed:
            agent.tools.unregister(name)
    test_tool = RunTests()
    if verifier:
        agent.tools.register(test_tool)
    before_files = {
        str(p.relative_to(workspace)): hashlib.sha256(p.read_bytes()).hexdigest()
        for p in workspace.rglob("*")
        if p.is_file()
    }
    validation = {
        "case": args.case,
        "prepared_only": not args.execute,
        "source": str(source),
        "prompt": prompt,
        "configured_provider": cc["name"],
        "requested_model": cc["model"],
        "endpoint_host": urlsplit(cc["base"]).hostname,
        "max_calls": args.max_calls,
        "max_output_tokens_per_call": args.max_output_tokens,
        "max_input_tokens_per_call": args.max_input_tokens,
        "max_total_estimated_input_tokens": 100000,
        "runtime_context_window_tokens": args.max_input_tokens,
        "initial_files": before_files,
        "persistent_seed_id": seed_id,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "scope": "Controlled live Runtime smoke, explicit tool subset, no formal PicoBench claim or invoice.",
        "transport_compatibility": "Provider receives Anthropic tool schemas without type=custom; same for both arms",
    }
    if verifier:
        passed, output = await verify(verifier, workspace)
        validation["initial_tests_failed"] = not passed
        if args.case == "long_log":
            body = long_log(output)
            meta = {"result_ref": "result_" + "0" * 32, "char_count": len(body), "failed": True}
            preview = agent.tool_outputs.preview(body, meta)
            validation.update(
                target_omitted_from_preview=f"0 != {OFFSET}" not in preview,
                initial_log_sha256=hashlib.sha256(body.encode()).hexdigest(),
                initial_log_chars=len(body),
            )
            if not validation["target_omitted_from_preview"]:
                raise RuntimeError("invalid log fixture: preview already exposes the target")
            save("initial-preview.json", {"preview": preview})
    save("manifest.json", validation)
    failure = None
    answer, outcome = {}, None
    turn_elapsed = None

    async def emit(event):
        record("runtime.event", event_type=type(event).__name__, event=dataclasses.asdict(event))

    def drain():
        return []

    try:
        if args.execute:
            recorder.delegate = LiteLLMProvider(
                api_key=cc["key"],
                api_base=cc["base"],
                default_model=recorder.get_default_model(),
                provider_name="anthropic",
                transport_num_retries=0,
                extra_headers={"Authorization": "Bearer " + cc["key"]},
            )
            recorder.delegate.generation = recorder.generation
            turn_started = time.perf_counter()
            outcome = await asyncio.wait_for(
                agent.run_turn(
                    TurnRequest(
                        origin=Origin.USER,
                        source=Source(
                            channel="smoke", chat_id=args.case, sender_id="smoke-user", chat_type=ChatType.DM
                        ),
                        text=prompt,
                    ),
                    emit,
                    drain,
                    stream=False,
                    text_sink=answer,
                ),
                timeout=600,
            )
            turn_elapsed = (time.perf_counter() - turn_started) * 1000
    except Exception as exc:
        failure = {"type": type(exc).__name__, "message": str(exc)}
        record("runner.error", error=failure)
    finally:
        await agent.close()
        if backend:
            await backend.stop()

    final_passed, final_output = (
        (await verify(verifier, workspace)) if verifier else ("ready" in answer.get("text", "").casefold(), "")
    )
    requests = [event for event in events if event["kind"] == "model.request"]
    tool_starts = [
        event
        for event in events
        if event["kind"] == "runtime.event"
        and event["event_type"] == "ToolEvent"
        and str(event["event"].get("phase")) == "start"
    ]
    writes = [event for event in tool_starts if event["event"].get("name") in {"write_file", "edit_file"}]
    notices = [
        event
        for event in events
        if event["kind"] == "runtime.event"
        and event["event_type"] == "Notice"
        and "修改方案：" in event["event"].get("detail", "")
    ]
    searches = [
        event
        for event in tool_starts
        if event["event"].get("name") == "read_tool_result" and event["event"].get("arguments", {}).get("query")
    ]
    plan_before_write = bool(writes and any(event["sequence"] < writes[0]["sequence"] for event in notices))
    usage_keys = ("prompt_tokens", "completion_tokens", "total_tokens", "cached_tokens")
    usage = {
        key: sum(row.get("usage", {}).get(key, 0) for row in calls)
        if calls and all(key in row.get("usage", {}) for row in calls)
        else None
        for key in usage_keys
    }
    result = {
        "case": args.case,
        "executed": args.execute,
        "runtime_failure": failure,
        "task_passed": bool(args.execute and final_passed and failure is None),
        "model_calls": len(calls),
        "calls": calls,
        "usage": usage,
        "account_invoice_amount": None,
        "answer": answer.get("text"),
        "turn_outcome": dataclasses.asdict(outcome) if outcome else None,
        "test_tool_calls": test_tool.count,
        "tool_counts": dict(Counter(event["event"].get("name") for event in tool_starts)),
        "search_calls": len(searches),
        "plan_before_first_write": plan_before_write,
        "persistent_agreement_in_request": any(
            AGREEMENT in json.dumps(event["messages"], ensure_ascii=False) for event in requests
        ),
        "recall_fact_in_request": any(
            "double 函数的验证入口是 run_tests" in json.dumps(event["messages"], ensure_ascii=False)
            for event in requests
        ),
        "turn_elapsed_ms": turn_elapsed,
        "harness_elapsed_ms": (time.perf_counter() - start) * 1000,
        "verifier_output": final_output,
    }
    result["mechanism_passed"] = bool(
        result["task_passed"]
        and (
            bool(searches)
            if args.case == "long_log"
            else plan_before_write and result["persistent_agreement_in_request"] and result["recall_fact_in_request"]
            if args.case == "memory"
            else True
        )
    )
    save("report.json", result)
    print(
        json.dumps(
            scrub(
                {key: value for key, value in result.items() if key not in {"calls", "verifier_output", "turn_outcome"}}
            ),
            ensure_ascii=False,
            default=str,
        )
    )
    return 0 if not args.execute or result["task_passed"] else 1


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=REPO)
    parser.add_argument("--case", required=True, choices=("long_log", "memory", "short"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--cc-database", type=Path, default=Path.home() / ".cc-switch/cc-switch.db")
    parser.add_argument("--max-calls", type=int, default=10)
    parser.add_argument("--max-output-tokens", type=int, default=4096)
    parser.add_argument("--max-input-tokens", type=int, default=24000)
    parser.add_argument("--execute", action="store_true", help="Actually dispatch bounded live model calls")
    args = parser.parse_args()
    if not 2 <= args.max_calls <= 12:
        parser.error("max-calls must be between 2 and 12")
    if not 128 <= args.max_output_tokens <= 8192:
        parser.error("max-output-tokens must be between 128 and 8192")
    if not 4096 <= args.max_input_tokens <= 65536:
        parser.error("max-input-tokens must be between 4096 and 65536")
    args.output = args.output.resolve()
    return asyncio.run(run(args))


if __name__ == "__main__":
    raise SystemExit(main())
