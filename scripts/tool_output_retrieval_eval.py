"""Compare actual output pipelines with scripted tool selection, no model/API calls."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import os
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    source = args.source.resolve()
    sys.path.insert(0, str(source))
    os.environ["PICO_TRACING"] = "0"
    import pico
    from pico.agent.context.builder import ContextBuilder
    from pico.agent.tools.base import Tool, ToolResult
    from pico.agent.tools.execution import ToolExecutionContext
    from pico.agent.tools.output_store import ToolOutputStore
    from pico.agent.tools.read_tool_result import ReadToolResultTool
    from pico.agent.tools.registry import ToolRegistry
    from pico.utils.helpers import estimate_message_tokens, estimate_prompt_tokens

    if not Path(pico.__file__).resolve().is_relative_to(source):
        raise RuntimeError("wrong source imported")
    state = args.output.with_suffix("")
    if state.exists() or args.output.exists():
        raise RuntimeError("choose fresh evidence paths")
    state.mkdir(parents=True)
    search_supported = "query" in ReadToolResultTool.parameters["properties"]

    class Text(Tool):
        name, description = "text", "Return fixed recorded output."
        parameters = {"type": "object", "properties": {}}

        def __init__(self, body, failed):
            self.body, self.failed, self.calls = body, failed, 0

        async def execute(self, **kwargs):
            self.calls += 1
            return ToolResult(self.body, failed=self.failed)

    fact = "ROOT_CAUSE=fixture_missing_import"
    lines = [f"step={n:04d} digest={hashlib.sha256(str(n).encode()).hexdigest()} status=observed\n" for n in range(800)]
    before, after = "".join(lines[:400]), "".join(lines[400:])
    cases = [
        ("short_success", "working tree clean", "clean", None, False),
        ("long_middle_lookup", before + fact + "\n" + after, fact, "ROOT_CAUSE", False),
        ("long_middle_failure", before + "RuntimeError: " + fact + "\n" + after, fact, "ROOT_CAUSE", True),
    ]

    async def run():
        rows = []
        builder = object.__new__(ContextBuilder)
        estimate_message_tokens({"role": "tool", "content": "warmup"})
        for repeat in range(args.repeats):
            for name, body, target, query, failed in cases:
                store = ToolOutputStore(state / f"{repeat}-{name}")
                registry = ToolRegistry(output_store=store)
                tool = Text(body, failed)
                registry.register(tool)
                definitions = registry.get_definitions()
                ctx = ToolExecutionContext(session_key="cli:evaluation", call_id="source")
                messages = [
                    {"role": "system", "content": "Inspect evidence and report the requested fact."},
                    {
                        "role": "user",
                        "content": "Run text and find ROOT_CAUSE." if query else "Run text and report status.",
                    },
                ]
                total_input = estimate_prompt_tokens(messages, definitions)
                retrieval_calls, output_tokens = 0, 0
                started = time.perf_counter_ns()
                try:
                    result = await registry.execute("text", {}, context=ctx)
                    first_tokens = estimate_message_tokens({"role": "tool", "content": str(result)})
                    output_tokens += first_tokens
                    messages.append(
                        {
                            "role": "assistant",
                            "content": "",
                            "tool_calls": [
                                {"id": "source", "type": "function", "function": {"name": "text", "arguments": "{}"}}
                            ],
                        }
                    )
                    messages = builder.add_tool_result(messages, "source", "text", result)
                    total_input += estimate_prompt_tokens(messages, definitions)
                    retrieved = target in str(result)
                    offset, seen = 0, ""
                    while not retrieved and retrieval_calls < 64:
                        arguments = {"result_ref": result.output_metadata["result_ref"], "max_tokens": 1500}
                        if search_supported:
                            arguments.update(query=query, context_lines=1)
                        else:
                            arguments["offset"] = offset
                        call_id = f"read-{retrieval_calls}"
                        page = await registry.execute("read_tool_result", arguments, context=ctx)
                        if page.failed:
                            raise RuntimeError(str(page))
                        retrieval_calls += 1
                        output_tokens += estimate_message_tokens({"role": "tool", "content": str(page)})
                        messages.append(
                            {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": call_id,
                                        "type": "function",
                                        "function": {"name": "read_tool_result", "arguments": json.dumps(arguments)},
                                    }
                                ],
                            }
                        )
                        messages = builder.add_tool_result(messages, call_id, "read_tool_result", page)
                        total_input += estimate_prompt_tokens(messages, definitions)
                        payload = json.loads(page)
                        seen += (
                            payload.get("text", "")
                            if not search_supported
                            else "\n".join(hit["text"] for hit in payload["matches"])
                        )
                        retrieved = target in seen
                        if not payload["has_more"]:
                            break
                        offset = payload["next_offset"]
                    rows.append(
                        {
                            "case": name,
                            "repeat": repeat,
                            "recovered": retrieved,
                            "source_calls": tool.calls,
                            "retrieval_calls": retrieval_calls,
                            "first_tool_tokens": first_tokens,
                            "returned_tool_tokens": output_tokens,
                            "cumulative_simulated_input_tokens": total_input,
                            "schema_tokens": estimate_prompt_tokens([], definitions),
                            "elapsed_ms": (time.perf_counter_ns() - started) / 1e6,
                            "fixture_sha256": hashlib.sha256(body.encode()).hexdigest(),
                        }
                    )
                finally:
                    close = getattr(store, "close", None)
                    if close is not None:
                        close()
        return rows

    rows = asyncio.run(run())
    result = {
        "source": str(source),
        "search_supported": search_supported,
        "scope": "Scripted selection over fixed output fixtures; includes the evolving history and two-tool schemas.",
        "real_model_calls": 0,
        "tokens_are_local_estimates": True,
        "repeats": args.repeats,
        "source_sha256": {
            name: hashlib.sha256((source / "pico/agent/tools" / name).read_bytes()).hexdigest()
            for name in ("output_store.py", "read_tool_result.py", "output_query.py", "output_redaction.py")
            if (source / "pico/agent/tools" / name).exists()
        },
        "rows": rows,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"search_supported": search_supported, "rows": rows[:3]}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
