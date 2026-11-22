"""Compare local memory governance contracts; these are not model accuracy scores."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import inspect
import json
import os
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    source = args.source.resolve()
    sys.path.insert(0, str(source))
    os.environ["PICO_TRACING"] = "0"
    from pico.context_engine.base import AssemblyContext
    from pico.context_engine.segments.memory import MemorySegmentBuilder
    from pico.memory_engine import TokenBudget
    from pico.plugin.memory.sqlite import backend as module

    if not Path(module.__file__).resolve().is_relative_to(source):
        raise RuntimeError("wrong source imported")
    state = args.output.with_suffix("")
    if state.exists() or args.output.exists():
        raise RuntimeError("choose fresh output paths")
    state.mkdir(parents=True)
    cls = module.SQLiteMemoryBackend
    constructor_fields = inspect.signature(cls).parameters
    remember_fields = inspect.signature(cls.remember).parameters

    class HostMemory:
        def get_memory_context(self, **kwargs):
            return ""  # Hold the independent file-profile lane empty in both arms.

    async def run():
        rows = []
        root = state / "repo"
        root.mkdir()
        (root / "src").mkdir()
        clock = [datetime(2026, 11, 16, tzinfo=timezone.utc)]

        async def open_backend(case, *, user="alice", project="a", directory=""):
            options = {"workspace": root, "cwd": root / directory, "now_fn": lambda: clock[0]}
            item = cls(state / (case + ".db"), user_id=user, project_id=project,
                       **{key: value for key, value in options.items() if key in constructor_fields})
            await item.start()
            return item

        async def remember(item, text, **kwargs):
            return await item.remember(text, **{key: value for key, value in kwargs.items() if key in remember_fields})

        item = await open_backend("agreement")
        instruction = "以后先沟通方案再修改代码"
        await item.store("previous-session", [{"role": "user", "content": instruction}])
        await item.stop()
        item = await open_backend("agreement")
        try:
            segment = await MemorySegmentBuilder(HostMemory(), item, user_id="alice").build(AssemblyContext(
                session_key="new-session", current_message="修一下 README", media=None, channel="cli", chat_id="alice",
                session_messages=[], budget=TokenBudget(100_000, 4_000, 2_000, 1_000, 93_000),
            ))
            rows.append({"case": "agreement_on_unrelated_query_after_restart", "passed": instruction in segment.text,
                         "prompt": segment.text, "metadata": segment.meta})
        finally:
            await item.stop()

        item = await open_backend("scope", directory="src")
        await remember(item, "test_command=pytest", key="test_command", scope="directory", scope_path="src")
        await item.stop()
        item = await open_backend("scope")
        try:
            hits = await item.recall("test_command", user_id="alice", top_k=5)
            rows.append({"case": "directory_fact_does_not_leak_to_root", "passed": not hits,
                         "texts": [hit.text for hit in hits], "unsupported": "scope" not in remember_fields})
        finally:
            await item.stop()

        item = await open_backend("user")
        await remember(item, "language=Chinese", key="language", scope="user")
        await item.stop()
        for user, project, should_find in (("alice", "b", True), ("bob", "a", False)):
            item = await open_backend("user", user=user, project=project)
            try:
                hits = await item.recall("language", user_id=user, top_k=5)
                rows.append({"case": "explicit_user_scope_across_projects" if should_find else "owner_isolation",
                             "passed": bool(hits) == should_find, "texts": [hit.text for hit in hits],
                             "unsupported": should_find and "scope" not in remember_fields})
            finally:
                await item.stop()

        file = root / "pyproject.toml"
        file.write_text("runner='pytest'", encoding="utf-8")
        item = await open_backend("source")
        try:
            await remember(item, "test_command=pytest", key="test_command", source_path="pyproject.toml")
            file.write_text("runner='tox -q'", encoding="utf-8")
            hits = await item.recall("test_command", user_id="alice", top_k=5)
            rows.append({"case": "changed_source_invalidates_fact", "passed": not hits,
                         "texts": [hit.text for hit in hits], "unsupported": "source_path" not in remember_fields})
        finally:
            await item.stop()

        item = await open_backend("expiry")
        try:
            await remember(item, "environment=temporary", key="environment", expires_at=clock[0] + timedelta(hours=1))
            clock[0] += timedelta(hours=2)
            hits = await item.recall("environment", user_id="alice", top_k=5)
            rows.append({"case": "expired_fact_is_not_recalled", "passed": not hits,
                         "texts": [hit.text for hit in hits], "unsupported": "expires_at" not in remember_fields})
        finally:
            await item.stop()

        item = await open_backend("revision")
        try:
            await remember(item, "test_command=pytest", key="test_command", category="convention")
            await remember(item, "test_command=unittest", key="test_command", category="fact")
            hits = await item.recall("test_command", user_id="alice", top_k=5)
            rows.append({"case": "one_current_value_across_category_labels",
                         "passed": len(hits) == 1 and "unittest" in hits[0].text,
                         "texts": [hit.text for hit in hits]})
        finally:
            await item.stop()
        return rows

    rows = asyncio.run(run())
    result = {
        "scope": "Deterministic governance contract scenarios; unsupported baseline features use its default write semantics.",
        "source": str(source), "source_sha256": {
            name: hashlib.sha256((source / name).read_bytes()).hexdigest()
            for name in ("pico/plugin/memory/sqlite/backend.py", "pico/plugin/memory/sqlite/governance.py",
                         "pico/context_engine/segments/memory.py", "pico/memory_engine/backend.py")
            if (source / name).exists()
        },
        "real_llm_calls": 0, "real_embedding_calls": 0, "passed": sum(row["passed"] for row in rows),
        "total": len(rows), "rows": rows,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({"passed": result["passed"], "total": result["total"],
                      "cases": {row["case"]: row["passed"] for row in rows}}, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
