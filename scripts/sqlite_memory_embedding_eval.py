"""Reproducible local lexical/embedding retrieval comparison, no generative LLM.

Each invocation requires a fresh output path and preserves the seeded SQLite DB.
Semantic fixtures are development examples, not a held-out accuracy benchmark.
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import importlib.metadata
import json
import math
import os
import platform
import sqlite3
import statistics
import sys
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--cases", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mode", choices=("lexical", "hybrid"), required=True)
    parser.add_argument("--cache-dir", type=Path)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if args.repeats < 1 or (args.mode == "hybrid" and args.cache_dir is None):
        parser.error("positive repeats and a local model cache for hybrid mode are required")
    source = args.source.resolve()
    sys.path.insert(0, str(source))
    os.environ["PICO_TRACING"] = "0"
    os.environ["HF_HUB_OFFLINE"] = "1"
    from pico.plugin.memory.sqlite import backend as module
    from pico.plugin.memory.sqlite.backend import SQLiteMemoryBackend
    from pico.utils.helpers import estimate_message_tokens

    if Path(module.__file__).resolve() != source / "pico/plugin/memory/sqlite/backend.py":
        raise RuntimeError("wrong backend source imported")
    raw = args.cases.read_bytes()
    cases = json.loads(raw)
    state = args.output.with_suffix("")
    if state.exists() or args.output.exists():
        raise RuntimeError("choose a fresh output path; evidence is never overwritten")
    state.mkdir(parents=True)

    async def run():
        path = state / "memory.db"
        # Seed identically without embeddings, then measure first-start backfill.
        seed = SQLiteMemoryBackend(path, user_id="alice", project_id="a")
        labels = {}
        await seed.start()
        try:
            for fact in cases["facts"]:
                uid = await seed.remember(
                    fact["text"], key=fact["key"], category=fact["category"], source_session="fixture:seed"
                )
                labels[uid] = fact["label"]
        finally:
            await seed.stop()
        with sqlite3.connect(path) as db:
            active = {row[0] for row in db.execute("SELECT uid FROM memories WHERE active=1")}

        options = {}
        if args.mode == "hybrid":
            from pico.plugin.memory.sqlite.backend import SQLiteMemoryConfig
            from pico.plugin.memory.sqlite.embedding import EmbeddingConfig

            options["config"] = SQLiteMemoryConfig(
                embedding=EmbeddingConfig(enabled=True, cache_dir=str(args.cache_dir.resolve()), allow_download=False)
            )
        item = SQLiteMemoryBackend(path, user_id="alice", project_id="a", **options)
        started = time.perf_counter()
        await item.start()
        first_start_ms = (time.perf_counter() - started) * 1000
        index = {}
        if args.mode == "hybrid":
            index = {
                "model_id": item._embedder.model_id,
                "indexed_texts": item._embedder.document_texts,
                "document_requests": item._embedder.document_requests,
            }
        await item.stop()
        item = SQLiteMemoryBackend(path, user_id="alice", project_id="a", **options)
        started = time.perf_counter()
        await item.start()
        restart_ms = (time.perf_counter() - started) * 1000
        rows = []
        try:
            estimate_message_tokens({"role": "user", "content": "warmup"})
            await item.recall("warmup_without_match", user_id="alice", top_k=5)
            previous_queries = item._embedder.query_requests if args.mode == "hybrid" else 0
            for repeat in range(args.repeats):
                for question in cases["queries"]:
                    started = time.perf_counter_ns()
                    hits = await item.recall(question["query"], user_id="alice", top_k=5)
                    elapsed = (time.perf_counter_ns() - started) / 1e6
                    query_requests = item._embedder.query_requests if args.mode == "hybrid" else 0
                    actual = [labels[hit.metadata["id"]] for hit in hits]
                    relevant = set(question["relevant"])
                    true = len(set(actual) & relevant)
                    content = "\n".join(hit.text for hit in hits)
                    rows.append({
                        **question, "repeat": repeat, "actual": actual, "texts": [hit.text for hit in hits],
                        "metadata": [hit.metadata for hit in hits],
                        "recall_at_5": true / len(relevant) if relevant else None,
                        "top_1_correct": bool(actual and actual[0] in relevant) if relevant else None,
                        "irrelevant_returned": len(set(actual) - relevant),
                        "negative_injected": bool(actual) if not relevant else None,
                        "invalid_hits": [hit.metadata["id"] for hit in hits if hit.metadata["id"] not in active],
                        "negation_preserved": question.get("must_preserve") in content if question.get("must_preserve") else None,
                        "injected_tokens": estimate_message_tokens({"role": "system", "content": content}) if content else 0,
                        "embedding_query_requests": query_requests - previous_queries,
                        "elapsed_ms": elapsed,
                    })
                    previous_queries = query_requests
            if args.mode == "hybrid":
                index.update({
                    "restart_indexed_texts": item._embedder.document_texts,
                    "restart_document_requests": item._embedder.document_requests,
                    "dimensions": None,
                })
                with sqlite3.connect(path) as db:
                    index["dimensions"] = [row[0] for row in db.execute("SELECT DISTINCT dimensions FROM memory_vectors")]
        finally:
            await item.stop()
        return rows, {"first_start_ms": first_start_ms, "restart_ms": restart_ms, **index}

    rows, startup = asyncio.run(run())
    positives = [row for row in rows if row["relevant"]]
    negatives = [row for row in rows if not row["relevant"]]
    latency = sorted(row["elapsed_ms"] for row in rows)
    versions = {}
    for package in ("fastembed", "onnxruntime", "numpy"):
        try:
            versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            versions[package] = None
    result = {
        "mode": args.mode, "source": str(source), "fixture_scope": cases["scope"],
        "source_sha256": {
            name: hashlib.sha256((source / "pico/plugin/memory/sqlite" / name).read_bytes()).hexdigest()
            for name in ("backend.py", "retrieval.py", "embedding.py")
            if (source / "pico/plugin/memory/sqlite" / name).exists()
        },
        "fixture_sha256": hashlib.sha256(raw).hexdigest(), "repeats": args.repeats,
        "python": sys.version, "platform": platform.platform(), "versions": versions,
        "real_llm_calls": 0, "real_embedding_inference": args.mode == "hybrid",
        "model": "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2" if args.mode == "hybrid" else None,
        "min_similarity": 0.55 if args.mode == "hybrid" else None,
        "positive_queries": len(positives), "negative_queries": len(negatives),
        "mean_recall_at_5": statistics.mean(row["recall_at_5"] for row in positives),
        "top_1_correct": sum(row["top_1_correct"] for row in positives),
        "negative_injections": sum(row["negative_injected"] for row in negatives),
        "irrelevant_returned": sum(row["irrelevant_returned"] for row in rows),
        "invalid_hits": sum(len(row["invalid_hits"]) for row in rows),
        "over_budget": sum(row["injected_tokens"] > 1500 for row in rows),
        "embedding_query_requests": sum(row["embedding_query_requests"] for row in rows),
        "median_ms": statistics.median(latency), "p95_ms": latency[math.ceil(len(latency) * .95) - 1],
        "startup": startup, "rows": rows,
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({key: value for key, value in result.items() if key not in {"rows", "python", "platform"}},
                     ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
