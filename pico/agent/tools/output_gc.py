"""Conservative, reference/session/lease-aware collection of orphan artifacts."""

from __future__ import annotations

import json
import math
import time
from datetime import datetime
from pathlib import Path

from pico.agent.tools.output_store import _HASH_PATTERN, _REF_PATTERN
from pico.utils.portable_lock import LockTimeoutError, file_lock


def collect_outputs(
    store,
    *,
    sessions=None,
    min_age_seconds=7 * 86400,
    dry_run=True,
    extra_session_roots=(),
    now=None,
    max_delete_bytes=None,
):
    if (
        isinstance(min_age_seconds, bool)
        or not isinstance(min_age_seconds, (int, float))
        or not math.isfinite(min_age_seconds)
        or min_age_seconds < 0
    ):
        raise ValueError("min_age_seconds must be non-negative")
    if not isinstance(dry_run, bool) or (now is not None and not math.isfinite(now)):
        raise ValueError("invalid garbage collection policy")
    if max_delete_bytes is not None and (
        isinstance(max_delete_bytes, bool) or not isinstance(max_delete_bytes, int) or max_delete_bytes < 0
    ):
        raise ValueError("max_delete_bytes must be a non-negative integer")
    cutoff = (time.time() if now is None else now) - min_age_seconds
    extra_session_roots = tuple(Path(path) for path in extra_session_roots)
    state = store.root.parent
    root = store.root.resolve()
    refs, session_keys = set(), set()

    def references(value):
        if isinstance(value, dict):
            ref = value.get("result_ref")
            if isinstance(ref, str) and _REF_PATTERN.fullmatch(ref):
                refs.add(ref)
            key = value.get("key")
            if isinstance(key, str) and ":" in key:
                session_keys.add(key)
            for child in value.values():
                references(child)
        elif isinstance(value, list):
            for child in value:
                references(child)

    def checked(path):
        if path.is_symlink() or not path.resolve().is_relative_to(root):
            raise ValueError("GC artifact escaped its state directory")
        return path

    with store.maintenance_lock(shared=False):
        # Fail closed on unreadable/partial sessions or receipts, before deleting anything.
        if any(not Path(path).is_dir() for path in extra_session_roots):
            raise ValueError("additional session roots must be existing JSONL directories")
        for directory in (state / "sessions", *(Path(path) for path in extra_session_roots)):
            for path in directory.rglob("*.jsonl"):
                for line in path.read_text(encoding="utf-8").splitlines():
                    if line.strip():
                        references(json.loads(line))
        if sessions is not None:
            for key, session in tuple(sessions._cache.items()):
                session_keys.add(key)
                references(session.messages)
        writers = set()
        for path in (store.root / "leases").glob("*.lock"):
            checked(path)
            try:
                with file_lock(path, blocking=False):
                    pass
            except LockTimeoutError:
                writers.add(path.stem)
        records = []
        for number, path in enumerate((store.root / "records").glob("*.json")):
            if number >= 100000:
                raise ValueError("GC exceeds its 100000-record scan limit")
            checked(path)
            record = json.loads(path.read_text(encoding="utf-8"))
            if (
                not isinstance(record, dict)
                or not _REF_PATTERN.fullmatch(str(record.get("result_ref", "")))
                or path.stem != record["result_ref"]
                or not _HASH_PATTERN.fullmatch(str(record.get("sha256", "")))
            ):
                raise ValueError("invalid receipt; GC aborted without deleting artifacts")
            created = record.get("created_at")
            age_time = (
                max(path.stat().st_mtime, datetime.fromisoformat(created).timestamp())
                if created
                else path.stat().st_mtime
            )
            protected = record["result_ref"] in refs or record.get("session_key") in session_keys or bool(writers)
            records.append((path, record, protected or age_time > cutoff))
        removable = {path for path, _, protected in records if not protected}
        remaining_hashes = {record["sha256"] for path, record, _ in records if path not in removable}
        bodies = []
        for path in (store.root / "blobs").glob("*.txt"):
            checked(path)
            if not _HASH_PATTERN.fullmatch(path.stem):
                raise ValueError("invalid blob filename; GC aborted")
            if not writers and path.stem not in remaining_hashes and path.stat().st_mtime <= cutoff:
                bodies.append(path)
        # Publication leftovers are also safe to collect after the grace period,
        # only while no upgraded runtime holds a writer lease.
        temporary = (
            []
            if writers
            else [
                checked(path)
                for path in store.root.rglob(".output-*")
                if path.is_file() and path.stat().st_mtime <= cutoff
            ]
        )
        body_bytes = sum(path.stat().st_size for path in bodies)
        if max_delete_bytes is not None and body_bytes > max_delete_bytes:
            # Keep receipts for deferred bodies; do not create dangling references.
            retained, budget = [], max_delete_bytes
            for path in sorted(bodies, key=lambda item: item.stat().st_mtime):
                size = path.stat().st_size
                if size <= budget:
                    retained.append(path)
                    budget -= size
            deferred = {path.stem for path in bodies if path not in retained}
            removable -= {path for path, record, _ in records if record["sha256"] in deferred}
            bodies = retained
        plan = {
            "dry_run": dry_run,
            "records": len(removable),
            "blobs": len(bodies),
            "temporary_files": len(temporary),
            "body_bytes": sum(path.stat().st_size for path in bodies),
            "protected_records": sum(protected for _, _, protected in records),
            "active_writers": len(writers),
            "blocked_by_active_runtime": bool(writers),
        }
        if not dry_run:
            for path in sorted(removable):
                path.unlink()
            for path in bodies + temporary:
                path.unlink()
        return plan
