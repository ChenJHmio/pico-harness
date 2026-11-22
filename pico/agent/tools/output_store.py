"""Durable text tool outputs, independent of best-effort tracing.

References address immutable invocation records, not arbitrary filesystem paths.
The model sees bounded previews; the original tool status is never changed by an
artifact write failure. A deterministic redaction policy runs before hashing,
storage and display. Offsets refer to that canonical text, not source wire bytes.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import os
import re
import tempfile
import threading
import uuid
import weakref
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import regex

from pico.agent.tools.output_redaction import REDACTION_VERSION, OutputRedactionError, redact_tool_text
from pico.utils.helpers import estimate_message_tokens
from pico.utils.portable_lock import file_lock

OUTPUT_META_KEY = "_tool_output"
_REF_PATTERN = re.compile(r"result_[0-9a-f]{32}\Z")
_HASH_PATTERN = re.compile(r"[0-9a-f]{64}\Z")
_ERROR_ANCHOR = regex.compile(
    r"Traceback \(most recent call last\)|\b\w*Error:|\bFAILED\b|\bpanic:|\bfatal error", regex.IGNORECASE
)


async def output_io(function, *args, **kwargs):
    """Drain background I/O before propagating cancellation to the runtime."""
    task = asyncio.create_task(asyncio.to_thread(function, *args, **kwargs))
    cancelled = None
    while not task.done():
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError as exc:
            cancelled = exc
        except Exception:
            break
    try:
        return task.result()
    finally:
        if cancelled is not None:
            raise cancelled


def text_tokens(text: str) -> int:
    """Use Pico's existing local estimate; this is not provider billing usage."""
    return estimate_message_tokens({"role": "tool", "content": text})


def compact_output_notice(metadata: dict[str, Any]) -> str:
    return (
        "[Earlier tool output omitted; redacted text is stored.]\n"
        f"Tool: {metadata['tool_name']}\n"
        f"Execution failed: {metadata['failed']}\n"
        f"result_ref: {metadata['result_ref']}\n"
        "Use read_tool_result(result_ref, query=...) to locate text, or mode='list' to rediscover references."
    )


class ToolOutputStore:
    """Project-local content-addressed bodies and session-scoped call receipts.

    A body is published before its receipt, and a receipt before its reference is
    returned. Concurrent identical bodies are safe because their bytes agree.
    Explicit maintenance protects saved/forked sessions and refuses collection
    while an upgraded runtime lease is active. Construction performs no I/O;
    hosts activate the lease during startup, standalone writers on their first save.
    """

    def __init__(
        self,
        state: Path,
        *,
        preview_tokens: int = 2048,
        max_body_bytes: int = 32 * 1024 * 1024,
        lock_timeout: float = 5.0,
        maintenance_only: bool = False,
    ):
        if preview_tokens < 256:
            raise ValueError("preview_tokens must be at least 256")
        self.root = state / "tool-outputs"
        self.preview_tokens = preview_tokens
        self.max_body_bytes = max_body_bytes
        self.lock_timeout = lock_timeout
        self.writer_id = uuid.uuid4().hex
        self._lease_guard = threading.Lock()
        self._lease_finalizer = None
        self._closed = maintenance_only

    def activate(self):
        """Hold the runtime lease explicitly; mere construction stays side-effect free."""
        self._ensure_lease()

    def _ensure_lease(self):
        with self._lease_guard:
            if self._closed:
                raise RuntimeError("tool output store is closed")
            if self._lease_finalizer is None:
                # Coordinate startup with maintenance: GC must not pass its lease
                # check while a new runtime is concurrently becoming active.
                with self.maintenance_lock():
                    lease = file_lock(self.root / "leases" / f"{self.writer_id}.lock", blocking=False)
                    lease.__enter__()
                    self._lease_finalizer = weakref.finalize(self, lease.__exit__, None, None, None)

    def close(self):
        with self._lease_guard:
            self._closed = True
            if self._lease_finalizer is not None:
                self._lease_finalizer()

    def maintenance_lock(self, *, shared=True):
        return file_lock(self.root / ".maintenance.lock", shared=shared, timeout=self.lock_timeout)

    @staticmethod
    def safe_text(text):
        try:
            return redact_tool_text(text)
        except OutputRedactionError:
            return "[Tool text withheld because the redaction policy could not complete.]"

    @staticmethod
    def _atomic_write(path: Path, payload: bytes) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        fd, temporary = tempfile.mkstemp(prefix=".output-", dir=path.parent)
        try:
            with os.fdopen(fd, "wb") as stream:
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            os.replace(temporary, path)
            if os.name != "nt":
                directory_fd = os.open(path.parent, os.O_RDONLY)
                try:
                    os.fsync(directory_fd)
                finally:
                    os.close(directory_fd)
        finally:
            Path(temporary).unlink(missing_ok=True)

    def save(
        self, text: str, *, session_key: str, tool_name: str, call_id: str | None, failed: bool | None
    ) -> dict[str, Any]:
        if not session_key:
            raise ValueError("a session key is required to store tool output")
        if len(text.encode("utf-8")) > self.max_body_bytes:
            raise ValueError("tool output exceeds the configured body storage limit")
        original = text
        text = redact_tool_text(text)
        payload = text.encode("utf-8")
        if len(payload) > self.max_body_bytes:
            raise ValueError("tool output exceeds the configured body storage limit")
        digest = hashlib.sha256(payload).hexdigest()
        body = self.root / "blobs" / f"{digest}.txt"
        # Serialize publication per content hash, across threads and processes.
        # On Windows replacing a body while another writer verifies it can fail
        # with a sharing violation even though both writers have identical bytes.
        self._ensure_lease()
        with self.maintenance_lock(), file_lock(self.root / ".locks" / f"{digest}.lock", timeout=self.lock_timeout):
            if body.exists():
                if hashlib.sha256(body.read_bytes()).hexdigest() != digest:
                    raise ValueError("existing tool output body is corrupt")
            else:
                self._atomic_write(body, payload)
            metadata = {
                "version": 2,
                "result_ref": f"result_{uuid.uuid4().hex}",
                "session_key": session_key,
                "tool_name": tool_name,
                "tool_call_id": call_id,
                "sha256": digest,
                "byte_count": len(payload),
                "char_count": len(text),
                "failed": failed,
                "created_at": datetime.now(timezone.utc).isoformat(),
                "writer_id": self.writer_id,
                "redaction_version": REDACTION_VERSION,
                "redacted": text != original,
            }
            self._atomic_write(
                self.root / "records" / f"{metadata['result_ref']}.json",
                json.dumps(metadata, ensure_ascii=False).encode("utf-8"),
            )
        return metadata

    def preview(self, text: str, metadata: dict[str, Any]) -> str:
        text = redact_tool_text(text)
        short = ("[Execution failed]\n" if metadata.get("failed") is True else "") + text
        if len(short) <= 12000 and text_tokens(short) <= self.preview_tokens:
            return short  # Keep the receipt internally; expose a minimal failure signal when needed.
        notice = (
            f"\n\n[Stored output: {metadata['result_ref']}; {metadata['char_count']} characters; "
            f"execution_failed={metadata['failed']}. Search with read_tool_result(query=...) or read by offset.]"
        )
        return self._bounded_preview(text, notice, failed=metadata.get("failed") is True)

    def unavailable_preview(self, text: str, *, failed: bool | None = None) -> str:
        return self._bounded_preview(
            self.safe_text(text),
            f"\n\n[Tool output storage failed; execution_failed={failed}. No recoverable reference was created. "
            "The tool's execution status is unchanged; do not repeat side effects just to retrieve output.]",
        )

    def _bounded_preview(self, text: str, notice: str, *, failed: bool = False) -> str:
        if len(text) + len(notice) <= 12000 and text_tokens(text + notice) <= self.preview_tokens:
            return text + notice
        marker = "\n\n[Middle of tool output omitted from preview]\n\n"
        anchor = None
        if failed:
            try:
                match = _ERROR_ANCHOR.search(text, timeout=0.1)
                anchor = match.start() if match else None
            except TimeoutError:
                pass  # Head/tail remains a deterministic fallback.
        low, high = 0, min(len(text), 11000)
        best = marker + notice
        while low <= high:
            count = (low + high) // 2
            if anchor is None:
                head, tail = (count + 1) // 2, count // 2
                candidate = text[:head] + marker + (text[-tail:] if tail else "") + notice
            else:
                head = tail = count // 5
                start = max(head, anchor - count // 5)
                end = min(len(text), start + count - head - tail)
                ranges = [(0, head), (start, end), (max(end, len(text) - tail), len(text))]
                candidate = (
                    "\n[Omitted between preview fragments]\n".join(
                        f"[chars {left}:{right}]\n" + text[left:right] for left, right in ranges if right > left
                    )
                    + notice
                )
            if text_tokens(candidate) <= self.preview_tokens:
                best, low = candidate, count + 1
            else:
                high = count - 1
        return best

    def read_page(
        self,
        result_ref: str,
        *,
        session_key: str,
        offset: int = 0,
        max_tokens: int = 1500,
        inherited_refs: frozenset[str] = frozenset(),
    ) -> str:
        self._validate_limits(offset, max_tokens)
        with self.maintenance_lock():
            metadata, text = self._load(result_ref, session_key, inherited_refs)
        if offset > len(text):
            raise ValueError("offset is beyond the end of the tool output")

        def render(end: int) -> str:
            return json.dumps(
                {
                    "result_ref": result_ref,
                    "execution_failed": metadata["failed"],
                    "offset": offset,
                    "next_offset": end,
                    "has_more": end < len(text),
                    "text": text[offset:end],
                },
                ensure_ascii=False,
            )

        low, high, best = offset, min(len(text), offset + 11000), offset
        while low <= high:
            end = (low + high) // 2
            if text_tokens(render(end)) <= max_tokens:
                best, low = end, end + 1
            else:
                high = end - 1
        page = render(best)
        if text_tokens(page) > max_tokens or (best == offset and offset < len(text)):
            raise ValueError("page budget cannot fit output metadata and a character")
        return page

    @staticmethod
    def _validate_limits(offset, max_tokens):
        if isinstance(offset, bool) or not isinstance(offset, int) or offset < 0:
            raise ValueError("offset must be a non-negative character position")
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or not 256 <= max_tokens <= 4096:
            raise ValueError("max_tokens must be between 256 and 4096")

    def _load(self, result_ref, session_key, inherited_refs):
        if not _REF_PATTERN.fullmatch(result_ref):
            raise ValueError("invalid result_ref")
        if not session_key:
            raise PermissionError("a session context is required")
        record = self.root / "records" / f"{result_ref}.json"
        metadata = json.loads(record.read_text(encoding="utf-8"))
        if not isinstance(metadata, dict) or metadata.get("result_ref") != result_ref:
            raise ValueError("invalid tool output record")
        if metadata.get("session_key") != session_key and result_ref not in inherited_refs:
            raise PermissionError("tool output does not belong to this session")
        digest = metadata.get("sha256", "")
        if not isinstance(digest, str) or not _HASH_PATTERN.fullmatch(digest):
            raise ValueError("invalid tool output body hash")
        body = self.root / "blobs" / f"{digest}.txt"
        if body.stat().st_size > self.max_body_bytes:
            raise ValueError("stored tool output exceeds the body storage limit")
        payload = body.read_bytes()
        if hashlib.sha256(payload).hexdigest() != digest or len(payload) != metadata.get("byte_count"):
            raise ValueError("tool output body integrity check failed")
        return metadata, redact_tool_text(payload.decode("utf-8"))

    def search(self, result_ref, **kwargs):
        from pico.agent.tools.output_query import search_output

        return search_output(self, result_ref, **kwargs)

    def list_results(self, **kwargs):
        from pico.agent.tools.output_query import list_outputs

        return list_outputs(self, **kwargs)

    def collect_garbage(self, **kwargs):
        from pico.agent.tools.output_gc import collect_outputs

        return collect_outputs(self, **kwargs)
