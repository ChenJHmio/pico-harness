"""Bounded, session-scoped access to previously captured tool text."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

from pico.agent.tools.base import Tool, ToolResult
from pico.agent.tools.execution import ToolCapability, ToolEffect, ToolExecutionContext
from pico.agent.tools.output_store import OUTPUT_META_KEY, ToolOutputStore, output_io
from pico.utils.portable_lock import LockTimeoutError

if TYPE_CHECKING:
    from pico.session.manager import SessionManager


class ReadToolResultTool(Tool):
    name = "read_tool_result"
    description = (
        "Recover stored, redacted tool text. Use mode='list' to rediscover this session's results; "
        "use result_ref with query for literal/regex search and context lines, or offset to page text. "
        'Read/search MUST include the actual result_ref: {"mode":"read","result_ref":"result_<id>","query":"..."}. '
        'Copy the actual reference from the source output; if unknown, first call {"mode":"list"}. '
        "Responses are token-bounded with next_offset/has_more. Never reruns the original action."
    )
    parameters = {
        "type": "object",
        "properties": {
            "result_ref": {"type": "string"},
            "mode": {"type": "string", "enum": ["read", "list"]},
            "query": {"type": "string", "minLength": 1, "maxLength": 256},
            "regex": {"type": "boolean", "description": "Search only; default false (literal)"},
            "case_sensitive": {"type": "boolean"},
            "context_lines": {"type": "integer", "minimum": 0, "maximum": 10},
            "max_matches": {"type": "integer", "minimum": 1, "maximum": 50},
            "failed_only": {"type": "boolean", "description": "Catalog filter"},
            "offset": {"type": "integer", "minimum": 0, "description": "Character position, or catalog item index"},
            "max_tokens": {"type": "integer", "minimum": 256, "maximum": 4096},
        },
        "required": [],
    }
    capability = ToolCapability(effect=ToolEffect.READ, concurrency_safe=True)

    def __init__(self, store: ToolOutputStore, sessions: SessionManager | None = None):
        self.store = store
        self.sessions = sessions

    async def execute(self, **kwargs: Any) -> str:
        return ToolResult("Error: read_tool_result requires a session execution context", failed=True, output_page=True)

    async def execute_with_context(
        self,
        context: ToolExecutionContext,
        result_ref: str | None = None,
        offset: int = 0,
        max_tokens: int = 1500,
        mode: str = "read",
        query: str | None = None,
        regex: bool = False,
        context_lines: int = 2,
        max_matches: int = 10,
        case_sensitive: bool = False,
        failed_only: bool = False,
        **kwargs: Any,
    ) -> ToolResult:
        def read() -> str:
            # A fork inherits only references actually present in its copied history,
            # never blanket access to all past/future outputs of its parent session.
            inherited: set[str] = set()
            if self.sessions is not None and context.session_key:
                session = self.sessions.peek(context.session_key)
                if session is not None:
                    for message in session.messages:
                        meta = message.get(OUTPUT_META_KEY)
                        if isinstance(meta, dict) and isinstance(meta.get("result_ref"), str):
                            inherited.add(meta["result_ref"])
            if mode == "list":
                return self.store.list_results(
                    session_key=context.session_key,
                    inherited_refs=frozenset(inherited),
                    max_tokens=max_tokens,
                    limit=max_matches,
                    offset=offset,
                    query=query,
                    failed_only=failed_only,
                )
            if mode != "read" or not isinstance(result_ref, str):
                raise ValueError("read/search requires result_ref; use mode='list' to rediscover it")
            if query is not None:
                return self.store.search(
                    result_ref,
                    session_key=context.session_key,
                    inherited_refs=frozenset(inherited),
                    query=query,
                    offset=offset,
                    max_tokens=max_tokens,
                    context_lines=context_lines,
                    max_matches=max_matches,
                    use_regex=regex,
                    case_sensitive=case_sensitive,
                )
            return self.store.read_page(
                result_ref,
                session_key=context.session_key,
                offset=offset,
                max_tokens=max_tokens,
                inherited_refs=frozenset(inherited),
            )

        try:
            page = await output_io(read)
            return ToolResult(
                page,
                output_page=True,
                output_metadata=(
                    {
                        "tool_name": self.name,
                        "failed": False,
                        **({"result_ref": result_ref} if result_ref else {}),
                    }
                    if result_ref and mode != "list"
                    else None
                ),
            )
        except (OSError, ValueError, KeyError, UnicodeError, LockTimeoutError) as exc:
            # A failed lookup is not another artifact to page through recursively.
            return ToolResult(f"Error reading tool output: {exc}", failed=True, output_page=True)
