"""Bounded search and rediscovery over authorized, redacted tool outputs."""

from __future__ import annotations

import json
import time

import regex

from pico.agent.tools.output_store import _REF_PATTERN, text_tokens


def search_output(
    store,
    result_ref,
    *,
    session_key,
    query,
    offset=0,
    max_tokens=1500,
    context_lines=2,
    max_matches=10,
    use_regex=False,
    case_sensitive=False,
    inherited_refs=frozenset(),
):
    store._validate_limits(offset, max_tokens)
    if not isinstance(query, str) or not 1 <= len(query) <= 256:
        raise ValueError("query must contain 1..256 characters")
    if isinstance(context_lines, bool) or not isinstance(context_lines, int) or not 0 <= context_lines <= 10:
        raise ValueError("context_lines must be between 0 and 10")
    if isinstance(max_matches, bool) or not isinstance(max_matches, int) or not 1 <= max_matches <= 50:
        raise ValueError("max_matches must be between 1 and 50")
    if not isinstance(use_regex, bool) or not isinstance(case_sensitive, bool):
        raise ValueError("regex and case_sensitive must be booleans")
    with store.maintenance_lock():
        metadata, text = store._load(result_ref, session_key, inherited_refs)
    if offset > len(text):
        raise ValueError("offset is beyond the end of the tool output")
    try:
        pattern = regex.compile(query if use_regex else regex.escape(query), 0 if case_sensitive else regex.IGNORECASE)
    except regex.error as exc:
        raise ValueError("invalid search regular expression") from exc
    result = {
        "result_ref": result_ref,
        "execution_failed": metadata["failed"],
        "matches": [],
        "next_offset": offset,
        "has_more": False,
    }
    deadline = time.monotonic() + 1.0

    def encoded(value):
        return json.dumps(value, ensure_ascii=False)

    try:
        processed = 0
        for match in pattern.finditer(text, pos=offset, timeout=0.1):
            if processed >= max_matches or time.monotonic() > deadline:
                result["has_more"] = True
                break
            processed += 1
            cursor = min(len(text), max(match.end(), match.start() + 1))
            if result["matches"] and match.end() <= result["matches"][-1]["end_offset"]:
                result["next_offset"] = cursor  # Already visible in the preceding context fragment.
                continue
            left = text.rfind("\n", 0, match.start()) + 1
            right = text.find("\n", match.end())
            right = len(text) if right < 0 else right + 1
            for _ in range(context_lines):
                left = text.rfind("\n", 0, max(0, left - 1)) + 1
                next_line = text.find("\n", right)
                right = len(text) if next_line < 0 else next_line + 1
            if result["matches"]:
                left = max(left, result["matches"][-1]["end_offset"])
            low, high, best = 1, min(11000, right - left), None
            while low <= high:
                width = (low + high) // 2
                start = left if width >= right - left else max(left, match.start() - width // 4)
                end = min(right, start + width)
                fragment = {
                    "offset": start,
                    "end_offset": end,
                    "start_line": text.count("\n", 0, start) + 1,
                    "end_line": text.count("\n", 0, max(start, end - 1)) + 1,
                    "clipped": start > left or end < right,
                    "text": text[start:end],
                }
                proposed = {
                    **result,
                    "matches": result["matches"] + [fragment],
                    "next_offset": cursor,
                    "has_more": True,
                }
                if text_tokens(encoded(proposed)) <= max_tokens:
                    best, low = fragment, width + 1
                else:
                    high = width - 1
            if best is None:
                if not result["matches"]:
                    raise ValueError("search budget cannot fit a fragment; increase max_tokens")
                result["has_more"] = True
                break
            result["matches"].append(best)
            result["next_offset"] = cursor
            if best["end_offset"] < match.end():
                # Do not imply the entire matched span was shown. Page the body at this offset.
                result["next_offset"] = best["end_offset"]
                result["has_more"] = True
                break
    except TimeoutError as exc:
        raise ValueError("regex search timed out; simplify it or use literal search") from exc
    output = encoded(result)
    if text_tokens(output) > max_tokens:
        raise ValueError("search response exceeds its token budget")
    return output


def list_outputs(
    store,
    *,
    session_key,
    inherited_refs=frozenset(),
    max_tokens=1500,
    limit=10,
    query=None,
    failed_only=False,
    offset=0,
):
    store._validate_limits(offset, max_tokens)
    if not session_key:
        raise PermissionError("a session context is required")
    if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 50:
        raise ValueError("catalog limit must be between 1 and 50")
    if not isinstance(failed_only, bool) or (query is not None and (not isinstance(query, str) or len(query) > 256)):
        raise ValueError("invalid catalog filter")
    rows = []
    with store.maintenance_lock():
        for number, path in enumerate((store.root / "records").glob("result_*.json")):
            if number >= 10000:
                raise ValueError("result catalog exceeds its 10000-record scan limit; run maintenance")
            try:
                record = json.loads(path.read_text(encoding="utf-8"))
                ref = record.get("result_ref", "")
                if not _REF_PATTERN.fullmatch(ref) or path.stem != ref:
                    continue
                if record.get("session_key") != session_key and ref not in inherited_refs:
                    continue
                if failed_only and record.get("failed") is not True:
                    continue
                if (
                    query
                    and query.casefold()
                    not in (record.get("tool_name", "") + " " + str(record.get("tool_call_id", ""))).casefold()
                ):
                    continue
                rows.append(
                    (
                        path.stat().st_mtime_ns,
                        {
                            key: record.get(key)
                            for key in (
                                "result_ref",
                                "tool_name",
                                "failed",
                                "char_count",
                                "created_at",
                                "tool_call_id",
                                "redacted",
                            )
                        },
                    )
                )
            except (OSError, ValueError, AttributeError, TypeError):
                continue
    rows.sort(key=lambda row: row[0], reverse=True)
    if offset > len(rows):
        raise ValueError("catalog offset is beyond the end")
    result = {"results": [], "next_offset": offset, "has_more": False}
    for _, row in rows[offset:]:
        candidate = {"results": result["results"] + [row], "next_offset": result["next_offset"] + 1, "has_more": True}
        if len(result["results"]) >= limit or text_tokens(json.dumps(candidate, ensure_ascii=False)) > max_tokens:
            result["has_more"] = True
            break
        result["results"].append(row)
        result["next_offset"] += 1
    if rows[offset:] and not result["results"]:
        raise ValueError("catalog budget cannot fit a result; increase max_tokens")
    return json.dumps(result, ensure_ascii=False)
