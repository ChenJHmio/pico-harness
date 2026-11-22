"""Bounded, deterministic secret masking before tool text is persisted/displayed.

This is a baseline policy, not a detector for arbitrary sensitive information.
"""

from __future__ import annotations

import regex

from pico.utils.persisted_payload import sanitize_persisted_text

REDACTION_VERSION = 1
MASK = "[REDACTED]"

_PRIVATE = regex.compile(
    r"-----BEGIN (?:[A-Z]+ )?PRIVATE KEY-----.*?-----END (?:[A-Z]+ )?PRIVATE KEY-----", regex.DOTALL
)
_AUTH = regex.compile(r"\b(Bearer|Basic)\s+[A-Za-z0-9+/=._~-]{8,}", regex.IGNORECASE)
_URL = regex.compile(r"([A-Za-z][A-Za-z0-9+.-]*://)[^\s/@:]+:[^\s/@]+@")
_PROVIDER = regex.compile(
    r"\b(?:sk-(?:ant-)?[A-Za-z0-9_-]{16,}|gh[pousr]_[A-Za-z0-9]{16,}|github_pat_[A-Za-z0-9_]{16,}"
    r"|xox[baprs]-[A-Za-z0-9-]{16,}|(?:AKIA|ASIA)[A-Z0-9]{16}|eyJ[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,}\.[A-Za-z0-9_-]{8,})\b"
)
_ASSIGNMENT = regex.compile(
    r"""(?P<prefix>(?<![\w])['"]?(?:[A-Za-z0-9]+[_-])*(?:api[_-]?key|access[_-]?token|refresh[_-]?token"""
    r"""|client[_-]?secret|password|passwd|pwd|secret|token|authorization)['"]?\s*[:=]\s*)"""
    r"""(?P<value>"[^"\r\n]*"|'[^'\r\n]*'|[^\s,;}\r\n]+)""",
    regex.IGNORECASE,
)


class OutputRedactionError(ValueError):
    pass


def redact_tool_text(text: str) -> str:
    def assignment(match):
        value = match["value"]
        # File-reading tools also return code. Preserve recognizable expressions
        # and placeholders; this rule targets credential values, not identifiers.
        if not value.startswith(('"', "'")) and (
            value.startswith(("$", "f'", 'f"', "r'", 'r"'))
            or value in {"None", "null", "true", "false", MASK}
            or regex.match(r"(?:self|os|config|settings|env|kwargs|request|response)[.\[(]", value)
            or regex.match(r"[A-Za-z_][A-Za-z0-9_.]*\(", value)
        ):
            return match[0]
        quote = value[0] if value.startswith(('"', "'")) else ""
        return match["prefix"] + quote + MASK + quote

    try:
        text = sanitize_persisted_text(text)
        text = _PRIVATE.sub(MASK, text, timeout=0.2)
        text = _AUTH.sub(MASK, text, timeout=0.2)
        text = _URL.sub(lambda match: match[1] + MASK + "@", text, timeout=0.2)
        text = _PROVIDER.sub(MASK, text, timeout=0.2)
        return _ASSIGNMENT.sub(assignment, text, timeout=0.2)
    except TimeoutError as exc:
        raise OutputRedactionError("tool output redaction exceeded its time budget") from exc
