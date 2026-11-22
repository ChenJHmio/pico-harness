"""Scope, provenance and expiry checks for the local factual memory backend."""

from __future__ import annotations

import hashlib
import os
import re
from datetime import datetime, timezone
from pathlib import Path, PurePosixPath


class PersistentMemoryBudgetError(ValueError):
    """Agreements must be shortened or unpinned, never silently dropped."""


def utc_time(value: str | datetime) -> datetime:
    result = datetime.fromisoformat(value) if isinstance(value, str) else value
    if result.tzinfo is None or result.utcoffset() is None:
        raise ValueError("memory timestamps must include a timezone")
    return result.astimezone(timezone.utc)


def relative_directory(value: str) -> str:
    text = value.replace("\\", "/").strip("/")
    if not text or value.startswith(("/", "\\")) or Path(value).is_absolute() or re.match(r"^[a-zA-Z]:", value):
        raise ValueError("directory scope must be a non-empty workspace-relative path")
    path = PurePosixPath(text)
    if any(part in {"..", "."} for part in text.split("/")) or "\x00" in text:
        raise ValueError("directory scope cannot traverse the workspace boundary")
    return str(path).casefold() if os.name == "nt" else str(path)


def file_evidence(root: Path | None, value: str) -> tuple[str, str]:
    if root is None:
        raise ValueError("file-backed memory requires a trusted workspace root")
    root = root.resolve()
    relative = Path(value)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError("memory source must be workspace-relative")
    path = (root / relative).resolve(strict=True)
    if not path.is_relative_to(root) or not path.is_file():
        raise ValueError("memory source must be a file within the workspace")
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    # Preserve the lexical path so a later symlink redirection is checked again.
    return relative.as_posix(), digest.hexdigest()


def working_path(root: Path | None, cwd: Path | None) -> str:
    if root is None or cwd is None:
        return ""
    root, cwd = root.resolve(), cwd.resolve()
    if not cwd.is_relative_to(root):
        raise ValueError("memory working directory must stay within the workspace")
    value = cwd.relative_to(root).as_posix()
    return "" if value == "." else relative_directory(value)


def is_descendant(path: str, parent: str) -> bool:
    return path == parent or path.startswith(parent + "/")


def specificity(row) -> tuple[int, int]:
    return ({"user": 0, "project": 1, "directory": 2}[row["scope"]], len(row["scope_path"]))


def effective_rows(rows):
    """A local override also suppresses a broad value before relevance ranking."""
    selected = {}
    for row in rows:
        slot = row["fact_slot"]
        old = selected.get(slot)
        if old is None or (specificity(row), row["id"]) > (specificity(old), old["id"]):
            selected[slot] = row
    return list(selected.values())
