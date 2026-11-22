"""Offline checks of live-evaluation fixtures and credential isolation; no API calls."""

from __future__ import annotations

import json
import sqlite3

import pytest

from pico.agent.tools.output_store import ToolOutputStore
from scripts.real_runtime_smoke import OFFSET, child_environment, credentials, fixture, long_log, verify


def test_cc_switch_credentials_use_read_only_named_provider(tmp_path):
    database = tmp_path / "cc-switch.db"
    with sqlite3.connect(database) as db:
        db.execute("CREATE TABLE providers(id TEXT,name TEXT,settings_config TEXT,is_current INTEGER,app_type TEXT)")
        db.execute(
            "INSERT INTO providers VALUES(?,?,?,?,?)",
            (
                "test",
                "DeepSeek",
                json.dumps(
                    {
                        "env": {
                            "ANTHROPIC_AUTH_TOKEN": "synthetic-test-key",
                            "ANTHROPIC_BASE_URL": "https://example.invalid",
                            "ANTHROPIC_MODEL": "test-model",
                        }
                    }
                ),
                0,
                "claude",
            ),
        )
    before = database.read_bytes()
    result = credentials(database)
    assert result["key"] == "synthetic-test-key" and result["model"] == "test-model"
    assert database.read_bytes() == before


def test_verifier_subprocess_environment_does_not_inherit_credentials(monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "synthetic-test-key")
    monkeypatch.setenv("OPENAI_API_KEY", "synthetic-other-key")
    monkeypatch.setenv("UNRELATED_SECRET", "synthetic-private-key")
    environment = child_environment()
    assert not {"ANTHROPIC_API_KEY", "OPENAI_API_KEY", "UNRELATED_SECRET"} & environment.keys()
    assert environment["PYTHONDONTWRITEBYTECODE"] == "1"


@pytest.mark.parametrize("case", ["long_log", "memory"])
async def test_independent_fixture_verifier_rejects_bad_code_and_accepts_correct_code(tmp_path, case):
    workspace, _, verifier, _ = fixture(tmp_path, case)
    passed, initial = await verify(verifier, workspace)
    assert not passed and "Ran 50 tests" in initial
    name, expression = ("adjust", f"value + {OFFSET}") if case == "long_log" else ("double", "value * 2")
    (workspace / "engine.py").write_text(f"def {name}(value):\n    return {expression}\n", encoding="utf-8")
    passed, final = await verify(verifier, workspace)
    assert passed and "Ran 50 tests" in final and "OK" in final


async def test_log_fixture_hides_the_actual_failure_from_the_initial_preview(tmp_path):
    workspace, state, verifier, _ = fixture(tmp_path, "long_log")
    _, initial = await verify(verifier, workspace)
    body = long_log(initial)
    store = ToolOutputStore(state)
    target = f"0 != {OFFSET}"
    preview = store.preview(body, {"result_ref": "result_" + "0" * 32, "char_count": len(body), "failed": True})
    assert target in body and target not in preview
