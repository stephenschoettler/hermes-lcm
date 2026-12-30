"""The ordered native close proof must attest capture-time protected text."""
from contextlib import closing
from contextvars import Context
import json
import secrets
import sqlite3

import pytest

from tests import test_inplace_compaction_save
from tests.test_inplace_compaction_save import (
    _close_without_rewriting, _host_attempt, _messages,
    _read_back, _row_image, _run_compaction, _sent_image, _text,
)

# Expose the shared fixture for pytest's module-local discovery.
opened_chat = test_inplace_compaction_save.opened_chat


@pytest.fixture
def canary():
    return "p" + secrets.token_hex(32)


@pytest.mark.parametrize("changed", [False, True], ids=["intact", "changed"])
def test_native_save_verifies_intended_protected_archive(opened_chat, monkeypatch, canary, changed):
    engine, db = opened_chat
    engine._config.sensitive_patterns_enabled = True
    engine._config.sensitive_patterns = ["password_assignment"]
    history = _messages(False)
    marker = f"[LCM sensitive redaction: name=password_assignment; chars={len(canary)}; bytes={len(canary)}]"
    prefix = f"password = {canary}\nArchive ledger phrase\n"
    padding = _text("Archive padding")[:237 - len(prefix)] + "  "
    history[0]["content"] = prefix + padding
    protected = f"password = {marker}\nArchive ledger phrase\n" + padding
    expected = [history[0] | {"content": protected}, *history[1:]]

    def compact():
        for turn in range(1, 4):
            engine.should_compress_preflight(history[:2 * turn - 1])
            engine.ingest(history[:2 * turn])
        generation = _host_attempt(engine, monkeypatch)
        assert engine.should_compress_preflight(history[:-1])
        active = _run_compaction(engine, history[:-1], generation)
        active.append(history[-1])
        engine.ingest(active)
        return active

    active = Context().run(compact)
    rows, leaves, _ = _read_back(db)
    before_is_exact = [_row_image(r) for r in rows] == [_sent_image(m) for m in expected]
    assert before_is_exact
    leaf, = leaves
    assert json.loads(leaf["source_ids"]) == [r["store_id"] for r in rows[:-3]]
    if changed:
        edited = protected.replace("Archive ledger phrase", "Archive record phrase", 1)
        with closing(sqlite3.connect(db)) as editor, editor:
            assert editor.execute("UPDATE messages SET content=? WHERE store_id=? AND content=?",
                                  (edited, rows[0]["store_id"], protected)).rowcount == 1
        current, current_leaves, _ = _read_back(db)
        visible = current == (rows[0] | {"content": edited}, *rows[1:]) and current_leaves == leaves
        assert visible
    assert _close_without_rewriting(opened_chat, active) == (
        (False, "raw", "not_verified") if changed else (True, "complete", "already_complete")
    )
