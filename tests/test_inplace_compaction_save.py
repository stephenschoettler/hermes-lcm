"""LCM integration across the host's in-place preflight/copy/adoption boundary.

The small host stand-in supplies scheduling metadata and the post-commit
notification, not save evidence. LCM makes every write and compaction decision.
"""

from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from contextvars import Context, ContextVar, copy_context
from copy import deepcopy
import json
import sqlite3
import sys
from types import ModuleType

import pytest

from hermes_lcm import engine as lcm_engine, tokens
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine


SESSION = "compaction-save-session"
CHAT = "compaction-save-chat"
SUMMARY = "The reading group recorded the inventory."
PLATFORM = "cli"


@pytest.fixture
def opened_chat(tmp_path, monkeypatch):
    monkeypatch.setattr(tokens, "_get_encoder", lambda: None)
    monkeypatch.setattr(lcm_engine, "summarize_with_escalation", lambda **_: (SUMMARY, 1))
    db = tmp_path / "lcm.db"
    config = LCMConfig(
        database_path=str(db), fresh_tail_count=2, leaf_chunk_tokens=320,
        dynamic_leaf_chunk_enabled=False, threshold_full_sweep_enabled=False,
        incremental_max_depth=0, deferred_maintenance_enabled=True,
        deferred_maintenance_max_passes=1, empty_lifecycle_gc_enabled=False,
    )
    engine = LCMEngine(config=config, hermes_home=str(tmp_path))
    try:
        engine.on_session_start(SESSION, conversation_id=CHAT, platform=PLATFORM, context_length=200_000)
        yield engine, db
    finally:
        engine.shutdown()


def _read_back(db):
    """Read complete persisted row images in a separate SQLite snapshot."""
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as reader:
        reader.row_factory = sqlite3.Row
        reader.execute("BEGIN")
        rows = tuple(map(dict, reader.execute("SELECT * FROM messages ORDER BY store_id")))
        leaves = tuple(map(dict, reader.execute("SELECT * FROM summary_nodes ORDER BY node_id")))
        lifecycle = tuple(map(dict, reader.execute("SELECT * FROM lcm_lifecycle_state ORDER BY conversation_id")))
    return rows, leaves, lifecycle


def _text(label):
    return (label + " books maps chairs pencils notes and ledgers" * 8)[:237] + "  "


def _messages(repeated):
    history = []
    for turn in range(1, 5):
        send = 2 if repeated and turn == 3 else turn
        history.extend((
            {"role": "user", "content": _text(f"Inventory send {send}"),
             "timestamp": 1_700_000_000.0 + 2 * turn, "platform_message_id": f"send-{turn}",
             "_db_persisted": True, "_row_id": 2 * turn - 1, "message_uid": f"user-{turn}"},
            {"role": "assistant", "content": _text(f"Inventoried: café {turn}"),
             "timestamp": 1_700_000_001.0 + 2 * turn, "finish_reason": "stop",
             "_db_persisted": True, "_row_id": 2 * turn, "message_uid": f"reply-{turn}"},
        ))
    return history


def _row_image(row):
    return row["role"], row["observed_at"], row["content"].encode("utf-8")


def _sent_image(message):
    return message["role"], message["timestamp"], message["content"].encode("utf-8")


def _host_attempt(engine, monkeypatch):
    # Mirror the small host contract consumed by LCM: preflight on the live
    # list, a deep copy in a context-propagating worker, then same-ID adoption.
    # Neither these metadata fields nor a copy can create an append witness.
    host = ModuleType("agent.conversation_compression")
    generation = ContextVar("hermes_compressor_attempt_generation", default=None)
    host._COMPRESSOR_ATTEMPT_GENERATION = generation
    monkeypatch.setitem(sys.modules, host.__name__, host)
    monkeypatch.setattr(engine, "_compression_working_attempt_generation", 1, raising=False)
    monkeypatch.setattr(engine, "_compression_telemetry_seed", {
        "trigger_source": "engine_preflight", "session_id": SESSION, "attempt_id": "turn-four",
    }, raising=False)
    return generation


def _run_compaction(engine, history, generation):
    def worker():
        token = generation.set(1)
        try:
            return engine.compress(deepcopy(history), current_tokens=tokens.count_messages_tokens(history))
        finally:
            generation.reset(token)

    with ThreadPoolExecutor(max_workers=1) as pool:
        active = pool.submit(copy_context().run, worker).result(timeout=10)
    assert engine.last_compression_status == "compacted"
    assert len(active) == 3 and SUMMARY in active[0]["content"]
    assert active[-2:] == history[-2:]
    assert all(new is not old for new, old in zip(active[-2:], history[-2:]))
    # The host stamps the *same* generated summary object after compaction.
    active[0]["timestamp"] = 1_700_000_050.0
    engine.on_session_start(
        SESSION, conversation_id=CHAT, platform=PLATFORM, old_session_id=SESSION,
        boundary_reason="compression", in_place=True, active_message_count=len(active),
    )
    assert (engine.current_session_id, engine.current_conversation_id) == (SESSION, CHAT)
    return active


def _four_turns(chat, monkeypatch, repeated):
    engine, db = chat
    original = _messages(repeated)
    assert [tokens.count_message_tokens(msg) for msg in original] == [64] * 8
    for turn in range(1, 4):
        assert not engine.should_compress_preflight(original[:2 * turn - 1])
        engine.ingest(original[:2 * turn])  # Same consumer as the post-LLM hook.
    generation = _host_attempt(engine, monkeypatch)
    assert engine.should_compress_preflight(original[:-1])
    rows, leaves, lifecycle = _read_back(db)
    assert not leaves
    assert [_row_image(row) for row in rows] == [_sent_image(msg) for msg in original[:-1]]
    assert len({row["store_id"] for row in rows}) == 7
    assert all((row["session_id"], row["conversation_id"]) == (SESSION, CHAT) for row in rows)
    assert [(r["conversation_id"], r["current_session_id"]) for r in lifecycle] == [(CHAT, SESSION)]

    active = _run_compaction(engine, original[:-1], generation)
    after, leaves, _ = _read_back(db)
    assert after == rows
    leaf, = leaves
    assert (leaf["session_id"], leaf["source_type"], leaf["summary"]) == (SESSION, "messages", SUMMARY)
    assert json.loads(leaf["source_ids"]) == [row["store_id"] for row in rows[:-2]]
    active.append(original[-1])
    engine.ingest(active)
    persisted, after_leaves, _ = _read_back(db)
    assert after_leaves == leaves
    assert persisted[:len(rows)] == rows  # Preserve original row IDs and images.
    return original, active, persisted, leaf


def _assert_saved_once(original, rows):
    assert all((r["session_id"], r["conversation_id"]) == (SESSION, CHAT) for r in rows)
    assert all(r["observed_at_source"] == "host_message_timestamp" for r in rows)
    # Timestamp is per send; equal text on different sends still has two IDs.
    images = [_row_image(row) for row in rows]
    assert images.count(_sent_image(original[-1])) == 1, "exact final reply count"
    counts = tuple(images.count(_sent_image(send)) for send in original[::2])
    assert counts == (1, 1, 1, 1), f"user occurrence counts {counts}"
    assert images == [_sent_image(msg) for msg in original]


@pytest.mark.parametrize("repeated", [False, True], ids=["distinct", "equal-sends"])
def test_same_session_compaction_does_not_replay_a_committed_send(opened_chat, monkeypatch, repeated):
    original, _, rows, _ = Context().run(_four_turns, opened_chat, monkeypatch, repeated)
    _assert_saved_once(original, rows)


def _close_without_rewriting(chat, active):
    engine, db = chat
    rows, leaves, _ = _read_back(db)
    result = engine.on_session_end(SESSION, active)
    after_rows, after_leaves, lifecycle = _read_back(db)
    assert (after_rows, after_leaves) == (rows, leaves)
    state, = lifecycle
    assert (state["conversation_id"], state["current_session_id"], state["last_finalized_session_id"]) == (CHAT, None, SESSION)
    assert state["last_finalized_at"] is not None
    return result.ok, result.stage, result.reason


@pytest.mark.parametrize("repeated", [False, True], ids=["distinct", "equal-sends"])
def test_single_leaf_same_chat_close_verifies_all_durable_rows(opened_chat, monkeypatch, repeated):
    original, active, rows, _ = Context().run(_four_turns, opened_chat, monkeypatch, repeated)
    _assert_saved_once(original, rows)
    assert _close_without_rewriting(opened_chat, active) == (True, "complete", "already_complete")


@pytest.mark.parametrize("fault", ["missing-reply", "reordered-leaf-sources", "wrong-chat-reply"])
def test_single_leaf_close_refuses_invalid_durable_evidence(opened_chat, monkeypatch, fault):
    engine, db = opened_chat
    original, active, rows, leaf = Context().run(_four_turns, opened_chat, monkeypatch, True)
    _assert_saved_once(original, rows)
    reply_id = rows[-1]["store_id"]
    sources = json.loads(leaf["source_ids"])
    swapped = [sources[1], sources[0], *sources[2:]]
    with closing(sqlite3.connect(db)) as editor, editor:
        sql, args = {
            "missing-reply": ("DELETE FROM messages WHERE store_id=?", (reply_id,)),
            "reordered-leaf-sources": ("UPDATE summary_nodes SET source_ids=? WHERE node_id=?",
                                       (json.dumps(swapped), leaf["node_id"])),
            "wrong-chat-reply": ("UPDATE messages SET conversation_id=? WHERE store_id=?", ("other-chat", reply_id)),
        }[fault]
        assert editor.execute(sql, args).rowcount == 1
    changed_rows, changed_leaves, _ = _read_back(db)
    in_scope = tuple(row for row in changed_rows if row["conversation_id"] == CHAT)
    if fault == "reordered-leaf-sources":
        assert in_scope == changed_rows == rows
        assert changed_leaves == (leaf | {"source_ids": json.dumps(swapped)},)
    else:
        assert in_scope == rows[:-1] and changed_leaves == (leaf,)
        expected = rows[:-1] if fault == "missing-reply" else (*rows[:-1], rows[-1] | {"conversation_id": "other-chat"})
        assert changed_rows == expected

    # Observe the actual ordered SQLite snapshot during close. Merely seeing
    # not_verified (e.g. no live evidence, an unavailable DB or fallback)
    # would let the #653-only implementation pass these negative cases.
    statements = []
    connection = engine._store.connection
    connection.set_trace_callback(statements.append)
    try:
        assert _close_without_rewriting(opened_chat, active) == (False, "raw", "not_verified")
    finally:
        connection.set_trace_callback(None)
    proof_query, = [" ".join(sql.split()) for sql in statements if "SELECT 0, store_id" in sql]
    assert f"WHERE session_id='{SESSION}' AND conversation_id='{CHAT}' ORDER BY store_id LIMIT" in proof_query
    assert f"FROM summary_nodes WHERE node_id IN ({leaf['node_id']})" in proof_query
