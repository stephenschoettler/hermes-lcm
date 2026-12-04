"""First post-turn ingest after reopening a compacted chat, at the LCM boundary."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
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


def _message(role, content, timestamp, uid, **metadata):
    return {"role": role, "content": content, "timestamp": timestamp,
            "message_uid": uid, "_db_persisted": True, **metadata}


def _history():
    def text(label):
        return (label + " books maps chairs pencils notes and ledgers" * 8)[:237] + "  "

    history = []
    for turn in range(1, 5):
        history.extend([
            _message("user", text(f"Inventory send {2 if turn == 3 else turn}"),
                     1_700_000_000.0 + 2 * turn, f"user-{turn}", platform_message_id=f"send-{turn}"),
            _message("assistant", text(f"Inventoried: café {turn}"),
                     1_700_000_001.0 + 2 * turn, f"reply-{turn}", finish_reason="stop"),
        ])
    return history


def _saved_view(active):
    # Simulate the host's saved plain-text view, not the host loader. It strips
    # outer whitespace, retains logical UIDs, and exposes the platform ID as
    # message_id. These synthetic strings need no sanitization or turn repair.
    return [
        {"role": msg["role"], "content": msg["content"].strip(),
         "timestamp": msg["timestamp"], "_db_persisted": True,
         **{k: msg[k] for k in ("message_uid", "finish_reason") if k in msg},
         **({"message_id": msg["platform_message_id"]} if "platform_message_id" in msg else {})}
        for msg in active
    ]


def _snapshot(db):
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as connection:
        connection.row_factory = sqlite3.Row
        connection.execute("PRAGMA query_only=ON")
        connection.execute("BEGIN")
        rows = tuple(map(dict, connection.execute("SELECT * FROM messages ORDER BY store_id")))
        leaves = tuple(map(dict, connection.execute("SELECT * FROM summary_nodes ORDER BY node_id")))
        lifecycle = tuple(map(dict, connection.execute("SELECT * FROM lcm_lifecycle_state ORDER BY conversation_id")))
    return rows, leaves, lifecycle


def _row_images(rows):
    return tuple((r["store_id"], r["role"], r["content"].encode("utf-8"), r["observed_at"],
                  r["session_id"], r["conversation_id"], r["source"], r["observed_at_source"])
                 for r in rows)


def _expected_rows(messages, first_id=1):
    return tuple((i, m["role"], m["content"].encode("utf-8"), m["timestamp"],
                  SESSION, CHAT, PLATFORM, "host_message_timestamp")
                 for i, m in enumerate(messages, first_id))


def _identity(db):
    info = db.stat()
    return info.st_dev, info.st_ino


@contextmanager
def _bound_engine(config, home):
    engine = LCMEngine(config=config, hermes_home=str(home))
    try:
        engine.on_session_start(SESSION, conversation_id=CHAT, platform=PLATFORM, context_length=200_000)
        yield engine
    finally:
        engine.shutdown()


def _write_compacted_chat(config, db, history, expected_history, monkeypatch):
    with _bound_engine(config, db.parent) as writer:
        for turn in range(1, 4):
            assert not writer.should_compress_preflight(history[:2 * turn - 1])
            writer.ingest(history[:2 * turn])

        # The host normally preflights the live list, dispatches a copy in an
        # attempt context, and adopts the returned list on the same session ID.
        # Supply that scheduling input, never LCM's write evidence.
        host = ModuleType("agent.conversation_compression")
        generation: ContextVar[int | None] = ContextVar("hermes_compressor_attempt_generation", default=None)
        setattr(host, "_COMPRESSOR_ATTEMPT_GENERATION", generation)
        monkeypatch.setitem(sys.modules, host.__name__, host)
        monkeypatch.setattr(writer, "_compression_working_attempt_generation", 1, raising=False)
        monkeypatch.setattr(writer, "_compression_telemetry_seed", {
            "trigger_source": "engine_preflight", "session_id": SESSION, "attempt_id": "turn-four",
        }, raising=False)
        assert writer.should_compress_preflight(history[:-1])
        raw, leaves, _ = _snapshot(db)
        assert _row_images(raw) == expected_history[:-1], "raw messages before compaction"
        assert not leaves

        def compact():
            generation.set(1)
            return writer.compress(deepcopy(history[:-1]), current_tokens=tokens.count_messages_tokens(history[:-1]))

        with ThreadPoolExecutor(max_workers=1) as pool:
            active = pool.submit(copy_context().run, compact).result()
        assert writer.last_compression_status == "compacted"
        assert len(active) == 3 and SUMMARY in active[0]["content"]
        assert active[1:] == history[-3:-1]
        active[0]["timestamp"] = 1_700_000_050.0
        writer.on_session_start(SESSION, conversation_id=CHAT, platform=PLATFORM, old_session_id=SESSION,
                                boundary_reason="compression", in_place=True, active_message_count=len(active))

        rows, leaves, _ = _snapshot(db)
        assert rows == raw, "same-session adoption rewrote raw rows"
        leaf, = leaves
        assert (leaf["session_id"], leaf["depth"], leaf["source_type"], leaf["summary"]) == (
            SESSION, 0, "messages", SUMMARY,
        )
        assert json.loads(leaf["source_ids"]) == [row["store_id"] for row in raw[:-2]]

        active.append(history[-1])
        writer.ingest(active)
        original, after_leaves, _ = _snapshot(db)
        assert _row_images(original) == expected_history, "four pairs before writer close"
        assert original[:-1] == raw and after_leaves == leaves
        identity = _identity(db)
        # The host sanitizer leaves these literal strings untouched; the saved
        # view trims them separately. Normal LCM CI supplies only the host ABC.
        # Supply just this host callback during close, not any LCM write proof.
        host_turns = ModuleType("session_rules.turns")
        setattr(host_turns, "sanitize_context", lambda text: text)
        with monkeypatch.context() as close_fixture:
            close_fixture.setitem(sys.modules, host_turns.__name__, host_turns)
            writer.on_session_end(SESSION, active)

    # Check the real durable close without depending on its Python return type.
    closed_rows, closed_leaves, lifecycle = _snapshot(db)
    assert _identity(db) == identity and (closed_rows, closed_leaves) == (original, leaves)
    state, = lifecycle
    assert (state["conversation_id"], state["current_session_id"], state["last_finalized_session_id"]) == (
        CHAT, None, SESSION,
    )
    assert state["last_finalized_at"] is not None
    return _saved_view(active), original, leaves, identity


def _ingest_after_restart(config, db, first_view, original, leaves, identity):
    with _bound_engine(config, db.parent) as reader:
        assert _identity(db) == identity and _snapshot(db)[:2] == (original, leaves)
        reader.ingest(first_view)  # First intake; no cursor warm-up or replay preflight.
    rows, after_leaves, _ = _snapshot(db)
    assert _identity(db) == identity and rows[:len(original)] == original and after_leaves == leaves
    return rows[len(original):]


@pytest.mark.parametrize("fresh_at_saved_slot", [False, True], ids=["replay-and-repeat", "fresh-saved-looking-uid"])
def test_first_ingest_after_compacted_session_reopen(tmp_path, monkeypatch, fresh_at_saved_slot):
    db = tmp_path / "lcm.db"
    config = LCMConfig(database_path=str(db), fresh_tail_count=2, leaf_chunk_tokens=320,
                       dynamic_leaf_chunk_enabled=False, threshold_full_sweep_enabled=False,
                       incremental_max_depth=0, deferred_maintenance_enabled=True,
                       deferred_maintenance_max_passes=1, empty_lifecycle_gc_enabled=False)
    monkeypatch.setattr(tokens, "_get_encoder", lambda: None)
    monkeypatch.setattr(lcm_engine, "summarize_with_escalation", lambda **_: (SUMMARY, 1))
    history = _history()
    followup = [
        _message("user", history[2]["content"], 1_700_000_060.0, "fresh-user"),
        _message("assistant", "Follow-up inventory recorded: café.  ", 1_700_000_061.0,
                 "fresh-reply", finish_reason="stop"),
    ]
    # Freeze the expectation from fixture inputs, before a product call can
    # mutate any of the dictionaries it receives.
    expected_history = _expected_rows(history)
    appended = _saved_view(history[-3:]) if fresh_at_saved_slot else followup
    expected = _expected_rows(appended, first_id=len(expected_history) + 1)
    saved, original, leaves, identity = Context().run(
        _write_compacted_chat, config, db, history, expected_history, monkeypatch,
    )

    if fresh_at_saved_slot:
        # Change ONLY logical identity. Equal bytes, timestamp and platform ID
        # are not evidence that this occurrence was already written.
        saved[2] = saved[2] | {"message_uid": "fresh-at-saved-slot"}
        # The unproven tail is retained rather than risking a lost occurrence.
        incoming = saved
    else:
        incoming = [*saved, *followup]

    # A different engine in a fresh context after writer shutdown, same file.
    added = Context().run(_ingest_after_restart, config, db, incoming, original, leaves, identity)
    assert _row_images(added) == expected, (
        "first cold ingest lost a genuine occurrence or re-appended a proven replay"
    )
