"""First post-turn ingest after reopening a compacted chat, at the LCM boundary."""
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing, contextmanager
from contextvars import Context, ContextVar, copy_context
from copy import deepcopy
from dataclasses import replace
import hashlib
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
         **{k: msg[k] for k in ("message_uid", "message_id", "finish_reason") if k in msg},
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


def _close(writer, active, monkeypatch):
    # CI supplies only the host ABC. These synthetic strings need no context
    # removal; supply the callback, never any LCM write or close evidence.
    host_turns = ModuleType("session_rules.turns")
    setattr(host_turns, "sanitize_context", lambda text: text)
    with monkeypatch.context() as close_fixture:
        close_fixture.setitem(sys.modules, host_turns.__name__, host_turns)
        return writer.on_session_end(SESSION, active)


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
        result = _close(writer, active, monkeypatch)
        assert (result.ok, result.stage, result.reason) == (True, "complete", "already_complete")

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


@pytest.fixture
def compacted_chat(tmp_path, monkeypatch):
    db = tmp_path / "lcm.db"
    config = LCMConfig(database_path=str(db), fresh_tail_count=2, leaf_chunk_tokens=320,
                       dynamic_leaf_chunk_enabled=False, threshold_full_sweep_enabled=False,
                       incremental_max_depth=0, deferred_maintenance_enabled=True,
                       deferred_maintenance_max_passes=1, empty_lifecycle_gc_enabled=False)
    monkeypatch.setattr(tokens, "_get_encoder", lambda: None)
    monkeypatch.setattr(lcm_engine, "summarize_with_escalation", lambda **_: (SUMMARY, 1))
    history = _history()
    saved, rows, leaves, identity = Context().run(
        _write_compacted_chat, config, db, history, _expected_rows(history), monkeypatch,
    )
    return config, db, saved, rows, leaves, identity


@pytest.mark.parametrize("fresh_at_saved_slot", [False, True], ids=["replay-and-repeat", "fresh-saved-looking-uid"])
def test_first_ingest_after_compacted_session_reopen(compacted_chat, fresh_at_saved_slot):
    config, db, saved, original, leaves, identity = compacted_chat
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


def _receipt(db):
    with closing(sqlite3.connect(db.as_uri() + "?mode=ro", uri=True)) as con:
        row = con.execute("SELECT value FROM metadata WHERE key=?", ("closed_compaction_view_v1:" + CHAT,)).fetchone()
    return None if row is None else json.loads(row[0])


def _check_receipt(proof, state, saved, rows, leaves):
    def digest(values):
        return hashlib.sha256(json.dumps(values, ensure_ascii=True).encode("ascii")).hexdigest()

    view_fields = ("role", "content", "timestamp", "message_uid", "message_id", "finish_reason")
    row_fields = ("session_id", "conversation_id", "role", "content", "observed_at", "observed_at_source",
                  "tool_call_id", "tool_calls", "tool_name")
    assert state["current_session_id"] is None and state["last_finalized_at"] is not None
    assert (state["conversation_id"], state["last_finalized_session_id"]) == (CHAT, SESSION)
    assert proof == {
        "session": SESSION, "closed_at": state["last_finalized_at"], "count": len(saved),
        "view": digest([[m.get(k) for k in view_fields] for m in saved]),
        "rows": [[r["store_id"], digest([r[k] for k in row_fields])] for r in rows],
        "leaf": [[s["node_id"], digest([s["session_id"], None, s["source_type"], s["summary"], s["depth"],
                                       s["source_ids"], s["expand_hint"], None, None])] for s in leaves],
    }


def _followup(cycle):
    stamp = 1_700_000_060.0 + 2 * cycle
    return [_message("user", _history()[2]["content"], stamp, f"send-{cycle}-uid", platform_message_id=f"follow-{cycle}"),
            _message("assistant", "Follow-up inventory: café.  ", stamp + 1, f"answer-{cycle}-uid", finish_reason="stop")]


def test_two_reopens_extend_verified_saved_view(compacted_chat, monkeypatch):
    config, db, saved, rows, leaves, identity = compacted_chat
    state, = _snapshot(db)[2]
    _check_receipt(_receipt(db), state, saved, rows, leaves)
    closes = []

    def reopen(active, before):
        with _bound_engine(config, db.parent) as reader:
            assert _identity(db) == identity and _snapshot(db)[:2] == (before, leaves)
            reader.ingest(active)
            written, after_leaves, _ = _snapshot(db)
            assert written[:len(before)] == before and after_leaves == leaves
            result = _close(reader, active, monkeypatch)
        closed, after_leaves, (state,) = _snapshot(db)
        assert (closed, after_leaves, _identity(db)) == (written, leaves, identity)
        return closed, state, result, _receipt(db)

    for cycle in (1, 2):
        # Equal text in both sends and replies; IDs and timestamps designate
        # different occurrences. Each cold engine sees only the last saved view.
        pair = _followup(cycle)
        active = [*saved, *pair]
        before, expected = rows, _expected_rows(pair, len(rows) + 1)
        saved = _saved_view(active)
        rows, state, result, proof = Context().run(reopen, active, before)
        assert _row_images(rows[len(before):]) == expected, (
            f"reopen {cycle}: expected only the genuine pair after {len(before)} rows; "
            f"got store IDs {[r['store_id'] for r in rows[len(before):]]}"
        )
        closes.append((state, result, proof, saved, rows))

    # Check both close generations after exercising the second intake: the
    # regression must fail at the extra committed rows, not a helper assertion.
    for state, result, proof, saved, rows in closes:
        assert (result.ok, result.stage, result.reason) == (True, "complete", "already_complete")
        _check_receipt(proof, state, saved, rows, leaves)


def test_first_close_flush_extends_verified_saved_view(compacted_chat, monkeypatch):
    config, db, saved, original, leaves, identity = compacted_chat
    initial, = _snapshot(db)[2]
    _check_receipt(_receipt(db), initial, saved, original, leaves)

    def close_first(active):
        with _bound_engine(config, db.parent) as writer:
            # No explicit ingest or preflight: the real close must append the pair.
            return _close(writer, active, monkeypatch)

    first, second = _followup(1), _followup(2)  # Equal text, distinct occurrences.
    active = [*saved, *first]
    next_view = _saved_view(active)
    expected_first = _expected_rows(first, len(original) + 1)
    result = Context().run(close_first, active)
    written, first_leaves, (state,) = _snapshot(db)
    proof = _receipt(db)
    assert (written[:len(original)], first_leaves) == (original, leaves)
    assert _row_images(written[len(original):]) == expected_first

    def send_and_close(active):
        with _bound_engine(config, db.parent) as writer:
            writer.ingest(active)
            rows, after_leaves, _ = _snapshot(db)  # Independent reader before close.
            return rows, after_leaves, _close(writer, active, monkeypatch)

    active = [*next_view, *second]
    final_view = _saved_view(active)
    expected_second = _expected_rows(second, len(written) + 1)
    rows, at_ingest_leaves, final = Context().run(send_and_close, active)
    closed, final_leaves, (final_state,) = _snapshot(db)
    assert (rows[:len(written)], at_ingest_leaves, _identity(db)) == (written, leaves, identity)
    assert (closed, final_leaves) == (rows, leaves)
    current = proof is not None and proof["closed_at"] == state["last_finalized_at"]
    suffix = rows[len(written):]
    assert _row_images(suffix) == expected_second, (
        f"first close: {result.stage}/{result.reason}, receipt current={current}; "
        f"rows {len(original)} -> {len(written)} -> {len(rows)}; "
        f"next writes (ID, role, host time): {[(r['store_id'], r['role'], r['observed_at']) for r in suffix]}"
    )
    assert (result.ok, result.stage, result.reason) == (True, "complete", "committed")
    assert state["last_finalized_at"] != initial["last_finalized_at"]
    _check_receipt(proof, state, next_view, written, leaves)
    assert (final.ok, final.stage, final.reason) == (True, "complete", "already_complete")
    assert final_state["last_finalized_at"] != state["last_finalized_at"]
    _check_receipt(_receipt(db), final_state, final_view, rows, leaves)


@pytest.mark.parametrize("damage", ["stale-receipt", "changed-uid", "unwitnessed-reply"])
def test_first_close_flush_refuses_unproven_save(compacted_chat, monkeypatch, damage):
    config, db, saved, original, leaves, identity = compacted_chat
    proof = _receipt(db)
    assert proof is not None
    _check_receipt(proof, _snapshot(db)[2][0], saved, original, leaves)
    pair = _followup(1)
    if damage == "stale-receipt":
        proof = proof | {"closed_at": 0}
        with closing(sqlite3.connect(db)) as editor, editor:
            editor.execute("UPDATE metadata SET value=? WHERE key=?",
                           (json.dumps(proof), "closed_compaction_view_v1:" + CHAT))
    elif damage == "changed-uid":
        saved[2] = saved[2] | {"message_uid": "different-before-close"}
    else:
        # Valid restored prefix and an actual two-row commit, but a text-only
        # proof cannot cover a nontrivial final reply. Neither proves the other.
        pair[-1]["reasoning"] = "separate reasoning payload"
    restored = damage == "unwitnessed-reply"
    expected = _expected_rows(pair if restored else [*saved[1:], *pair], len(original) + 1)

    def close():
        with _bound_engine(config, db.parent) as writer:
            return _close(writer, [*saved, *pair], monkeypatch)

    result = Context().run(close)
    rows, after_leaves, (state,) = _snapshot(db)
    assert (rows[:len(original)], after_leaves, _identity(db)) == (original, leaves, identity)
    assert _row_images(rows[len(original):]) == expected
    assert (result.ok, result.stage, result.reason) == (False, "raw", "not_verified")
    assert (state["current_session_id"], state["last_finalized_session_id"]) == (None, SESSION)
    assert _receipt(db) == proof and state["last_finalized_at"] != proof["closed_at"]


def _quit_without_turn(config, db, view, monkeypatch):
    with _bound_engine(config, db.parent) as writer:
        # No preflight or explicit ingest: the close is the first consumer.
        result = _close(writer, view, monkeypatch)
        return result, writer._last_ingest_reconciliation["reason"]


def test_close_only_reopen_renews_verified_saved_view(compacted_chat, monkeypatch):
    config, db, saved, original, leaves, identity = compacted_chat
    initial, = _snapshot(db)[2]
    _check_receipt(_receipt(db), initial, saved, original, leaves)
    idle, reconciliation = Context().run(_quit_without_turn, config, db, deepcopy(saved), monkeypatch)
    idle_rows, idle_leaves, (idle_state,) = _snapshot(db)
    idle_proof = _receipt(db)

    pair = _followup(1)
    active = [*deepcopy(saved), *pair]
    expected = _expected_rows(pair, len(original) + 1)
    next_saved = _saved_view(active)

    def send_and_close():
        with _bound_engine(config, db.parent) as writer:
            writer.ingest(active)
            written, at_ingest_leaves, _ = _snapshot(db)
            return written, at_ingest_leaves, _close(writer, active, monkeypatch)

    # Observe the actual next write even if the no-send close failed to renew.
    written, at_ingest_leaves, final = Context().run(send_and_close)
    closed, final_leaves, (final_state,) = _snapshot(db)
    assert (idle_rows, idle_leaves) == (original, leaves)
    assert written[:len(original)] == original and (closed, final_leaves) == (written, leaves)
    assert at_ingest_leaves == leaves and _identity(db) == identity
    assert reconciliation == "verified closed compaction view"
    assert idle_state["last_finalized_at"] != initial["last_finalized_at"]
    current = idle_proof is not None and idle_proof["closed_at"] == idle_state["last_finalized_at"]
    suffix = written[len(original):]
    assert (idle.ok, idle.stage, idle.reason, current) == (True, "complete", "already_complete", True), (
        f"no-send close: {idle.stage}/{idle.reason}, receipt current={current}; "
        f"rows {len(original)} -> {len(idle_rows)} -> {len(written)}; "
        f"next writes (ID, role, host time): {[(r['store_id'], r['role'], r['observed_at']) for r in suffix]}"
    )
    _check_receipt(idle_proof, idle_state, saved, original, leaves)
    assert _row_images(suffix) == expected
    assert (final.ok, final.stage, final.reason) == (True, "complete", "already_complete")
    assert final_state["last_finalized_at"] != idle_state["last_finalized_at"]
    _check_receipt(_receipt(db), final_state, next_saved, closed, leaves)


def test_close_only_reopen_refuses_changed_saved_uid(compacted_chat, monkeypatch):
    config, db, saved, original, leaves, identity = compacted_chat
    proof = _receipt(db)
    assert proof is not None
    _check_receipt(proof, _snapshot(db)[2][0], saved, original, leaves)
    # The right chat, same text, timestamps and platform IDs; not the saved occurrence.
    saved[2] = saved[2] | {"message_uid": "different-on-quit"}
    expected = _expected_rows(saved[1:], len(original) + 1)
    result, reconciliation = Context().run(_quit_without_turn, config, db, saved, monkeypatch)
    rows, after_leaves, (state,) = _snapshot(db)
    assert (rows[:len(original)], after_leaves, _identity(db)) == (original, leaves, identity)
    assert _row_images(rows[len(original):]) == expected  # Retain the unproven tail, not the scaffold.
    assert reconciliation != "verified closed compaction view"
    assert (result.ok, result.stage, result.reason) == (False, "raw", "not_verified")
    assert (state["current_session_id"], state["last_finalized_session_id"]) == (None, SESSION)
    assert _receipt(db) == proof and state["last_finalized_at"] != proof["closed_at"]


@pytest.mark.parametrize("damage", ["missing", "wrong-chat", "stale-generation", "wrong-view", "wrong-row", "wrong-leaf"])
def test_invalid_close_receipt_cannot_suppress_or_refresh(compacted_chat, monkeypatch, damage):
    config, db, saved, original, leaves, identity = compacted_chat
    receipt = _receipt(db)
    assert receipt is not None
    key = "closed_compaction_view_v1:" + CHAT
    if damage == "wrong-chat":
        # A real other chat with identical session, row IDs and saved view.
        # Even copying its receipt under our key with our generation cannot
        # make its raw-row digests evidence for this conversation.
        foreign_db = db.parent / "foreign" / db.name
        foreign_db.parent.mkdir()
        with monkeypatch.context() as foreign:
            foreign.setattr(sys.modules[__name__], "CHAT", CHAT + "-other")
            history = _history()
            Context().run(_write_compacted_chat, replace(config, database_path=str(foreign_db)), foreign_db,
                          history, _expected_rows(history), foreign)
            other = _receipt(foreign_db)
        assert other is not None and other["view"] == receipt["view"] and other["rows"] != receipt["rows"]
        receipt = other | {"closed_at": receipt["closed_at"]}
    with closing(sqlite3.connect(db)) as editor, editor:
        if damage == "missing":
            editor.execute("DELETE FROM metadata WHERE key=?", (key,))
        else:
            if damage == "stale-generation":
                receipt["closed_at"] = 0
            elif damage == "wrong-view":
                receipt["view"] = "0" * 64
            elif damage in ("wrong-row", "wrong-leaf"):
                receipt["rows" if damage == "wrong-row" else "leaf"][0][1] = "0" * 64
            editor.execute("UPDATE metadata SET value=? WHERE key=?", (json.dumps(receipt), key))
    before = _receipt(db)
    pair = _followup(1)
    expected = _expected_rows([*saved[1:], *pair], len(original) + 1)

    def reopen():
        with _bound_engine(config, db.parent) as reader:
            active = [*saved, *pair]
            reader.ingest(active)
            _close(reader, active, monkeypatch)

    Context().run(reopen)
    rows, after_leaves, (state,) = _snapshot(db)
    assert (_identity(db), rows[:len(original)], after_leaves) == (identity, original, leaves)
    assert _row_images(rows[len(original):]) == expected
    assert (state["current_session_id"], state["last_finalized_session_id"]) == (None, SESSION)
    assert _receipt(db) == before, "rejected proof was renewed at close"


@pytest.mark.parametrize("change", ["copied-slot", "changed-uid", "transforming", "missing", "noncallable"])
def test_reopened_close_does_not_renew_uncertain_view(compacted_chat, monkeypatch, change):
    config, db, saved, original, leaves, identity = compacted_chat
    old_proof = _receipt(db)
    assert old_proof is not None
    pair = _followup(1)
    active = [*saved, *pair]
    expected = _expected_rows(pair, len(original) + 1)

    def reopen():
        with _bound_engine(config, db.parent) as writer:
            writer.ingest(active)
            if change == "copied-slot":
                active[1] = dict(active[1])  # Identical fields, unwitnessed object.
            elif change == "changed-uid":
                active[1]["message_uid"] = "substituted-after-ingest"
            if change in ("changed-uid", "copied-slot"):
                return _close(writer, active, monkeypatch)
            turns = ModuleType("session_rules.turns")
            with monkeypatch.context() as capability:
                if change == "missing":
                    capability.delitem(sys.modules, turns.__name__, raising=False)
                else:
                    turns.sanitize_context = (lambda text: text + " transformed") if change == "transforming" else None
                    capability.setitem(sys.modules, turns.__name__, turns)
                return writer.on_session_end(SESSION, active)

    result = Context().run(reopen)
    rows, after_leaves, (state,) = _snapshot(db)
    assert (rows[:len(original)], after_leaves, _identity(db)) == (original, leaves, identity)
    assert _row_images(rows[len(original):]) == expected
    assert (state["current_session_id"], state["last_finalized_session_id"]) == (None, SESSION)
    assert _receipt(db) == old_proof and state["last_finalized_at"] != old_proof["closed_at"]
    if change in ("changed-uid", "copied-slot"):
        assert (result.ok, result.stage, result.reason) == (False, "raw", "not_verified")
    else:
        assert (result.ok, result.stage, result.reason) == (True, "complete", "already_complete")


@pytest.mark.parametrize("change", [
    None, "fresh_uids", "changed_carrier", "changed_row", "changed_source", "changed_leaf",
    "row_nul", "leaf_nul", "missing_receipt", "unmarked", "replaced_presentation",
])
def test_cold_append_after_unverified_manual_close(tmp_path, monkeypatch, change):
    from hermes_lcm.dag import SummaryNode

    db = tmp_path / "lcm.db"
    config = LCMConfig(database_path=str(db), fresh_tail_count=0, fresh_tail_max_tokens=0)
    monkeypatch.setattr(tokens, "_load_encoder", lambda: None)
    carrier = _message("user", "[Recent Summary (d0, node 1)]\nInventory\n[Expand for details: ]",
                       1500., "summary", **({} if change == "unmarked" else {"_compressed_summary": True}))
    prompt = _message("user", "Same question", 2000., "send-B", display_metadata={"submission_id": "B"})
    from hermes_lcm.guidance import get_recall_policy
    prompt["api_content"] = prompt["content"] + "\n\n" + get_recall_policy()
    reply = _message("assistant", "Same answer", 2001., "reply-B", finish_reason="stop")
    with _bound_engine(config, tmp_path) as writer:
        ids = writer._store.append_batch(SESSION, _history()[:4], source=PLATFORM, conversation_id=CHAT)
        writer._dag.add_node(SummaryNode(session_id=SESSION, summary="Inventory", source_ids=ids))

    with _bound_engine(config, tmp_path) as writer:
        writer.ingest([carrier, prompt, reply])
        result = writer.on_session_end(SESSION, [carrier, prompt, reply])
        assert (result.stage, result.reason) == ("raw", "not_verified")
    original, leaves, _ = _snapshot(db)
    assert len(original) == 6 and len(leaves) == 1

    cold = [dict(carrier), dict(prompt), dict(reply)]
    del cold[1]["display_metadata"]
    del cold[2]["timestamp"]  # Gateway projection keeps the assistant UID.
    if change == "fresh_uids":
        cold[1]["message_uid"] = "different-user"
        cold[2]["message_uid"] = "different-assistant"
    elif change == "replaced_presentation":
        cold[1]["api_content"] = "Entirely different displayed text"
    elif change == "changed_carrier":
        cold[0]["message_uid"] = "different-summary"
    else:
        with closing(sqlite3.connect(db)) as editor, editor:
            if change == "changed_row":
                editor.execute("UPDATE messages SET observed_at=999 WHERE store_id=6")
            elif change == "changed_source":
                editor.execute("UPDATE messages SET source='other' WHERE store_id=6")
            elif change == "changed_leaf":
                editor.execute("UPDATE summary_nodes SET summary='Changed'")
            elif change == "row_nul":
                editor.execute("UPDATE messages SET content=content||char(0)||'changed' WHERE store_id=6")
            elif change == "leaf_nul":
                editor.execute("UPDATE summary_nodes SET summary=summary||char(0)||'changed'")
            elif change == "missing_receipt":
                editor.execute("DELETE FROM metadata WHERE key=?", ("compacted_append_v1:" + CHAT,))

    # Equal text on *both* sides of the genuine new turn still counts twice.
    new_pair = [_message("user", "Same question", 3000., "send-C"),
                _message("assistant", "Same answer", 3001., "reply-C")]
    with _bound_engine(config, tmp_path) as restarted:
        view = cold + new_pair
        restarted.ingest(view)
        after_ingest = _snapshot(db)[0]
        restarted.on_session_end(SESSION, view)
    after_close, after_leaves, _ = _snapshot(db)
    assert after_close == after_ingest
    if change not in (None, "unmarked"):
        assert len(after_close) == 10  # Unproved B is preserved.
    else:
        assert after_close[:6] == original and after_leaves == leaves
        assert _row_images(after_close[6:]) == _expected_rows(new_pair, first_id=7)
        with _bound_engine(config, tmp_path) as next_restart:
            next_restart.ingest(view + [_message("user", "D", 4000., "send-D"),
                                        _message("assistant", "Answer D", 4001., "reply-D")])
        assert len(_snapshot(db)[0]) == 10
