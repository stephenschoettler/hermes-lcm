"""Re-binding an existing session must not store the replayed messages again (#631).

A host re-bind (restart, session switch) replays the post-compaction active context
``[scaffold + summaries] + [fresh tail]``. When the store also holds a row the replay does not carry (e.g. an
orphan-recovery tool row), text cannot prove the replay, and the fresh tail was appended again on every re-bind.
The host's ``message_uid`` decides it instead.

``TestRebindReplayWindowDedup`` holds the five cases of the issue on a host that sends ids. They drive the real
``compress`` (offline summarizer), then bind a fresh engine to the same session and replay. All content is synthetic.
"""
from __future__ import annotations

import json
import sqlite3
import uuid

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.store import MessageStore

SESSION = "rebind-sess"
ORPHAN = (
    "[Orphan recovery: interrupted side-effecting tool may have executed; "
    "its result was not observed.]"
)


def _engine(tmp_path, session=SESSION, **settings):
    config = LCMConfig(
        database_path=str(tmp_path / "lcm.db"),
        leaf_chunk_tokens=120,
        condensation_fanin=2,
        fresh_tail_count=6,
        context_threshold=0.05,
        incremental_max_depth=3,
        **settings,
    )
    eng = LCMEngine(config=config, hermes_home=str(tmp_path))
    eng.on_session_start(session)
    return eng


def _saved(messages):
    """What the host does when it saves a list: each message without an id gets one and keeps it."""
    for msg in messages:
        msg.setdefault("message_uid", uuid.uuid4().hex)
    return messages


def _new(*messages):
    """The same words sent again: copies with ids of their own."""
    return _saved([{k: v for k, v in msg.items() if k != "message_uid"} for msg in messages])


def _without_ids(messages):
    return [{k: v for k, v in msg.items() if k != "message_uid"} for msg in messages]


def _transcript(n_pairs=30):
    msgs = [{"role": "system", "content": "You are a helpful assistant."}]
    for i in range(n_pairs):
        msgs.append({"role": "user", "content": f"do task {i} " + ("w" * 30)})
        msgs.append({
            "role": "assistant",
            "content": "",
            "tool_calls": [{"id": f"c{i}", "type": "function",
                            "function": {"name": "run", "arguments": f'{{"i": {i}}}'}}],
        })
        msgs.append({"role": "tool", "tool_call_id": f"c{i}", "content": f"result {i} " + ("z" * 60)})
        msgs.append({"role": "assistant", "content": f"done {i}"})
    return msgs


def _query(tmp_path, sql, args=()):
    conn = sqlite3.connect(str(tmp_path / "lcm.db"))
    try:
        rows = conn.execute(sql, args).fetchall()
        conn.commit()
        return rows
    finally:
        conn.close()


def _rows(tmp_path, session=SESSION):
    return _query(tmp_path, "SELECT COUNT(*) FROM messages WHERE session_id=?", (session,))[0][0]


def _count(tmp_path, content):
    return _query(tmp_path, "SELECT COUNT(*) FROM messages WHERE session_id=? AND content=?", (SESSION, content))[0][0]


def _forget_ids(tmp_path):
    """A store written before the id columns were."""
    _query(tmp_path, "UPDATE messages SET host_uid = NULL, host_absorbed_uids = NULL")


def _compacted(tmp_path, transcript=None):
    """Run a real compaction and return (engine, post-compaction context as the host saved it)."""
    eng = _engine(tmp_path)
    compressed = eng.compress(_saved(_transcript()) if transcript is None else transcript, current_tokens=10**9)
    assert eng._last_compression_status == "compacted", eng._last_compression_status
    assert any(eng._is_replayed_context_scaffold_message(m) for m in compressed)
    return eng, compressed if transcript is not None else _saved(compressed)


def _store_only_row(eng):
    # A row the store holds but the host transcript never carries, e.g. the
    # orphan-recovery tool row written at shutdown.
    eng._store.append_batch(SESSION, [{"role": "tool", "tool_call_id": "c29", "content": ORPHAN}])


def _rebind_ingest(tmp_path, messages, session=SESSION):
    fresh = _engine(tmp_path, session)  # restarted process: cursor unknown -> reconcile
    assert fresh._ingest_cursor_needs_reconcile
    fresh._ingest_messages([dict(m) for m in messages])
    return fresh


def _tail(eng, compressed):
    return [m for m in compressed if m["role"] != "system" and not eng._is_replayed_context_scaffold_message(m)]


class TestRebindReplayWindowDedup:
    def test_replaying_real_compacted_context_twice_appends_nothing(self, tmp_path):
        eng, compressed = _compacted(tmp_path)
        _store_only_row(eng)
        n0 = _rows(tmp_path)
        _rebind_ingest(tmp_path, compressed)
        assert _rows(tmp_path) == n0
        _rebind_ingest(tmp_path, compressed)
        assert _rows(tmp_path) == n0

    def test_replay_over_already_duplicated_store_appends_nothing(self, tmp_path):
        # Backlog shape: the fresh tail was already re-appended once by an
        # earlier missed replay, then a store-only row landed after it.
        eng, compressed = _compacted(tmp_path)
        eng._store.append_batch(SESSION, [dict(m) for m in _tail(eng, compressed)])
        _store_only_row(eng)
        n0 = _rows(tmp_path)
        _rebind_ingest(tmp_path, compressed)
        assert _rows(tmp_path) == n0

    def test_new_turn_repeating_stored_tail_is_still_appended(self, tmp_path):
        # No-loss control: a genuinely new turn whose content repeats the
        # last stored turn exactly must be appended, not skipped as replay.
        eng, compressed = _compacted(tmp_path)
        _store_only_row(eng)
        n0 = _rows(tmp_path)
        last_user = next(m for m in reversed(compressed) if m.get("role") == "user")
        last_asst = compressed[-1]
        assert last_asst.get("role") == "assistant"
        before_user = _count(tmp_path, last_user["content"])
        _rebind_ingest(tmp_path, compressed + _new(last_user, last_asst))
        assert _rows(tmp_path) == n0 + 2
        assert _count(tmp_path, last_user["content"]) == before_user + 1

    def test_new_turn_after_clean_replay_is_appended(self, tmp_path):
        eng, compressed = _compacted(tmp_path)
        _store_only_row(eng)
        n0 = _rows(tmp_path)
        _rebind_ingest(tmp_path, compressed + _new({"role": "user", "content": "GENUINELY_NEW_TURN"}))
        assert _rows(tmp_path) == n0 + 1
        assert _count(tmp_path, "GENUINELY_NEW_TURN") == 1

    def test_delta_without_scaffold_is_never_deduplicated(self, tmp_path):
        # Dup-over-loss: an anchorless delta that repeats stored words is kept.
        eng, compressed = _compacted(tmp_path)
        _store_only_row(eng)
        n0 = _rows(tmp_path)
        _rebind_ingest(tmp_path, _new(*_tail(eng, compressed)[-2:]))
        assert _rows(tmp_path) == n0 + 2


def test_host_without_ids_keeps_the_text_answer(tmp_path):
    """The issue's first case as filed: without ids the ambiguous tail is still stored again (dup over loss)."""
    eng, compressed = _compacted(tmp_path, transcript=_transcript())
    assert not any("message_uid" in m for m in compressed)
    _store_only_row(eng)
    n0 = _rows(tmp_path)
    fresh = _rebind_ingest(tmp_path, compressed)
    assert _rows(tmp_path) == n0 + len(_tail(eng, compressed))
    assert fresh._last_ingest_reconciliation["reason"] == "skipped scaffold-only prefix"


def test_row_without_an_id_in_a_list_with_ids_keeps_the_text_answer(tmp_path):
    # The newest user message has no id until the host saves the turn.
    eng, compressed = _compacted(tmp_path)
    _store_only_row(eng)
    n0 = _rows(tmp_path)
    _rebind_ingest(tmp_path, compressed + [{"role": "user", "content": "not saved yet"}])
    assert _rows(tmp_path) == n0 + 1
    assert _count(tmp_path, "not saved yet") == 1


def test_a_gap_in_the_store_is_filled_in_order(tmp_path):
    # The store only appends, and a compaction maps messages to rows in ascending order. So the missing message and
    # what follows it are stored once more, as one run; the message alone, at the end, would hide all that follow it.
    messages = _saved(_transcript(4))
    _engine(tmp_path)._ingest_messages(messages)
    _query(tmp_path, "DELETE FROM messages WHERE host_uid = ?", (messages[5]["message_uid"],))
    n0 = _rows(tmp_path)
    eng = _rebind_ingest(tmp_path, messages)
    n1 = _rows(tmp_path)
    mapped = eng._get_store_ids_for_messages([dict(m) for m in messages])
    assert len(mapped) == len(messages)
    assert [m["content"] for m in eng._store.get_session_tail(SESSION, limit=n1 - n0)] == [
        m["content"] for m in messages[5:]]
    _rebind_ingest(tmp_path, messages)
    assert _rows(tmp_path) == n1


def test_old_message_without_an_id_before_known_ones_is_stored_once(tmp_path):
    # A host upgrade gives old messages their ids over several starts, so one in the middle can lack it for a while.
    eng, compressed = _compacted(tmp_path)
    _store_only_row(eng)
    at = compressed.index(_tail(eng, compressed)[2])
    compressed[at] = _without_ids(compressed[at:at + 1])[0] | {"content": "no id, not stored"}
    _rebind_ingest(tmp_path, compressed)
    n1 = _rows(tmp_path)
    assert _count(tmp_path, "no id, not stored") == 1
    _rebind_ingest(tmp_path, compressed)
    assert _rows(tmp_path) == n1


def test_repeated_short_messages_with_new_ids_are_not_lost(tmp_path):
    # [ok, done] stored twice, replayed as the first pair and a new pair: text alone calls the new pair stored.
    system, ok, done = _saved([{"role": "system", "content": "s"}, {"role": "user", "content": "ok"},
                               {"role": "assistant", "content": "done"}])
    stored = [system, ok, done, *_new(ok, done)]
    _engine(tmp_path)._ingest_messages(stored)
    _rebind_ingest(tmp_path, [system, ok, done, *_new(ok, done)])
    assert _count(tmp_path, "ok") == _count(tmp_path, "done") == 3


def test_changed_text_under_a_known_id_keeps_the_first_text(tmp_path):
    messages = _saved(_transcript(4))
    _engine(tmp_path)._ingest_messages(messages)
    n0 = _rows(tmp_path)
    messages[3] = messages[3] | {"content": "[old tool result shortened by the host]"}
    _rebind_ingest(tmp_path, messages)
    assert _rows(tmp_path) == n0
    assert _count(tmp_path, "[old tool result shortened by the host]") == 0


def test_messages_the_host_folded_together(tmp_path):
    system, first, second, late = _saved([{"role": "system", "content": "s"}, {"role": "user", "content": "one"},
                                          {"role": "user", "content": "two"}, {"role": "user", "content": "three"}])
    _engine(tmp_path)._ingest_messages([system, first, second])
    folded = first | {"content": "one\n\ntwo", "_absorbed_message_uids": [second["message_uid"]]}
    _rebind_ingest(tmp_path, [system, folded])
    assert _rows(tmp_path) == 3  # both parts are stored
    folded = first | {"content": "one\n\ntwo\n\nthree",
                      "_absorbed_message_uids": [second["message_uid"], late["message_uid"]]}
    _rebind_ingest(tmp_path, [system, folded])
    assert _rows(tmp_path) == 4  # one part is not: the row is stored whole
    _rebind_ingest(tmp_path, [system, folded])
    _rebind_ingest(tmp_path, [system, first, second, late])
    assert _rows(tmp_path) == 4


def test_message_folded_into_a_summary_is_stored(tmp_path):
    eng, compressed = _compacted(tmp_path)
    at = next(i for i, m in enumerate(compressed)
              if m["role"] != "system" and eng._is_replayed_context_scaffold_message(m))
    n0 = _rows(tmp_path)
    compressed[at] = compressed[at] | {"content": compressed[at]["content"] + "\n\nPERSON",
                                       "_absorbed_message_uids": [uuid.uuid4().hex]}
    _rebind_ingest(tmp_path, compressed)
    n1 = _rows(tmp_path)
    assert _count(tmp_path, compressed[at]["content"]) == 1
    assert n1 == n0 + 1 + len(_tail(eng, compressed))  # in order, so with what follows it
    _rebind_ingest(tmp_path, compressed)
    assert _rows(tmp_path) == n1


class TestRowsFromBeforeTheIds:
    def test_rows_the_text_matcher_proves_get_their_ids(self, tmp_path):
        messages = _saved(_transcript(4))
        _engine(tmp_path)._ingest_messages(messages)
        _forget_ids(tmp_path)
        n0 = _rows(tmp_path)
        _rebind_ingest(tmp_path, messages)
        stored = _query(tmp_path, "SELECT host_uid FROM messages ORDER BY store_id")
        assert [uid for uid, in stored] == [m["message_uid"] for m in messages]
        # From here on the ids decide, also where text cannot.
        _store_only_row(_engine(tmp_path))
        _rebind_ingest(tmp_path, messages[-6:])
        assert _rows(tmp_path) == n0 + 1

    def test_compacted_session_is_stored_once_more_and_never_again(self, tmp_path):
        eng, compressed = _compacted(tmp_path)
        _store_only_row(eng)
        _forget_ids(tmp_path)
        n0 = _rows(tmp_path)
        _rebind_ingest(tmp_path, compressed)
        n1 = _rows(tmp_path)
        assert n1 == n0 + len(_tail(eng, compressed))  # text cannot tell, so today's answer stands once
        _rebind_ingest(tmp_path, compressed)
        _rebind_ingest(tmp_path, compressed)
        assert _rows(tmp_path) == n1

    def test_row_stored_before_the_host_saved_it_is_found_between_its_neighbours(self, tmp_path):
        eng, compressed = _compacted(tmp_path)
        _store_only_row(eng)
        tail = _tail(eng, compressed)
        middle = tail[len(tail) // 2]
        _query(tmp_path, "UPDATE messages SET host_uid = NULL WHERE host_uid = ?", (middle["message_uid"],))
        n0 = _rows(tmp_path)
        _rebind_ingest(tmp_path, compressed)
        assert _rows(tmp_path) == n0
        assert _query(tmp_path, "SELECT COUNT(*) FROM messages WHERE host_uid = ?", (middle["message_uid"],)) == [(1,)]

    def test_no_id_is_given_past_a_row_that_is_another_message(self, tmp_path):
        system, ok, done = _saved([{"role": "system", "content": "s"}, {"role": "user", "content": "ok"},
                                   {"role": "assistant", "content": "done"}])
        _engine(tmp_path)._ingest_messages([system, ok, done])
        _query(tmp_path, "UPDATE messages SET host_uid = NULL WHERE content = 'ok'")
        _rebind_ingest(tmp_path, [system, *_new(ok, done)])
        assert _query(tmp_path, "SELECT host_uid FROM messages WHERE content = 'ok' LIMIT 1") == [(None,)]
        # The row without an id may be the new "ok". It cannot be the new "done", which is stored.
        assert (_count(tmp_path, "ok"), _count(tmp_path, "done")) == (1, 2)

    def test_no_id_is_given_when_a_message_without_one_has_the_same_words(self, tmp_path):
        start, end = _saved([{"role": "user", "content": "start"}, {"role": "user", "content": "end"}])
        ok = {"role": "assistant", "content": "ok"}
        _engine(tmp_path)._ingest_messages([start, ok, end])
        live = [start | {"content": "changed by the host"}, ok, *_new({"role": "user", "content": "next"}, ok), end]
        _rebind_ingest(tmp_path, live)
        assert _query(tmp_path, "SELECT content, host_uid FROM messages ORDER BY store_id") == [
            ("start", start["message_uid"]), ("ok", None), ("end", end["message_uid"]),
            *((m["content"], m["message_uid"]) for m in live[2:])]
        n1 = _rows(tmp_path)
        _rebind_ingest(tmp_path, live)
        assert _rows(tmp_path) == n1

    @pytest.mark.parametrize("last", [[{"role": "assistant", "content": "done"}], []])
    def test_a_row_answers_for_one_message_only(self, tmp_path, last):
        system, ok, *last = _saved([{"role": "system", "content": "s"}, {"role": "user", "content": "ok"}, *last])
        unsaved = [{"role": "user", "content": "ok"}, {"role": "assistant", "content": "wait"}]
        _engine(tmp_path)._ingest_messages([system, *unsaved, ok, *last])
        [again] = _new(ok)
        _rebind_ingest(tmp_path, [system, *unsaved, again, *last])
        # The row without an id is the first "ok", so the second one is not stored yet.
        assert _query(tmp_path, "SELECT COUNT(*) FROM messages WHERE host_uid = ?", (again["message_uid"],)) == [(1,)]

    def test_no_id_is_given_to_rows_in_another_order(self, tmp_path):
        start, x, y, end = _saved([{"role": "user", "content": text} for text in ("start", "x", "y", "end")])
        _engine(tmp_path)._ingest_messages([start, *_without_ids([x, y]), end])
        live = [start | {"content": "changed by the host"}, y, x, end]
        _rebind_ingest(tmp_path, live)
        assert _query(tmp_path, "SELECT content, host_uid FROM messages ORDER BY store_id") == [
            ("start", start["message_uid"]), ("x", None), ("y", None), ("end", end["message_uid"]),
            *((m["content"], m["message_uid"]) for m in live[1:])]

    @pytest.mark.parametrize("closed", [False, True])
    def test_a_compacted_row_is_no_message_of_the_live_list(self, tmp_path, closed):
        eng, compressed = _compacted(tmp_path)
        frontier = eng._last_compacted_store_id
        if closed:
            eng._lifecycle.finalize_session(eng._conversation_id, SESSION, frontier)
        [(old,)] = _query(tmp_path, "SELECT content FROM messages WHERE role = 'user' AND store_id < ? ORDER BY store_id "
                          "LIMIT 1", (frontier,))
        _query(tmp_path, "UPDATE messages SET host_uid = NULL WHERE store_id <= ?", (frontier,))
        tail = _tail(eng, compressed)
        at = compressed.index(tail[0])
        for again in (_new({"role": "user", "content": old}), [{"role": "user", "content": old}]):
            before = _count(tmp_path, old)
            live = [*compressed[:at], *again, tail[0] | {"content": "changed by the host"}, *tail[1:]]
            _rebind_ingest(tmp_path, live)
            assert _count(tmp_path, old) == before + 1

    def test_existing_database_gets_the_columns(self, tmp_path):
        path = tmp_path / "lcm.db"
        MessageStore(path).close()
        for index in ("idx_msg_host_uid", "idx_msg_host_absorbed"):
            _query(tmp_path, f"DROP INDEX {index}")
        for column in ("host_uid", "host_absorbed_uids"):
            _query(tmp_path, f"ALTER TABLE messages DROP COLUMN {column}")
        store = MessageStore(path)
        store.append(SESSION, {"role": "user", "content": "x", "message_uid": "a", "_absorbed_message_uids": ["b"]})
        store.close()
        assert _query(tmp_path, "SELECT host_uid, host_absorbed_uids FROM messages") == [("a", '["b"]')]


def test_ignored_message_stays_out_and_moves_nothing(tmp_path):
    pytest.importorskip("regex")  # without it the engine ignores the patterns
    settings = {"ignore_message_patterns": ["^heartbeat"]}
    messages = _saved(_transcript(4))
    messages.insert(9, _saved([{"role": "user", "content": "heartbeat 1"}])[0])
    eng = _engine(tmp_path, **settings)
    eng._ingest_messages(messages)
    _store_only_row(eng)
    n0 = _rows(tmp_path)
    assert n0 == len(messages)  # one ignored, one store-only
    _engine(tmp_path, **settings)._ingest_messages(messages + _new({"role": "user", "content": "next"}))
    assert _rows(tmp_path) == n0 + 1
    assert _count(tmp_path, "heartbeat 1") == 0


def test_session_opened_by_a_compaction_knows_its_parents_rows(tmp_path):
    eng, compressed = _compacted(tmp_path)
    eng.on_session_start("child", boundary_reason="compression", old_session_id=SESSION)
    turn = _new({"role": "user", "content": "in the child"}, {"role": "assistant", "content": "yes"})
    eng._ingest_messages(compressed + turn)
    assert _rows(tmp_path, "child") == 2
    _rebind_ingest(tmp_path, compressed + turn, "child")
    assert _rows(tmp_path, "child") == 2


def test_branch_keeps_its_own_copy(tmp_path):
    messages = _saved(_transcript(2))
    _engine(tmp_path)._ingest_messages(messages)
    _engine(tmp_path, "branch")._ingest_messages(messages[:3])
    _rebind_ingest(tmp_path, messages, "branch")
    assert _rows(tmp_path, "branch") == len(messages)


@pytest.mark.parametrize("error", [sqlite3.OperationalError("locked"), ValueError("bad json")])
def test_failed_lookup_keeps_the_text_answer(tmp_path, monkeypatch, error):
    eng, compressed = _compacted(tmp_path)
    _store_only_row(eng)
    n0 = _rows(tmp_path)

    def fail(*_args):
        raise error

    monkeypatch.setattr("hermes_lcm.host_uid.known", fail)
    _rebind_ingest(tmp_path, compressed)
    assert _rows(tmp_path) == n0 + len(_tail(eng, compressed))


def test_changed_and_folded_messages_keep_their_rows_in_a_compaction(tmp_path):
    messages = _saved(_transcript())
    _engine(tmp_path)._ingest_messages(messages)
    n0 = _rows(tmp_path)
    user, call, result, done, second, *rest = messages[1:]
    live = [messages[0], user, call, result | {"content": "[old tool result shortened by the host]"},
            done | {"content": "done 0, and more", "_absorbed_message_uids": [second["message_uid"]]}, *rest]
    eng = _rebind_ingest(tmp_path, live)
    eng.compress(live, current_tokens=10**9)
    assert _rows(tmp_path) == n0
    sources = {row for ids, in _query(tmp_path, "SELECT source_ids FROM summary_nodes WHERE source_type = 'messages'")
               for row in json.loads(ids)}
    # Every row behind the frontier but the system prompt can be opened from a summary.
    assert sources == set(range(2, eng._last_compacted_store_id + 1))
