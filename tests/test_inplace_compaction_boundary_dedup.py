"""An in-place compaction boundary must not store any message twice (upstream #645).

Hermes closes an in-place (same session id) compaction with
``on_session_end(sid, <pre-compaction list>)`` and then
``on_session_start(sid, boundary_reason="compression", old_session_id=sid)``,
and continues with the list compress() returned.  compress() has already
stored the whole pre-compaction list and rebased the ingest cursor to the
shorter returned list.  The session-end flush used to slice the long list at
that short cursor, re-storing its tail, and left the cursor at the long length,
so the next appended messages were silently skipped.
"""

import json
import sqlite3
import types
from uuid import NAMESPACE_URL, uuid4, uuid5

import pytest

from hermes_lcm import escalation
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine

SID = "inplace-boundary-session"


def _stub_leaf(self, chunk, focus_topic=None, deadline=None):
    tokens = sum(len(str(m.get("content") or "")) for m in chunk) // 4
    return list(chunk), tokens, "LEAF stub summary", 1, 1


def _tool_pair(k: int) -> list[dict]:
    body = "\n".join(f"BLOCK {k:02d} LINE {j:02d} " + "abcdefghij" * 9 for j in range(1, 61))
    return [
        {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "id": f"call_{k}",
                    "type": "function",
                    "function": {"name": "terminal", "arguments": json.dumps({"command": f"part {k}"})},
                }
            ],
        },
        {"role": "tool", "tool_call_id": f"call_{k}", "content": body},
    ]


@pytest.fixture
def engine(tmp_path, monkeypatch):
    monkeypatch.setattr(escalation, "_call_llm_for_summary", lambda *a, **k: "CONDENSED stub")
    config = LCMConfig(
        database_path=str(tmp_path / "lcm.db"),
        large_output_externalization_path=str(tmp_path / "externalized"),
        context_threshold=0.05,
        fresh_tail_count=6,
        leaf_chunk_tokens=1500,
        dynamic_leaf_chunk_enabled=False,
    )
    instance = LCMEngine(config=config, hermes_home=str(tmp_path / "home"))
    instance._summarize_leaf_chunk_with_rescue = types.MethodType(_stub_leaf, instance)
    instance.update_model(
        model="claude-opus-4-1", context_length=200_000, provider="anthropic",
        base_url="", api_key="", api_mode="anthropic_messages",
    )
    instance.on_session_start(SID, platform="cli")
    try:
        yield instance
    finally:
        instance.shutdown()


def _stored_keys(engine: LCMEngine) -> list[str]:
    return [
        f"{row['role']}|{row.get('tool_call_id') or ''}|{row.get('tool_calls') or ''}|{(row.get('content') or '')[:40]}"
        for row in engine._store.get_session_messages(SID, limit=10_000)
    ]


@pytest.mark.parametrize("legacy_saved_view", [False, True], ids=["marked", "legacy-untagged"])
def test_resumed_summary_keeps_identical_new_user_as_a_separate_occurrence(tmp_path, monkeypatch, legacy_saved_view):
    config = LCMConfig(database_path=str(tmp_path / "repeated.db"), fresh_tail_count=0,
                       fresh_tail_max_tokens=0, leaf_chunk_tokens=64, dynamic_leaf_chunk_enabled=False)
    monkeypatch.setattr(LCMEngine, "_summarize_leaf_chunk_with_rescue", _stub_leaf)
    prompt = "Show the original request again"
    original = [
        {"role": "user", "content": prompt},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": "tool_1", "type": "function", "function": {"name": "todo_list", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "tool_1", "content": "[]"},
        {"role": "assistant", "content": "The first answer. " * 150},
    ]
    session = dict(platform="cli", conversation_id=SID, context_length=65536)
    first = LCMEngine(config=config, hermes_home=str(tmp_path))
    try:
        first.on_session_start(SID, **session)
        projection = first.compress(original, force=True)
        assert len(projection) == 1 and projection[0]["role"] == "user"
        assert projection[0].get("_compressed_summary") is True
        first.on_session_end(SID, original)
        first.on_session_start(SID, boundary_reason="compression", old_session_id=SID, **session)
        first.on_session_end(SID, projection)
        original_rows = first._store.get_session_messages(SID)
        assert [(r["role"], r["content"]) for r in original_rows] == [(m["role"], m["content"]) for m in original]
    finally:
        first.shutdown()

    reopened = LCMEngine(config=config, hermes_home=str(tmp_path))
    try:
        reopened.on_session_start(SID, **session)
        follow_up = [{"role": "user", "content": prompt}, {"role": "assistant", "content": "The second answer."}]
        saved = dict(projection[0])
        if legacy_saved_view:
            del saved["_compressed_summary"]
        history = [saved, *follow_up]
        reopened.ingest(history)
        reopened.on_session_end(SID, history)
        rows = reopened._store.get_session_messages(SID)
        assert rows[:len(original_rows)] == original_rows
        new = rows[len(original_rows):]
        assert [(r["role"], r["content"]) for r in new] == [(m["role"], m["content"]) for m in follow_up]
        assert original_rows[-1]["store_id"] < new[0]["store_id"] < new[1]["store_id"]
    finally:
        reopened.shutdown()


@pytest.mark.parametrize("change", [None, "no_ack", "reset", "foreign_carrier", "source", "leaf", "tail",
                                    "archive_time", "address", "admission", "reset_before_close",
                                    "cold_omits_ids", "reused_cold_address", "codex", "codex_changed",
                                    "codex_incomplete", "codex_incomplete_at_append", "rehydrated",
                                    "rehydrated_wrong_uid", "rehydrated_reused_uid", "rehydrated_edited_row",
                                    "rehydrated_missing_user_time", "rehydrated_unpersisted",
                                    "rehydrated_changed_after_join"])
def test_manual_summary_cold_close(tmp_path, monkeypatch, change):
    """Gateway /compress adopts in place, then evicts the agent that still holds A's raw list."""
    config = LCMConfig(database_path=str(tmp_path / "lcm.db"), fresh_tail_count=0,
                       fresh_tail_max_tokens=0, leaf_chunk_tokens=64, dynamic_leaf_chunk_enabled=False)
    monkeypatch.setattr(LCMEngine, "_summarize_leaf_chunk_with_rescue", _stub_leaf)
    scope = dict(platform="cli", conversation_id="agent:cli:manual-compaction", context_length=65536)
    prompt = "Show the original request again"

    def sent(row_id):
        # The canonical dict produced by the gateway for an admitted text turn.
        admission = uuid4().hex
        owner = str(uuid5(NAMESPACE_URL, json.dumps(["local", None, None, SID, None, admission])))
        return {"role": "user", "content": prompt, "message_uid": uuid4().hex, "_row_id": row_id,
                "_db_persisted": True, "timestamp": 1700000000.0 + row_id,
                "platform_message_id": admission,
                "display_metadata": {"gateway_input_owner": owner, "submission_id": uuid4().hex}}

    def stored(row_id, role, content, **extra):
        return {"role": role, "content": content, "message_uid": uuid4().hex, "_row_id": row_id,
                "_db_persisted": True, "timestamp": 1700000000.0 + row_id, **extra}

    rehydrated = change is not None and change.startswith("rehydrated")
    codex = rehydrated or (change is not None and change.startswith("codex"))

    def reply(row_id, content):
        message = stored(row_id, "assistant", content, reasoning=None, finish_reason="stop")
        if codex:
            message["codex_message_items"] = [{
                "type": "message", "role": "assistant", "status": "completed", "phase": "final_answer",
                "id": f"msg_{row_id}", "_codex_output_index": 1,
                "content": [{"type": "output_text", "text": content}],
            }]
        return message

    first_answer = "First answer. " * 150
    if codex:
        original = [sent(1), reply(2, "Opening answer."), sent(3), reply(4, first_answer.strip())]
    else:
        original = [sent(1), stored(2, "assistant", "", tool_calls=[
            {"id": "call_1", "type": "function", "function": {"name": "todo_list", "arguments": "{}"}}]),
            stored(3, "tool", '{"todos":[]}', tool_call_id="call_1", tool_name="todo_list"),
            reply(4, first_answer)]
    writer = LCMEngine(config=config, hermes_home=str(tmp_path))
    try:
        writer.on_session_start(SID, **scope)
        if rehydrated:
            writer.ingest(original[:2])
            # The gateway reloads the first exchange on the next turn. It
            # preserves host UIDs and the user timestamp, but rebuilds the
            # message dicts and omits addresses and the assistant timestamp.
            original[:2] = [dict(msg) for msg in original[:2]]
            for msg in original[:2]:
                for key in ("_row_id", "display_metadata", "platform_message_id"):
                    msg.pop(key, None)
            del original[1]["timestamp"]
            if change == "rehydrated_wrong_uid":
                original[1]["message_uid"] = uuid4().hex
            if change == "rehydrated_reused_uid":
                original[3]["message_uid"] = original[1]["message_uid"]
            if change == "rehydrated_missing_user_time":
                del original[0]["timestamp"]
            if change == "rehydrated_unpersisted":
                del original[1]["_db_persisted"]
        writer.ingest(original)
        # The manual gateway passes a fresh JSON copy, commits the returned view,
        # notifies the compressor, and only then evicts the resident raw transcript.
        (carrier,) = writer.compress(json.loads(json.dumps(original)), force=True)
        assert carrier.get("_compressed_summary") is True
        carrier.setdefault("message_uid", uuid4().hex)  # the host stamps this at archive insertion
        # The gateway agent runs as cli, while its manual mutation notifies
        # under the local adapter's platform (session_mutation_compress._platform).
        if change != "no_ack":
            writer.on_session_start(SID, old_session_id=SID, boundary_reason="compression",
                                    conversation_id=scope["conversation_id"], platform="local")
        if change == "reset_before_close":
            writer._lifecycle.record_reset(scope["conversation_id"])
        if change == "rehydrated_edited_row":
            with sqlite3.connect(config.database_path) as external:
                external.execute("UPDATE messages SET observed_at=observed_at+1 WHERE store_id=2")
        if change == "rehydrated_changed_after_join":
            original[1]["message_uid"] = uuid4().hex
        first_close = writer.on_session_end(SID, original)
        if rehydrated and change != "rehydrated":
            assert (first_close.ok, first_close.stage, first_close.reason) == (False, "raw", "not_verified")
        else:
            assert first_close.ok and first_close.stage == "complete"
        if change == "reset":
            # A different writer records the reset without changing the old rows.
            writer._lifecycle.record_reset(scope["conversation_id"])
        before = writer._store.get_session_messages(SID)
        leaf, = writer._dag.get_session_nodes(SID)
        assert len(before) == 4 and leaf.source_ids == [r["store_id"] for r in before]
    finally:
        writer.shutdown()

    reader = LCMEngine(config=config, hermes_home=str(tmp_path))
    try:
        reader.on_session_start(SID, **scope)
        # Stock gateway replay retains the user's timestamp, marker, UID and
        # summary flag, dropping the physical row id from the history dict.
        replay = dict(carrier, timestamp=1700000005.0, _db_persisted=True)
        if change == "foreign_carrier":
            replay["message_uid"] = "other-host-occurrence"
        followup = [sent(6), reply(7, "Second answer.")]
        history = [replay, *followup]
        if change == "codex_incomplete_at_append":
            followup[1]["codex_message_items"][0]["status"] = "incomplete"
        reader.ingest(history)
        if change == "codex_incomplete_at_append":
            followup[1]["codex_message_items"][0]["status"] = "completed"
        raw = reader._store.get_session_messages(SID)
        assert raw[:4] == before and len(raw) == 6
        assert [row["content"] for row in raw[4:]] == [m["content"] for m in followup]
        assert raw[3]["store_id"] < raw[4]["store_id"] < raw[5]["store_id"]

        if change == "address":
            history[1]["_row_id"] = history[2]["_row_id"]
        if change == "admission":
            history[1].update(display_metadata=sent(6)["display_metadata"])
        if change == "cold_omits_ids":
            for msg in followup:
                for key in ("_row_id", "display_metadata", "platform_message_id"):
                    msg.pop(key, None)
        if change == "codex_changed":
            followup[1]["codex_message_items"][0]["content"][0]["text"] = "Different answer."
        if change == "codex_incomplete":
            followup[1]["codex_message_items"][0]["status"] = "incomplete"
        mutations = {"archive_time": "UPDATE messages SET timestamp=0 WHERE role='tool'",
                     "source": "UPDATE messages SET content='replaced' WHERE role='tool'",
                     "leaf": "UPDATE summary_nodes SET expand_hint='replaced'",
                     "tail": "UPDATE messages SET observed_at=observed_at + 1 WHERE store_id=6"}
        if change in mutations:
            with sqlite3.connect(config.database_path) as external:
                external.execute(mutations[change])
            raw = reader._store.get_session_messages(SID)
            leaf, = reader._dag.get_session_nodes(SID)
        final = reader.on_session_end(SID, history)
        assert reader._store.get_session_messages(SID) == raw
        assert reader._dag.get_session_nodes(SID) == [leaf]
        state = reader._lifecycle.get_by_conversation(scope["conversation_id"])
        assert state.current_session_id is None and state.last_finalized_session_id == SID
        accepted = change in (None, "cold_omits_ids", "reused_cold_address", "codex", "rehydrated")
        expected = (True, "complete", "already_complete") if accepted else (False, "raw", "not_verified")
        assert (final.ok, final.stage, final.reason) == expected
    finally:
        reader.shutdown()

    if change in (None, "reused_cold_address", "codex", "rehydrated"):
        after_restart = LCMEngine(config=config, hermes_home=str(tmp_path))
        try:
            after_restart.on_session_start(SID, **scope)
            second_prompt = sent(8)
            second_prompt["content"] = "Continue after restarting the host."
            second_reply = reply(9, "Third answer.")
            cold_history = [*json.loads(json.dumps(history)), second_prompt, second_reply]
            if change == "reused_cold_address":
                # Cold replay omitted B's optional row IDs. C cannot claim B's recorded ID.
                for earlier in cold_history[1:3]:
                    earlier.pop("_row_id")
                second_prompt["_row_id"] = 6
            after_restart.ingest(cold_history)
            last = after_restart.on_session_end(SID, cold_history)
            expected = (False, "raw", "not_verified") if change == "reused_cold_address" else (True, "complete", "already_complete")
            assert (last.ok, last.stage, last.reason) == expected
            all_rows = after_restart._store.get_session_messages(SID)
            assert all_rows[:6] == raw
            assert [row["content"] for row in all_rows[6:]] == [second_prompt["content"], second_reply["content"]]
            assert after_restart._dag.get_session_nodes(SID) == [leaf]
        finally:
            after_restart.shutdown()


def _drive_host_sequence(engine: LCMEngine, pairs: int) -> tuple[int, int]:
    """Run the host's per-turn ingest and in-place compaction boundary sequence."""
    messages: list[dict] = [{"role": "user", "content": "Compaction test."}]
    sent = 1
    compactions = 0
    for k in range(1, pairs + 1):
        messages.extend(_tool_pair(k))
        sent += 2
        engine.ingest(messages)
        tokens = sum(len(str(m.get("content") or "")) for m in messages) // 4 + 2000
        if engine.should_compress(tokens):
            before = list(messages)
            messages = engine.compress(messages, current_tokens=tokens)
            compactions += 1
            engine.on_session_end(SID, before)
            engine.on_session_start(SID, boundary_reason="compression", old_session_id=SID, platform="cli")
            engine.ingest(messages)
    engine.on_session_end(SID, messages)
    return sent, compactions


def test_inplace_compaction_boundaries_store_every_message_exactly_once(engine):
    sent, compactions = _drive_host_sequence(engine, pairs=14)
    assert compactions >= 2, "the fixture must cross several compactions"
    keys = _stored_keys(engine)
    duplicates = sorted({key for key in keys if keys.count(key) > 1})
    assert duplicates == []
    assert len(keys) == sent


def test_boundary_marker_never_swallows_messages_compress_never_saw(engine):
    """A session end with a different list than compress() consumed takes the normal flush.

    The marker is a dedupe shortcut only for the exact pre-compaction list;
    it must never cause a later message to be dropped.
    """
    messages: list[dict] = [{"role": "user", "content": "Compaction test."}]
    for k in range(1, 6):
        messages.extend(_tool_pair(k))
    engine.ingest(messages)
    compressed = engine.compress(messages, current_tokens=50_000)
    assert len(compressed) < len(messages)
    later = list(messages) + [{"role": "user", "content": "late message after compress"}]
    engine.on_session_end(SID, later)
    keys = _stored_keys(engine)
    assert sum(1 for key in keys if "late message after compress" in key) == 1
    assert getattr(engine, "_compress_boundary_marker", None) is None


def test_boundary_marker_expires_when_compacted_context_is_adopted(engine):
    """A same-ID start without a preceding end adopts compress()'s list.

    The marker must not outlive that adoption: if the next turn's ingests are
    lost (e.g. a transient writer lock), a regrown list of the same length that
    happens to end in a repeated message must still be flushed at session end.
    """
    messages: list[dict] = [{"role": "user", "content": "Compaction test."}]
    for k in range(1, 9):
        messages.extend(_tool_pair(k))
    messages.extend([{"role": "user", "content": "continue"}, {"role": "assistant", "content": "OK"}])
    engine.ingest(messages)
    compressed = engine.compress(messages, current_tokens=50_000)
    assert len(compressed) < len(messages)
    engine.on_session_start(SID, boundary_reason="compression", old_session_id=SID, platform="cli")

    regrown = list(compressed)
    n = 0
    while len(regrown) < len(messages) - 2:
        n += 1
        regrown.append({"role": "user", "content": f"filler question {n}"})
    regrown.extend([{"role": "user", "content": "new turn after adoption"}, {"role": "assistant", "content": "OK"}])
    assert len(regrown) == len(messages)
    # The next turn's ingests never landed; only the session-end flush can store it.
    engine.on_session_end(SID, regrown)
    keys = _stored_keys(engine)
    assert sum(1 for key in keys if "new turn after adoption" in key) == 1
