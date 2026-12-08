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
import types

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
