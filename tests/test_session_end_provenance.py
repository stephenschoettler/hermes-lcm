"""Save acknowledgement must follow real committed occurrences and compaction."""
from contextlib import closing
import json
import sqlite3

import pytest

from hermes_lcm import escalation, tokens
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine


SESSION = "physical-provenance"
CONVERSATION = "logical-provenance"
SUMMARY = "Offline summary of the synthetic earlier turns."


@pytest.fixture
def writer(tmp_path, monkeypatch):
    monkeypatch.setattr(tokens, "_get_encoder", lambda: None)
    monkeypatch.setattr(escalation, "_call_llm_for_summary", lambda *args, **kwargs: SUMMARY)
    db = tmp_path / "lcm.db"
    config = LCMConfig(
        database_path=str(db), empty_lifecycle_gc_enabled=False,
        fresh_tail_count=2, leaf_chunk_tokens=32, dynamic_leaf_chunk_enabled=False,
        context_threshold=0.05,
    )
    engine = LCMEngine(config=config, hermes_home=str(tmp_path))
    try:
        engine.on_session_start(SESSION, conversation_id=CONVERSATION, platform="fixture")
        yield engine, db
    finally:
        engine.shutdown()


def _snapshot(db):
    # Separate connection and one consistent snapshot of all durable operands.
    with closing(sqlite3.connect(f"{db.as_uri()}?mode=ro", uri=True)) as reader:
        reader.execute("BEGIN")
        rows = reader.execute("SELECT * FROM messages ORDER BY store_id").fetchall()
        originals = reader.execute(
            "SELECT store_id, session_id, conversation_id, role, content, observed_at, "
            "observed_at_source FROM messages ORDER BY store_id"
        ).fetchall()
        lifecycle = reader.execute(
            "SELECT conversation_id, current_session_id, last_finalized_session_id, "
            "last_finalized_at FROM lcm_lifecycle_state ORDER BY conversation_id"
        ).fetchall()
        nodes = reader.execute(
            "SELECT node_id, session_id, source_type, source_ids, summary "
            "FROM summary_nodes ORDER BY node_id"
        ).fetchall()
    return rows, originals, lifecycle, nodes


def _verify_originals(originals, inputs):
    assert len({row[0] for row in originals}) == len(inputs)
    assert [row[1:] for row in originals] == [
        (SESSION, CONVERSATION, msg["role"], msg["content"], msg.get("timestamp"),
         "host_message_timestamp" if "timestamp" in msg else None)
        for msg in inputs
    ]


def _check_finalized(lifecycle):
    [(conversation, current, last, when)] = lifecycle
    assert (conversation, current, last) == (CONVERSATION, None, SESSION)
    assert when is not None


def _assert_complete(result, reason="already_complete"):
    assert (result.ok, result.stage, result.reason) == (True, "complete", reason)
    assert bool(result) is True


REPEATED = {"role": "user", "content": "Same text, distinct occurrence.  "}


def test_previously_ingested_timestamp_free_occurrences_report_complete(writer):
    engine, db = writer
    history = [dict(REPEATED), dict(REPEATED)]
    engine._ingest_messages(history[:1])
    engine._ingest_messages(history)
    before, originals, lifecycle, nodes = _snapshot(db)
    _verify_originals(originals, history)
    assert lifecycle == [(CONVERSATION, SESSION, None, None)]
    assert not nodes

    result = engine.on_session_end(SESSION, history)
    retry = engine.on_session_end(SESSION, history)
    after, after_originals, lifecycle, after_nodes = _snapshot(db)
    assert (after, after_originals, after_nodes) == (before, originals, nodes)
    _check_finalized(lifecycle)
    _assert_complete(result)
    _assert_complete(retry)


def test_repeat_close_of_timestamp_free_save_reports_complete(writer):
    engine, db = writer
    history = [dict(REPEATED)]
    first = engine.on_session_end(SESSION, history)
    before, originals, lifecycle, nodes = _snapshot(db)
    _verify_originals(originals, history)
    _check_finalized(lifecycle)
    _assert_complete(first, "committed")

    retry = engine.on_session_end(SESSION, history)
    after, after_originals, lifecycle, after_nodes = _snapshot(db)
    # Finalization may refresh its timestamp on an idempotent retry.
    assert (after, after_originals, after_nodes) == (before, originals, nodes)
    _check_finalized(lifecycle)
    _assert_complete(retry)


def _compacted(engine, db):
    inputs = [
        {"role": "assistant" if i % 2 else "user", "content": f"Synthetic turn {i}. " * 16,
         "timestamp": 1700000040.0 + i}
        for i in range(8)
    ]
    engine._ingest_messages(inputs)
    original_rows, originals, _, _ = _snapshot(db)
    _verify_originals(originals, inputs)
    active = engine.compress(inputs, current_tokens=100_000, force=True)
    assert engine._last_compression_status == "compacted", engine._last_compression_noop_reason
    assert len(active) < len(inputs) and any(SUMMARY in msg["content"] for msg in active)
    assert [msg["content"] for msg in active[-2:]] == [msg["content"] for msg in inputs[-2:]]
    rows, _, lifecycle, nodes = _snapshot(db)
    assert rows == original_rows
    assert lifecycle == [(CONVERSATION, SESSION, None, None)]
    [(node_id, session, source_type, source_ids, summary)] = nodes
    assert (session, source_type, summary) == (SESSION, "messages", SUMMARY)
    assert json.loads(source_ids) == [row[0] for row in originals[:-2]]
    return active, rows, originals, nodes


def test_real_compacted_context_reports_complete_for_durable_lineage(writer):
    engine, db = writer
    active, before, originals, nodes = _compacted(engine, db)

    result = engine.on_session_end(SESSION, active)
    after, after_originals, lifecycle, after_nodes = _snapshot(db)
    assert (after, after_originals, after_nodes) == (before, originals, nodes)
    _check_finalized(lifecycle)
    _assert_complete(result)


def test_new_equal_text_occurrence_after_old_timestamp_free_prefix_is_saved(writer):
    engine, db = writer
    history = [dict(REPEATED), dict(REPEATED)]
    engine._ingest_messages(history[:1])
    before, _, _, _ = _snapshot(db)

    result = engine.on_session_end(SESSION, history)
    after, originals, lifecycle, _ = _snapshot(db)
    assert after[:1] == before
    _verify_originals(originals, history)
    _check_finalized(lifecycle)
    _assert_complete(result, "committed")


@pytest.mark.parametrize("change", ["different-object", "same-object-two-positions", "mutated-input", "altered-row", "missing-row", "wrong-conversation"])
def test_timestamp_free_proof_refuses_ambiguous_or_changed_occurrences(writer, change):
    engine, db = writer
    history = [dict(REPEATED), dict(REPEATED)]
    engine._ingest_messages(history)
    _, originals, _, _ = _snapshot(db)
    _verify_originals(originals, history)
    second_id = originals[1][0]
    if change == "different-object":
        history[1] = dict(history[1])
    elif change == "same-object-two-positions":
        history[1] = history[0]
    elif change == "mutated-input":
        history[1]["content"] += "changed"
    else:
        sql = {
            "altered-row": "UPDATE messages SET content = 'changed' WHERE store_id = ?",
            "missing-row": "DELETE FROM messages WHERE store_id = ?",
            "wrong-conversation": "UPDATE messages SET conversation_id = 'other' WHERE store_id = ?",
        }[change]
        with closing(sqlite3.connect(db)) as editor, editor:
            editor.execute(sql, (second_id,))
    before, _, _, _ = _snapshot(db)

    result = engine.on_session_end(SESSION, history)
    after, _, lifecycle, _ = _snapshot(db)
    assert after == before
    _check_finalized(lifecycle)
    assert (result.ok, result.stage, result.reason) == (False, "raw", "not_verified")


def test_timestamp_free_proof_refuses_wrong_physical_session(writer):
    engine, db = writer
    history = [dict(REPEATED)]
    engine._ingest_messages(history)
    before, originals, _, _ = _snapshot(db)
    _verify_originals(originals, history)

    result = engine.on_session_end("other-physical", history)
    after, _, _, _ = _snapshot(db)
    assert after == before
    assert (result.ok, result.stage, result.reason) == (False, "binding", "not_current")


@pytest.mark.parametrize("change", ["copied-summary", "changed-tail", "cleared-summary-marker", "forged-tail-marker", "changed-summary", "wrong-edge", "missing-leaf", "missing-leaf-source", "altered-leaf-source", "missing-tail-row"])
def test_compacted_proof_refuses_changed_sources_or_active_context(writer, change):
    engine, db = writer
    active, _, originals, nodes = _compacted(engine, db)
    if change == "copied-summary":
        active[0] = dict(active[0])
    elif change == "changed-tail":
        active[-1]["content"] += "changed"
    elif change == "cleared-summary-marker":
        active[0]["_compressed_summary"] = False
    elif change == "forged-tail-marker":
        active[-2]["_compressed_summary"] = True
    else:
        sql, target = {
            "changed-summary": ("UPDATE summary_nodes SET summary = 'changed' WHERE node_id = ?", nodes[0][0]),
            "wrong-edge": ("UPDATE summary_nodes SET source_ids = '[]' WHERE node_id = ?", nodes[0][0]),
            "missing-leaf": ("DELETE FROM summary_nodes WHERE node_id = ?", nodes[0][0]),
            "missing-leaf-source": ("DELETE FROM messages WHERE store_id = ?", originals[0][0]),
            "altered-leaf-source": ("UPDATE messages SET content = 'changed' WHERE store_id = ?", originals[0][0]),
            "missing-tail-row": ("DELETE FROM messages WHERE store_id = ?", originals[-1][0]),
        }[change]
        with closing(sqlite3.connect(db)) as editor, editor:
            editor.execute(sql, (target,))
    before, _, _, before_nodes = _snapshot(db)

    result = engine.on_session_end(SESSION, active)
    after, _, lifecycle, after_nodes = _snapshot(db)
    assert (after, after_nodes) == (before, before_nodes)
    _check_finalized(lifecycle)
    assert (result.ok, result.stage, result.reason) == (False, "raw", "not_verified")


@pytest.mark.parametrize("replace_prefix", [False, True], ids=["same-prefix", "replaced-prefix"])
def test_timestamped_history_beyond_live_evidence_bound(writer, replace_prefix):
    engine, db = writer
    history = [
        {"role": "user", "content": f"Timestamped occurrence {i}", "timestamp": 1700000000.0 + i}
        for i in range(513)
    ]
    engine._ingest_messages(history[:1])
    engine._ingest_messages(history)
    before, originals, _, nodes = _snapshot(db)
    _verify_originals(originals, history)
    if replace_prefix:
        history[0] = dict(history[0])  # Timestamp parity cannot override known occurrence evidence.

    result = engine.on_session_end(SESSION, history)
    after, after_originals, lifecycle, after_nodes = _snapshot(db)
    assert (after, after_originals, after_nodes) == (before, originals, nodes)
    _check_finalized(lifecycle)
    if replace_prefix:
        assert (result.ok, result.stage, result.reason) == (False, "raw", "not_verified")
    else:
        _assert_complete(result)


def test_review_noop_returned_history(writer):
    engine, db = writer
    history = [{'role': 'user', 'content': 'short ordinary message', 'timestamp': 1700000000.5}]
    engine._ingest_messages(history)
    before, originals, lifecycle, nodes = _snapshot(db)
    _verify_originals(originals, history)
    active = engine.compress(history, current_tokens=3)
    assert engine._last_compression_status == 'noop'
    assert active == history and active[0] is not history[0]
    result = engine.on_session_end(SESSION, active)
    after, after_originals, lifecycle, after_nodes = _snapshot(db)
    assert (after, after_originals, after_nodes) == (before, originals, nodes)
    _check_finalized(lifecycle)
    _assert_complete(result)


def test_noop_foreign_equal_inputs_do_not_gain_save_provenance(writer):
    engine, db = writer
    text = {'role': 'user', 'content': 'Same text and timestamp, two distinct occurrences.',
            'timestamp': 1700000000.5}
    history = [dict(text), dict(text)]
    engine._ingest_messages(history)
    before, originals, lifecycle, nodes = _snapshot(db)
    _verify_originals(originals, history)
    assert lifecycle == [(CONVERSATION, SESSION, None, None)] and not nodes

    foreign = [dict(msg) for msg in history]
    active = engine.compress(foreign, current_tokens=3)
    assert engine._last_compression_status == 'noop'
    assert active == foreign == history
    assert len({id(msg) for msg in [*history, *foreign, *active]}) == 6
    result = engine.on_session_end(SESSION, active)
    after, after_originals, lifecycle, after_nodes = _snapshot(db)
    assert (after, after_originals, after_nodes) == (before, originals, nodes)
    _check_finalized(lifecycle)
    assert (result.ok, result.stage, result.reason) == (False, 'raw', 'not_verified')


@pytest.mark.parametrize('foreign', [False, True], ids=['owned','foreign'])
def test_noop_witnessed_prefix_with_timestamped_assistant(writer, foreign):
    engine, db = writer
    history = [
        {'role': 'user', 'content': 'first ordinary turn', 'timestamp': 1700000000.5},
        {'role': 'assistant', 'content': 'ordinary reply', 'timestamp': 1700000001.5, 'tool_calls': []},
    ]
    engine._ingest_messages(history[:1])
    engine._ingest_messages(history)
    before, originals, _, nodes = _snapshot(db)
    _verify_originals(originals, history)
    assert not nodes
    supplied = [dict(history[0]), history[1]] if foreign else history
    active = engine.compress(supplied, current_tokens=8)
    assert engine._last_compression_status == 'noop'
    assert active[0] == history[0] and active[0] is not supplied[0]
    result = engine.on_session_end(SESSION, active)
    after, after_originals, lifecycle, after_nodes = _snapshot(db)
    assert (after, after_originals, after_nodes) == (before, originals, nodes)
    _check_finalized(lifecycle)
    if foreign:
        assert (result.ok, result.stage, result.reason) == (False, 'raw', 'not_verified')
    else:
        _assert_complete(result)


@pytest.mark.parametrize("suffix", ["intact", "changed-row", "missing-row", "wrong-timestamp"])
def test_noop_mixed_raw_prefix_checks_committed_suffix(writer, suffix):
    engine, db = writer
    history = [
        {"role": "user", "content": "witness without a timestamp"},
        {"role": "assistant", "content": "witness with a timestamp", "timestamp": 1700000001.5},
        {"role": "user", "content": "suffix with host metadata", "timestamp": 1700000002.5,
         "message_uid": "synthetic-suffix"},
        {"role": "assistant", "content": "last suffix row", "timestamp": 1700000003.5},
    ]
    engine._ingest_messages(history[:2])
    engine._ingest_messages(history)
    _, originals, _, _ = _snapshot(db)
    _verify_originals(originals, history)

    active = engine.compress(history, current_tokens=20)
    assert engine._last_compression_status == "noop", engine._last_compression_noop_reason
    assert active == history and all(active[i] is not history[i] for i in (0, 1))
    if suffix == "wrong-timestamp":
        active[-1]["timestamp"] += 1
    elif suffix != "intact":
        sql = {
            "changed-row": "UPDATE messages SET content = 'wrong suffix' WHERE store_id = ?",
            "missing-row": "DELETE FROM messages WHERE store_id = ?",
        }[suffix]
        with closing(sqlite3.connect(db)) as editor, editor:
            editor.execute(sql, (originals[-1][0],))
    before, expected, _, nodes = _snapshot(db)
    assert not nodes

    result = engine.on_session_end(SESSION, active)
    after, after_originals, lifecycle, after_nodes = _snapshot(db)
    assert (after, after_originals, after_nodes) == (before, expected, nodes)
    _check_finalized(lifecycle)
    if suffix == "intact":
        _assert_complete(result)
    else:
        assert (result.ok, result.stage, result.reason) == (False, "raw", "not_verified")
