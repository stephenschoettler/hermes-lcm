"""Regression tests for the LCM re-ingest duplication bug.

A fresh context-engine instance bound to an existing session receives the
whole Hermes transcript on its first ``ingest()``.  When the incoming replay
does not align exactly with the stored tail (whitespace differences, an earlier
partial replay already in the store, reordered parallel tool results, gateway
notification turns at different positions), the old code fell through to
"persisted ambiguous delta" with ``cursor=0`` and wrote the entire transcript
again.

The fixture is synthetic and scrubbed; it keeps only those structural features.
"""

import json
import sqlite3
from pathlib import Path

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine


FIXTURE_PATH = Path(__file__).parent / "fixtures" / "reingest_duplication.json"
SESSION_ID = "reingest-duplication-session"


def _fixture() -> dict:
    return json.loads(FIXTURE_PATH.read_text(encoding="utf-8"))


def _copy(messages: list[dict]) -> list[dict]:
    return json.loads(json.dumps(messages))


def _config(tmp_path: Path) -> LCMConfig:
    return LCMConfig(
        database_path=str(tmp_path / "lcm.db"),
        large_output_externalization_path=str(tmp_path / "externalized"),
    )


def _start(engine: LCMEngine) -> LCMEngine:
    engine.on_session_start(
        SESSION_ID,
        platform="cli",
        conversation_id="reingest-duplication-conversation",
        context_length=200_000,
    )
    return engine


def _close(engine: LCMEngine) -> None:
    engine._store.close()
    engine._dag.close()
    engine._lifecycle.close()


def _seed(tmp_path: Path, messages: list[dict]) -> int:
    """Seed a durable session through the real ingest path, then restart."""
    engine = _start(LCMEngine(config=_config(tmp_path), hermes_home=str(tmp_path / "home")))
    try:
        engine._ingest_messages(_copy(messages))
        return engine._store.get_session_count(SESSION_ID)
    finally:
        _close(engine)


def _replay_engine(tmp_path: Path) -> LCMEngine:
    """A fresh instance on an existing session (gateway restart / cache eviction)."""
    return _start(LCMEngine(config=_config(tmp_path), hermes_home=str(tmp_path / "home")))


def _rows(engine: LCMEngine) -> list[dict]:
    return engine._store.get_session_messages(SESSION_ID, limit=10_000)


def _contents(engine: LCMEngine, role: str | None = None) -> list[str]:
    return [
        row["content"]
        for row in _rows(engine)
        if role is None or row["role"] == role
    ]


def _stored_with_earlier_replay() -> list[dict]:
    data = _fixture()
    return _copy(data["stored"]) + _copy(data["stored_duplicate"])


def _reconciliation(engine: LCMEngine) -> dict:
    return engine.get_status()["ingest_reconciliation"]


# -- a. full reproduction ----------------------------------------------------


def test_full_replay_after_restart_persists_no_duplicate_rows(tmp_path):
    data = _fixture()
    stored = _copy(data["stored"]) + _copy(data["stored_duplicate"])
    seeded = _seed(tmp_path, stored)

    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages(_copy(data["replay"]))

        assert _reconciliation(engine)["reason"] == "persisted multiset delta"
        reconciliation = _reconciliation(engine)
        assert reconciliation["incoming"] == len(data["replay"])
        assert reconciliation["already_stored"] == len(data["replay"])
        assert reconciliation["persisted"] == 0
        assert engine._store.get_session_count(SESSION_ID) == seeded
        assert engine._ingest_cursor == len(data["replay"])
    finally:
        _close(engine)


# -- b. whitespace-only differences ------------------------------------------


def test_whitespace_only_replay_difference_persists_nothing(tmp_path):
    data = _fixture()
    stored = _copy(data["stored"]) + _copy(data["stored_duplicate"])
    seeded = _seed(tmp_path, stored)

    replay = _copy(data["stored"])
    replay[11]["content"] = "ok"  # stored row is "ok " (live trailing space)

    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages(replay)

        assert _reconciliation(engine)["reason"] == "persisted multiset delta"
        assert _reconciliation(engine)["persisted"] == 0
        assert engine._store.get_session_count(SESSION_ID) == seeded
    finally:
        _close(engine)


# -- c. reordered parallel tool results -------------------------------------


def test_reordered_parallel_tool_results_persist_nothing(tmp_path):
    data = _fixture()
    stored = _copy(data["stored"]) + _copy(data["stored_duplicate"])
    seeded = _seed(tmp_path, stored)

    replay = _copy(data["stored"])
    beta = next(i for i, row in enumerate(replay) if row.get("tool_call_id") == "call_beta")
    gamma = next(i for i, row in enumerate(replay) if row.get("tool_call_id") == "call_gamma")
    replay[beta], replay[gamma] = replay[gamma], replay[beta]

    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages(replay)

        assert _reconciliation(engine)["reason"] == "persisted multiset delta"
        assert _reconciliation(engine)["persisted"] == 0
        assert engine._store.get_session_count(SESSION_ID) == seeded
    finally:
        _close(engine)


# -- d. stored history already contains an earlier partial replay ------------


def test_earlier_duplicate_replay_in_store_does_not_grow(tmp_path):
    data = _fixture()
    stored = _copy(data["stored"]) + _copy(data["stored_duplicate"])
    seeded = _seed(tmp_path, stored)

    for _ in range(2):
        engine = _replay_engine(tmp_path)
        try:
            engine._ingest_messages(_copy(data["replay"]))
            assert _reconciliation(engine)["reason"] == "persisted multiset delta"
            assert _reconciliation(engine)["persisted"] == 0
            assert engine._store.get_session_count(SESSION_ID) == seeded
        finally:
            _close(engine)


# -- e. genuinely new tail --------------------------------------------------


def test_replay_plus_three_new_messages_persists_exactly_three(tmp_path):
    data = _fixture()
    stored = _copy(data["stored"]) + _copy(data["stored_duplicate"])
    seeded = _seed(tmp_path, stored)

    new_messages = [
        {"role": "user", "content": "new tail question"},
        {"role": "assistant", "content": "new tail answer"},
        {"role": "user", "content": "new tail follow-up"},
    ]
    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages(_copy(data["replay"]) + _copy(new_messages))

        reconciliation = _reconciliation(engine)
        assert reconciliation["reason"] == "persisted multiset delta"
        assert reconciliation["persisted"] == len(new_messages)
        assert reconciliation["already_stored"] == len(data["replay"])
        assert engine._store.get_session_count(SESSION_ID) == seeded + len(new_messages)
        assert _contents(engine)[-len(new_messages):] == [m["content"] for m in new_messages]
        assert _contents(engine).count("new tail question") == 1
        assert _contents(engine).count("new tail answer") == 1
        assert _contents(engine).count("new tail follow-up") == 1
        assert engine._ingest_cursor == len(data["replay"]) + len(new_messages)
    finally:
        _close(engine)


# -- f. legitimate repeats --------------------------------------------------


def test_repeated_short_user_message_is_still_stored_twice(tmp_path):
    data = _fixture()
    stored = _copy(data["stored"]) + _copy(data["stored_duplicate"])
    seeded = _seed(tmp_path, stored)
    probe = _replay_engine(tmp_path)
    try:
        assert [c.strip() for c in _contents(probe, role="user")].count("ok") == 1
    finally:
        _close(probe)

    replay = _copy(data["replay"]) + [
        {"role": "assistant", "content": "second confirmation reply"},
        {"role": "user", "content": "ok"},
    ]

    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages(replay)

        reconciliation = _reconciliation(engine)
        assert reconciliation["reason"] == "persisted multiset delta"
        assert reconciliation["persisted"] == 2
        assert engine._store.get_session_count(SESSION_ID) == seeded + 2
        assert [c.strip() for c in _contents(engine, role="user")].count("ok") == 2
        assert _contents(engine).count("second confirmation reply") == 1
    finally:
        _close(engine)


# -- g. idempotence ---------------------------------------------------------


def test_same_replay_ingested_twice_persists_nothing_the_second_time(tmp_path):
    data = _fixture()
    stored = _copy(data["stored"]) + _copy(data["stored_duplicate"])
    seeded = _seed(tmp_path, stored)

    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages(_copy(data["replay"]))
        assert engine._store.get_session_count(SESSION_ID) == seeded

        engine._ingest_messages(_copy(data["replay"]))
        assert engine._store.get_session_count(SESSION_ID) == seeded
    finally:
        _close(engine)

    # A second brand-new instance must reach the same conclusion.
    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages(_copy(data["replay"]))
        assert _reconciliation(engine)["persisted"] == 0
        assert engine._store.get_session_count(SESSION_ID) == seeded
    finally:
        _close(engine)


# -- h. compacted session: summary scaffold prefix + durable fresh tail ------


def _summary_scaffold() -> dict:
    return {
        "role": "user",
        "content": (
            "[Recent Summary (d0, node 7)]\n# Session summary: synthetic\n"
            "[Expand for details: lcm_expand(node_id=7)]"
        ),
    }


def test_scaffold_prefix_replay_of_durable_tail_persists_nothing(tmp_path):
    data = _fixture()
    seeded = _seed(tmp_path, _stored_with_earlier_replay())

    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages([_summary_scaffold()] + _copy(data["replay"]))

        reconciliation = _reconciliation(engine)
        assert reconciliation["reason"] == "skipped scaffold-only prefix; persisted multiset delta"
        assert reconciliation["persisted"] == 0
        assert engine._store.get_session_count(SESSION_ID) == seeded
    finally:
        _close(engine)


def test_scaffold_prefix_replay_plus_new_messages_persists_only_new(tmp_path):
    data = _fixture()
    seeded = _seed(tmp_path, _stored_with_earlier_replay())
    new = [
        {"role": "user", "content": "scaffold new question"},
        {"role": "assistant", "content": "scaffold new answer"},
    ]

    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages([_summary_scaffold()] + _copy(data["replay"]) + _copy(new))

        assert _reconciliation(engine)["persisted"] == 2
        assert engine._store.get_session_count(SESSION_ID) == seeded + 2
        assert _contents(engine)[-2:] == ["scaffold new question", "scaffold new answer"]
        assert not any("Recent Summary" in (c or "") for c in _contents(engine))
    finally:
        _close(engine)


# -- i. maintainer case 1: short replay after a scaffold-only prefix ---------


def test_short_replay_after_scaffold_prefix_persists_only_the_new_rows(tmp_path):
    """After the scaffold prefix is skipped, only three messages remain.

    They are the old assistant reply (already durable, replayed with its own
    host observation time) plus a new user message and a new assistant reply.
    Exactly those two new rows may be inserted; the replayed reply must not be
    stored a second time.
    """
    base = 1_700_200_000.0
    stored = [
        {"role": "user", "content": "older question", "timestamp": base + 1},
        {"role": "assistant", "content": "older answer", "timestamp": base + 2},
        {"role": "user", "content": "middle question", "timestamp": base + 3},
        {"role": "assistant", "content": "middle answer", "timestamp": base + 4},
        {"role": "user", "content": "latest question", "timestamp": base + 5},
        {"role": "assistant", "content": "the stored old reply", "timestamp": base + 6},
    ]
    seeded = _seed(tmp_path, stored)
    assert seeded == len(stored)

    replay_tail_plus_new = [
        {"role": "assistant", "content": "the stored old reply", "timestamp": base + 6},
        {"role": "user", "content": "brand new question", "timestamp": base + 7},
        {"role": "assistant", "content": "brand new answer", "timestamp": base + 8},
    ]

    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages([_summary_scaffold()] + _copy(replay_tail_plus_new))

        reconciliation = _reconciliation(engine)
        assert reconciliation["reason"] == (
            "skipped scaffold-only prefix; persisted multiset delta"
        )
        assert reconciliation["already_stored"] == 1
        assert reconciliation["persisted"] == 2
        assert engine._store.get_session_count(SESSION_ID) == seeded + 2
        assert _contents(engine)[-2:] == ["brand new question", "brand new answer"]
        assert _contents(engine).count("the stored old reply") == 1
        assert engine._ingest_cursor == 1 + len(replay_tail_plus_new)
    finally:
        _close(engine)


# -- j. maintainer case 2: identical reply text in a separate new turn ------


def test_separate_new_turn_with_repeated_reply_text_is_stored_once(tmp_path):
    """A genuinely new assistant reply that repeats stored text is stored.

    The reply reuses the text of an earlier stored reply, but it is a different
    occurrence with its own host observation time.  Text alone would drop it as
    a duplicate of the stored copy; the new turn must be inserted exactly once.
    """
    base = 1_700_300_000.0
    stored = [
        {"role": "user", "content": "first question", "timestamp": base + 1},
        {"role": "assistant", "content": "acknowledged", "timestamp": base + 2},
        {"role": "user", "content": "second question", "timestamp": base + 3},
        {"role": "assistant", "content": "second answer", "timestamp": base + 4},
    ]
    seeded = _seed(tmp_path, stored)
    assert seeded == len(stored)

    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages([
            # Replayed durable tail, then the genuinely new turn.
            {"role": "user", "content": "second question", "timestamp": base + 3},
            {"role": "assistant", "content": "second answer", "timestamp": base + 4},
            {"role": "user", "content": "third question", "timestamp": base + 5},
            {"role": "assistant", "content": "acknowledged", "timestamp": base + 6},
        ])

        reconciliation = _reconciliation(engine)
        assert reconciliation["reason"] == "persisted multiset delta"
        assert reconciliation["already_stored"] == 2
        assert reconciliation["persisted"] == 2
        assert engine._store.get_session_count(SESSION_ID) == seeded + 2
        assert _contents(engine)[-2:] == ["third question", "acknowledged"]
        repeated = [row for row in _rows(engine) if row["content"] == "acknowledged"]
        assert [row["observed_at"] for row in repeated] == [base + 2, base + 6]
    finally:
        _close(engine)


# -- k. gateway-shutdown close then rebind: no receipt, so dedup still applies --


def _seed_and_finalize(tmp_path: Path, messages: list[dict]) -> int:
    """Store a transcript and finalize it with a plain (non-native) session end.

    A gateway shutdown calls ``on_session_end`` without an in-place compaction,
    so the #722 compaction close receipt is never written and the session has no
    closed-compaction marker.  The same message objects are used for both calls,
    exactly as the host hands them to the engine.
    """
    engine = _start(LCMEngine(config=_config(tmp_path), hermes_home=str(tmp_path / "home")))
    try:
        engine.ingest(messages)
        result = engine.on_session_end(SESSION_ID, messages)
        assert (result.ok, result.stage, result.reason) == (True, "complete", "already_complete")
        chat = "reingest-duplication-conversation"
        assert engine._store.read_metadata_json(f"closed_compaction_view_v1:{chat}") is None
        assert engine._store.read_metadata_json(f"closed_compaction_close_v1:{chat}") is None
        return engine._store.get_session_count(SESSION_ID)
    finally:
        _close(engine)


def test_restart_close_then_rebind_of_compacted_chat_persists_only_new_rows(tmp_path):
    """A gateway-shutdown close is not the native close the receipt contract owns.

    The session is finalized (``current_session_id == last_finalized_session_id``)
    but no compaction receipt and no closed-compaction marker exist, so the
    later rebind is a plain rebind: the replayed scaffold plus durable tail must
    still be deduplicated and exactly the two new rows stored.
    """
    base = 1_700_400_000.0
    stored = [
        {"role": "user", "content": "restart close question one", "timestamp": base + 1},
        {"role": "assistant", "content": "restart close answer one", "timestamp": base + 2},
        {"role": "user", "content": "restart close question two", "timestamp": base + 3},
        {"role": "assistant", "content": "restart close answer two", "timestamp": base + 4},
        {"role": "user", "content": "restart close question three", "timestamp": base + 5},
        {"role": "assistant", "content": "restart close answer three", "timestamp": base + 6},
        {"role": "user", "content": "restart close question four", "timestamp": base + 7},
        {"role": "assistant", "content": "restart close answer four", "timestamp": base + 8},
    ]
    seeded = _seed_and_finalize(tmp_path, stored)
    assert seeded == len(stored)

    # The host replays only the last part of its saved view: a durable tail,
    # not the whole stored session, so the cursor cannot be proven past the
    # scaffold and the remainder must be deduplicated by the multiset path.
    durable_tail = stored[2:6]
    new = [
        {"role": "user", "content": "restart close new question", "timestamp": base + 9},
        {"role": "assistant", "content": "restart close new answer", "timestamp": base + 10},
    ]

    engine = _replay_engine(tmp_path)
    try:
        state = engine._lifecycle.get_by_conversation("reingest-duplication-conversation")
        assert (state.current_session_id, state.last_finalized_session_id) == (
            SESSION_ID,
            SESSION_ID,
        )
        engine._ingest_messages([_summary_scaffold()] + _copy(durable_tail) + _copy(new))

        reconciliation = _reconciliation(engine)
        assert reconciliation["reason"] == (
            "skipped scaffold-only prefix; persisted multiset delta"
        )
        assert reconciliation["already_stored"] == len(durable_tail)
        assert reconciliation["persisted"] == len(new)
        assert engine._store.get_session_count(SESSION_ID) == seeded + len(new)
        assert _contents(engine)[-2:] == [
            "restart close new question",
            "restart close new answer",
        ]
        assert _contents(engine).count("restart close answer four") == 1
        assert _contents(engine).count("restart close answer two") == 1
        assert engine._ingest_cursor == 1 + len(durable_tail) + len(new)
    finally:
        _close(engine)


# -- l. mixed timed/untimed rows: pass order over the whole batch -------------


def test_untimed_replay_never_steals_a_slot_a_timed_replay_matches(tmp_path):
    """An untimed incoming row must not consume a stored copy a timed row claims.

    The batch replays the timed ``"ok"`` row and also carries a genuinely new
    untimed ``"ok"``.  The timed occurrence matches the stored timed copy, so
    the untimed one must be stored instead of stealing that slot (which would
    both drop the new row and still insert a duplicate at the same host time).
    """
    import time

    base = time.time()
    stored = [
        {"role": "user", "content": "ok", "timestamp": base + 1},
        {"role": "assistant", "content": "a1", "timestamp": base + 2},
        {"role": "user", "content": "q2", "timestamp": base + 3},
        {"role": "assistant", "content": "a2", "timestamp": base + 4},
    ]
    seeded = _seed(tmp_path, stored)
    assert seeded == len(stored)

    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages([
            {"role": "user", "content": "ok"},
            {"role": "assistant", "content": "a1", "timestamp": base + 2},
            {"role": "user", "content": "ok", "timestamp": base + 1},
            {"role": "assistant", "content": "a2", "timestamp": base + 4},
        ])

        reconciliation = _reconciliation(engine)
        assert reconciliation["reason"] == "persisted multiset delta"
        assert reconciliation["already_stored"] == 3
        assert reconciliation["persisted"] == 1
        assert engine._store.get_session_count(SESSION_ID) == seeded + 1
        ok_rows = [row for row in _rows(engine) if row["content"] == "ok"]
        assert [row["observed_at"] for row in ok_rows] == [base + 1, None]
    finally:
        _close(engine)


def test_timed_new_occurrence_does_not_consume_old_untimed_stored_copy(tmp_path):
    """A timed new occurrence may not consume a legacy untimed stored row.

    The old untimed ``"ok"`` was written long before the incoming occurrence,
    so it cannot be that occurrence; the timed row must be stored.
    """
    import time

    base = time.time()
    stored = [
        {"role": "user", "content": "ok"},
        {"role": "assistant", "content": "a1"},
        {"role": "user", "content": "q2", "timestamp": base + 1},
        {"role": "assistant", "content": "a2", "timestamp": base + 2},
    ]
    seeded = _seed(tmp_path, stored)
    assert seeded == len(stored)

    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages([
            _summary_scaffold(),
            {"role": "user", "content": "q2", "timestamp": base + 1},
            {"role": "assistant", "content": "a2", "timestamp": base + 2},
            {"role": "user", "content": "ok", "timestamp": base + 100},
            {"role": "assistant", "content": "a3", "timestamp": base + 101},
        ])

        reconciliation = _reconciliation(engine)
        assert reconciliation["reason"] == (
            "skipped scaffold-only prefix; persisted multiset delta"
        )
        assert reconciliation["already_stored"] == 2
        assert reconciliation["persisted"] == 2
        assert engine._store.get_session_count(SESSION_ID) == seeded + 2
        assert _contents(engine).count("ok") == 2
        assert _contents(engine)[-2:] == ["ok", "a3"]
        ok_rows = [row for row in _rows(engine) if row["content"] == "ok"]
        assert ok_rows[-1]["observed_at"] == base + 100
    finally:
        _close(engine)


def test_untimed_replay_of_timed_row_stays_count_matched(tmp_path):
    """Companion: an untimed replay of a timed row is still count-matched.

    Production replays commonly drop the host time of a replayed row whose
    original carried one (211 text and 1,747 tool copies in the largest real
    session), so pass 3 deliberately keeps the count-based match when no timed
    incoming row claims that stored copy.  This documents the retained
    boundary; it is not a behaviour change.
    """
    import time

    base = time.time()
    stored = [
        {"role": "user", "content": "ok", "timestamp": base + 1},
        {"role": "assistant", "content": "a1", "timestamp": base + 2},
        {"role": "user", "content": "q2", "timestamp": base + 3},
        {"role": "assistant", "content": "a2", "timestamp": base + 4},
    ]
    seeded = _seed(tmp_path, stored)

    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages([
            _summary_scaffold(),
            {"role": "user", "content": "q2", "timestamp": base + 3},
            {"role": "assistant", "content": "a2", "timestamp": base + 4},
            {"role": "user", "content": "ok"},
            {"role": "assistant", "content": "a3", "timestamp": base + 5},
        ])

        reconciliation = _reconciliation(engine)
        assert reconciliation["reason"] == (
            "skipped scaffold-only prefix; persisted multiset delta"
        )
        assert reconciliation["already_stored"] == 3
        assert reconciliation["persisted"] == 1
        assert engine._store.get_session_count(SESSION_ID) == seeded + 1
        assert _contents(engine).count("ok") == 1
    finally:
        _close(engine)


# -- m. provider ids name occurrences, not rows -------------------------------


def _timed_dialogue(base, count):
    return [
        {
            "role": "user" if index % 2 == 0 else "assistant",
            "content": f"dialogue row {index}",
            "timestamp": base + index,
        }
        for index in range(count)
    ]


def test_same_batch_tool_retry_with_reused_id_stores_both_attempts(tmp_path):
    """Two tool results in one batch may reuse a provider id (a retry).

    The second attempt is a new occurrence with its own host time; it must be
    stored instead of being suppressed by the first attempt's id.
    """
    import time

    base = time.time()
    stored = _timed_dialogue(base, 6) + [
        {"role": "user", "content": "stored extra tail", "timestamp": base + 6},
    ]
    seeded = _seed(tmp_path, stored)
    replay = _timed_dialogue(base, 6)
    attempts = [
        {"role": "tool", "tool_call_id": "call_retry", "content": "attempt 1 fail", "timestamp": base + 10},
        {"role": "tool", "tool_call_id": "call_retry", "content": "attempt 2 ok", "timestamp": base + 11},
    ]

    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages(_copy(replay) + _copy(attempts))

        reconciliation = _reconciliation(engine)
        assert reconciliation["reason"] == "persisted multiset delta"
        assert reconciliation["already_stored"] == len(replay)
        assert reconciliation["persisted"] == 2
        assert engine._store.get_session_count(SESSION_ID) == seeded + 2
        assert _contents(engine).count("attempt 1 fail") == 1
        assert _contents(engine).count("attempt 2 ok") == 1
    finally:
        _close(engine)


def test_post_scaffold_retry_remainder_stores_the_retried_result(tmp_path):
    """A 2-message post-scaffold remainder containing a retried tool id.

    The first result replays the stored one; the second is the retry and must
    be stored, not collapsed into the same provider id.
    """
    stored = [
        {"role": "user", "content": "retry question"},
        {"role": "assistant", "content": "retry call"},
        {"role": "tool", "tool_call_id": "call_one", "content": "first attempt error"},
    ]
    seeded = _seed(tmp_path, stored)

    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages([
            _summary_scaffold(),
            {"role": "tool", "tool_call_id": "call_one", "content": "first attempt error"},
            {"role": "tool", "tool_call_id": "call_one", "content": "retry attempt success"},
        ])

        reconciliation = _reconciliation(engine)
        assert reconciliation["reason"] == (
            "skipped scaffold-only prefix; persisted multiset delta"
        )
        assert reconciliation["already_stored"] == 1
        assert reconciliation["persisted"] == 1
        assert engine._store.get_session_count(SESSION_ID) == seeded + 1
        assert _contents(engine).count("first attempt error") == 1
        assert _contents(engine).count("retry attempt success") == 1
    finally:
        _close(engine)


def test_cross_restart_reused_id_with_new_host_time_is_stored(tmp_path):
    """A reused provider id on a later restart is a new occurrence.

    Both the assistant tool-call turn and its tool result carry the same ids as
    stored rows but a different host time and different content.  They must be
    stored instead of matched by id alone.
    """
    import time

    base = time.time()
    stored = [
        {"role": "user", "content": "q1", "timestamp": base + 1},
        {"role": "assistant", "content": "calling", "timestamp": base + 2,
         "tool_calls": [{"id": "call_0", "type": "function"}]},
        {"role": "tool", "tool_call_id": "call_0", "content": "old result", "timestamp": base + 3},
        {"role": "assistant", "content": "a1", "timestamp": base + 4},
        {"role": "user", "content": "stored extra tail", "timestamp": base + 5},
    ]
    seeded = _seed(tmp_path, stored)

    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages([
            {"role": "user", "content": "q2", "timestamp": base + 101},
            {"role": "assistant", "content": "calling", "timestamp": base + 102,
             "tool_calls": [{"id": "call_0", "type": "function"}]},
            {"role": "tool", "tool_call_id": "call_0", "content": "brand new result",
             "timestamp": base + 103},
            {"role": "assistant", "content": "a2", "timestamp": base + 104},
        ])

        reconciliation = _reconciliation(engine)
        assert reconciliation["reason"] == "persisted multiset delta"
        assert reconciliation["persisted"] == 4
        assert engine._store.get_session_count(SESSION_ID) == seeded + 4
        assert _contents(engine).count("brand new result") == 1
        assert _contents(engine).count("calling") == 2
    finally:
        _close(engine)


def test_assistant_turn_with_new_sibling_call_id_is_stored(tmp_path):
    """An assistant turn matches only when ALL its call ids are accounted for.

    One id is stored, the sibling id is brand new, so the whole turn is a new
    occurrence and must be stored.
    """
    import time

    base = time.time()
    stored = [
        {"role": "user", "content": "q1", "timestamp": base + 1},
        {"role": "assistant", "content": "one", "timestamp": base + 2,
         "tool_calls": [{"id": "call_0", "type": "function"}]},
        {"role": "tool", "tool_call_id": "call_0", "content": "r0", "timestamp": base + 3},
        {"role": "user", "content": "q2", "timestamp": base + 4},
    ]
    seeded = _seed(tmp_path, stored)

    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages([
            {"role": "user", "content": "q1", "timestamp": base + 1},
            {"role": "assistant", "content": "calling two", "timestamp": base + 2,
             "tool_calls": [
                 {"id": "call_0", "type": "function"},
                 {"id": "call_brand_new", "type": "function"},
             ]},
            {"role": "tool", "tool_call_id": "call_0", "content": "r0", "timestamp": base + 3},
            {"role": "user", "content": "q2", "timestamp": base + 4},
        ])

        reconciliation = _reconciliation(engine)
        assert reconciliation["reason"] == "persisted multiset delta"
        assert reconciliation["persisted"] == 1
        assert engine._store.get_session_count(SESSION_ID) == seeded + 1
        assert _contents(engine).count("calling two") == 1
    finally:
        _close(engine)


# -- n. scaffold-like rows outside the leading prefix are real rows -----------


def test_scaffold_looking_non_prefix_rows_are_matched_or_stored(tmp_path):
    """Only the leading contiguous context scaffolding is engine scaffolding.

    A brand-new tool result whose payload quotes a summary scaffold, and a new
    user message that starts with the preserved-objective prefix, are real
    messages: they must be stored, not skipped by the multiset scan.
    """
    import time

    base = time.time()
    stored = [
        {"role": "user", "content": "q1 ", "timestamp": base + 1},
        {"role": "assistant", "content": "a1", "timestamp": base + 2},
        {"role": "user", "content": "q2", "timestamp": base + 3},
        {"role": "assistant", "content": "a2", "timestamp": base + 4},
    ]
    seeded = _seed(tmp_path, stored)
    tool_content = (
        "file snippet:\n[Recent Summary (d0, node 7)]\n"
        "[Expand for details: lcm_expand(node_id=7)]"
    )
    user_content = (
        "[Current user objective preserved from compacted history] why did this show up?"
    )

    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages([
            {"role": "user", "content": "q1", "timestamp": base + 1},
            {"role": "assistant", "content": "a1", "timestamp": base + 2},
            {"role": "user", "content": "q2", "timestamp": base + 3},
            {"role": "assistant", "content": "a2", "timestamp": base + 4},
            {"role": "tool", "tool_call_id": "call_read", "content": tool_content,
             "timestamp": base + 5},
            {"role": "user", "content": user_content, "timestamp": base + 6},
        ])

        reconciliation = _reconciliation(engine)
        assert reconciliation["reason"] == "persisted multiset delta"
        assert reconciliation["already_stored"] == 4
        assert reconciliation["persisted"] == 2
        assert engine._store.get_session_count(SESSION_ID) == seeded + 2
        assert _contents(engine).count(tool_content) == 1
        assert _contents(engine).count(user_content) == 1
    finally:
        _close(engine)


# -- o. short scaffold remainder proved by stripped identity + host time ------


def test_short_remainder_with_stripped_whitespace_proves_replay(tmp_path):
    """The stored row differs only by outer whitespace, the host time matches.

    The replay of that row must be recognised as a replay (only the two new
    rows are inserted) instead of duplicating it because the raw identity
    comparison is whitespace-sensitive.
    """
    import time

    base = time.time()
    stored = [
        {"role": "user", "content": "older question", "timestamp": base + 1},
        {"role": "assistant", "content": "older answer", "timestamp": base + 2},
        {"role": "user", "content": "middle question", "timestamp": base + 3},
        {"role": "assistant", "content": "the stored old reply ", "timestamp": base + 4},
    ]
    seeded = _seed(tmp_path, stored)

    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages([
            _summary_scaffold(),
            {"role": "assistant", "content": "the stored old reply", "timestamp": base + 4},
            {"role": "user", "content": "brand new question", "timestamp": base + 5},
            {"role": "assistant", "content": "brand new answer", "timestamp": base + 6},
        ])

        reconciliation = _reconciliation(engine)
        assert reconciliation["reason"] == (
            "skipped scaffold-only prefix; persisted multiset delta"
        )
        assert reconciliation["already_stored"] == 1
        assert reconciliation["persisted"] == 2
        assert engine._store.get_session_count(SESSION_ID) == seeded + 2
        assert _contents(engine).count("the stored old reply ") == 1
        assert _contents(engine).count("the stored old reply") == 0
        assert _contents(engine)[-2:] == ["brand new question", "brand new answer"]
    finally:
        _close(engine)


# -- p. lifecycle read error on a scaffold head fails closed ------------------


def test_lifecycle_read_error_stores_the_unproven_tail_again(tmp_path, monkeypatch):
    """A lifecycle read error must not let multiset dedup suppress #722's tail.

    The session was closed and rebound (the shape the close-receipt contract
    owns; the native-close marker is written here directly because a real
    native close needs the host harness).  If the lifecycle read raises, the
    engine must treat the scaffold-headed batch as a closed-compaction reopen
    and store the unproven tail again.
    """
    import sqlite3
    import time

    base = time.time()
    stored = [
        {"role": "user", "content": "lifecycle read m0", "timestamp": base + 1},
        {"role": "assistant", "content": "lifecycle read m1", "timestamp": base + 2},
        {"role": "user", "content": "lifecycle read m2", "timestamp": base + 3},
        {"role": "assistant", "content": "lifecycle read m3", "timestamp": base + 4},
        {"role": "user", "content": "lifecycle read m4", "timestamp": base + 5},
        {"role": "assistant", "content": "lifecycle read m5", "timestamp": base + 6},
    ]
    seeded = _seed_and_finalize(tmp_path, stored)
    assert seeded == len(stored)

    engine = _replay_engine(tmp_path)
    try:
        chat = "reingest-duplication-conversation"
        state = engine._lifecycle.get_by_conversation(chat)
        assert state.last_finalized_at is not None
        engine._store.write_metadata_json(
            [f"closed_compaction_close_v1:{chat}"],
            json.dumps({"session": SESSION_ID, "closed_at": state.last_finalized_at}),
        )

        def raise_locked(_chat):
            raise sqlite3.OperationalError("database is locked")

        monkeypatch.setattr(engine._lifecycle, "get_by_conversation", raise_locked)

        engine._ingest_messages([_summary_scaffold()] + _copy(stored[2:]))

        # get_status() also reads the patched lifecycle accessor; read the
        # recorded reconciliation directly.
        reconciliation = engine._last_ingest_reconciliation
        assert reconciliation["reason"] == "skipped scaffold-only prefix"
        assert engine._store.get_session_count(SESSION_ID) == seeded + 4
        assert _contents(engine).count("lifecycle read m2") == 2
        assert _contents(engine).count("lifecycle read m5") == 2
    finally:
        _close(engine)


# -- q. a partial multiset skip is not a committed save -----------------------


def test_session_end_after_partial_multiset_skip_reports_not_verified(tmp_path):
    """on_session_end must not acknowledge rows the multiset path skipped.

    Four stored rows are matched as replay and only the new row is written.
    The close observer must require the omitted prefix to be verified; without
    host-timestamped proof it must report (False, "raw", "not_verified") instead
    of claiming the save committed.
    """
    stored = [
        {"role": "user", "content": f"close row {index} "}
        for index in range(4)
    ]
    seeded = _seed(tmp_path, stored)
    assert seeded == len(stored)
    incoming = [
        {"role": "user", "content": f"close row {index}"}
        for index in range(4)
    ] + [{"role": "user", "content": "brand new close row"}]

    engine = _replay_engine(tmp_path)
    try:
        result = engine.on_session_end(SESSION_ID, incoming)

        assert result.ok is False
        assert (result.stage, result.reason) == ("raw", "not_verified")
        assert engine._store.get_session_count(SESSION_ID) == seeded + 1
        assert _contents(engine).count("brand new close row") == 1
    finally:
        _close(engine)


# -- r. a failed write must leave the next ingest to reconcile again ----------


def test_locked_append_retry_reconciles_and_stores_only_the_new_row(tmp_path):
    """A transient write error must not turn the retry into a full replay.

    Reconciliation plans the persist set before the append.  When the append
    raises ``database is locked`` the plan must not be considered committed: the
    retry reconciles again and stores exactly the one genuinely new row.
    """
    import time

    base = time.time()
    stored = _timed_dialogue(base, 4) + [
        {"role": "user", "content": "stored extra tail", "timestamp": base + 4},
    ]
    seeded = _seed(tmp_path, stored)
    batch = _timed_dialogue(base, 4) + [
        {"role": "user", "content": "one new row", "timestamp": base + 10},
    ]

    engine = _replay_engine(tmp_path)
    try:
        original_append = engine._store._append_protected_batch
        calls = {"count": 0}

        def fail_once(*args, **kwargs):
            calls["count"] += 1
            if calls["count"] == 1:
                raise sqlite3.OperationalError("database is locked")
            return original_append(*args, **kwargs)

        engine._store._append_protected_batch = fail_once
        with pytest.raises(sqlite3.OperationalError):
            engine._ingest_messages(_copy(batch))

        engine._ingest_messages(_copy(batch))

        assert engine._store.get_session_count(SESSION_ID) == seeded + 1
        assert _contents(engine).count("one new row") == 1
        assert _contents(engine).count("dialogue row 0") == 1
    finally:
        _close(engine)


# -- s. reconciliation output is never parked on the engine -------------------


def test_exception_after_reconciliation_does_not_leak_persist_indices(tmp_path, monkeypatch):
    """An exception after reconciliation must not arm the next ingest.

    The multiset difference has chosen a non-prefix subset and the ingest then
    fails (here at its first debug log, after the cursor work).  The next ingest
    gets a longer batch; it must reconcile that batch normally (and store both
    new rows), not consume a stale index list from the interrupted call.
    """
    import hermes_lcm.engine as engine_module

    data = _fixture()
    seeded = _seed(tmp_path, _stored_with_earlier_replay())
    engine = _replay_engine(tmp_path)
    try:
        real_logger = engine_module.logger

        class FailOnceLogger:
            def __init__(self):
                self.raised = False

            def debug(self, message, *args, **kwargs):
                if not self.raised and str(message).startswith("Ingest: session="):
                    self.raised = True
                    raise RuntimeError("simulated failure after reconciliation")
                return real_logger.debug(message, *args, **kwargs)

            def __getattr__(self, name):
                return getattr(real_logger, name)

        first_batch = _copy(data["replay"]) + [
            {"role": "user", "content": "first new tail"},
        ]
        monkeypatch.setattr(engine_module, "logger", FailOnceLogger())
        with pytest.raises(RuntimeError):
            engine._ingest_messages(first_batch)

        second_batch = _copy(data["replay"]) + [
            {"role": "user", "content": "first new tail"},
            {"role": "user", "content": "second new tail"},
        ]
        engine._ingest_messages(second_batch)

        assert engine._store.get_session_count(SESSION_ID) == seeded + 2
        assert _contents(engine).count("first new tail") == 1
        assert _contents(engine).count("second new tail") == 1
    finally:
        _close(engine)


# -- t. short batches dedup only rows proved by host occurrence ---------------


def test_short_plain_rebind_dedups_only_host_time_proved_rows(tmp_path):
    """A 3-message plain rebind dedups the rows with matching host times.

    Two replayed rows differ only by outer whitespace but carry the same host
    times; only the genuinely new third row is stored.  Untimed short batches
    keep the legacy wholesale persist (companion below).
    """
    import time

    base = time.time()
    stored = [
        {"role": "user", "content": "hello ", "timestamp": base + 1},
        {"role": "assistant", "content": "hi", "timestamp": base + 2},
    ]
    seeded = _seed(tmp_path, stored)
    assert seeded == len(stored)

    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages([
            {"role": "user", "content": "hello", "timestamp": base + 1},
            {"role": "assistant", "content": "hi", "timestamp": base + 2},
            {"role": "user", "content": "follow up", "timestamp": base + 3},
        ])

        reconciliation = _reconciliation(engine)
        assert reconciliation["reason"] == "persisted proved short delta"
        assert reconciliation["already_stored"] == 2
        assert reconciliation["persisted"] == 1
        assert engine._store.get_session_count(SESSION_ID) == seeded + 1
        assert _contents(engine).count("follow up") == 1
        assert _contents(engine).count("hi") == 1
    finally:
        _close(engine)


def test_one_message_post_scaffold_remainder_with_matching_time_persists_nothing(tmp_path):
    """A 1-message post-scaffold remainder with an exact host-time match.

    The remainder replays a stored row with the same host time; it must not be
    stored again.
    """
    import time

    base = time.time()
    stored = [
        {"role": "user", "content": "hello ", "timestamp": base + 1},
        {"role": "assistant", "content": "only tail", "timestamp": base + 2},
    ]
    seeded = _seed(tmp_path, stored)
    assert seeded == len(stored)

    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages([
            _summary_scaffold(),
            {"role": "assistant", "content": "only tail", "timestamp": base + 2},
        ])

        reconciliation = _reconciliation(engine)
        assert reconciliation["reason"] == (
            "skipped scaffold-only prefix; skipped proved short replay"
        )
        assert reconciliation["already_stored"] == 1
        assert reconciliation["persisted"] == 0
        assert engine._store.get_session_count(SESSION_ID) == seeded
        assert _contents(engine).count("only tail") == 1
    finally:
        _close(engine)


def test_untimed_short_rebind_keeps_the_legacy_persist(tmp_path):
    """Companion: an all-untimed short batch is still persisted wholesale.

    Nothing distinguishes a replay from a genuine delta without host times, so
    the legacy path (and its duplicate) is deliberately retained.
    """
    stored = [
        {"role": "user", "content": "hello "},
        {"role": "assistant", "content": "hi"},
    ]
    seeded = _seed(tmp_path, stored)
    assert seeded == len(stored)

    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages([
            {"role": "user", "content": "hello"},
            {"role": "assistant", "content": "hi"},
            {"role": "user", "content": "follow up"},
        ])

        reconciliation = _reconciliation(engine)
        assert reconciliation["reason"] == "persisted ambiguous delta"
        assert engine._store.get_session_count(SESSION_ID) == seeded + 3
        assert _contents(engine).count("hello") == 1
        assert _contents(engine).count("follow up") == 1
    finally:
        _close(engine)


# -- u. whitespace-only tool ids are not provider ids -------------------------


def test_whitespace_only_tool_call_id_does_not_collapse_new_tool_rows(tmp_path):
    """A blank/whitespace ``tool_call_id`` is not a provider id.

    Two unrelated tool rows share a whitespace-only id; they must be matched by
    their text identity, not collapsed into one provider-id entry, so the
    genuinely new tool result is stored.
    """
    import time

    base = time.time()
    stored = _timed_dialogue(base, 6) + [
        {"role": "tool", "tool_call_id": "   ", "content": "blank output one",
         "timestamp": base + 6},
        {"role": "user", "content": "stored extra tail", "timestamp": base + 7},
    ]
    seeded = _seed(tmp_path, stored)
    assert seeded == len(stored)

    engine = _replay_engine(tmp_path)
    try:
        engine._ingest_messages(_timed_dialogue(base, 6) + [
            {"role": "tool", "tool_call_id": "   ", "content": "blank output one",
             "timestamp": base + 6},
            {"role": "tool", "tool_call_id": "   ", "content": "blank output two",
             "timestamp": base + 7},
        ])

        reconciliation = _reconciliation(engine)
        assert reconciliation["reason"] == "persisted multiset delta"
        assert reconciliation["already_stored"] == 7
        assert reconciliation["persisted"] == 1
        assert engine._store.get_session_count(SESSION_ID) == seeded + 1
        assert _contents(engine).count("blank output one") == 1
        assert _contents(engine).count("blank output two") == 1
    finally:
        _close(engine)
