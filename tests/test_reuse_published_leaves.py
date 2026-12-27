"""A compaction reuses the leaves that another engine already wrote for its messages.

Hermes compacts a nearly full chat in the background while the turn runs. The turn
keeps its own raw history, goes over the threshold and compacts too.
"""
import re

import pytest

import hermes_lcm.engine as engine_module
from hermes_lcm.config import LCMConfig
from hermes_lcm.dag import SummaryNode
from hermes_lcm.engine import LCMEngine
from hermes_lcm.escalation import _L3_TRUNCATION_MARKER
from hermes_lcm.tokens import count_messages_tokens

SESSION = "held-turn"


def turn(index, words=60):
    """One user message and one finished tool call."""
    return [
        {"role": "user", "content": f"ask-{index} " + "word " * words},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": f"call-{index}", "type": "function", "function": {"name": "read", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": f"call-{index}", "content": f"result-{index} " + "data " * words},
        {"role": "assistant", "content": f"answer-{index} " + "word " * words},
    ]


def history(turns, start=0):
    return [message for index in range(start, start + turns) for message in turn(index)]


def with_host_times(messages, start=1_795_000_000.0):
    """Hermes loads each message with the time that it stored for it."""
    return [{**message, "timestamp": start + index} for index, message in enumerate(messages)]


def text_of(messages):
    return "\n".join(str(message.get("content") or "") for message in messages)


@pytest.fixture
def summaries(monkeypatch):
    """Replace the model call and record the text of each request."""
    requests = []

    def summarize(**kwargs):
        requests.append(kwargs["text"])
        return f"SUMMARY-{len(requests)}", 1

    monkeypatch.setattr(engine_module, "summarize_with_escalation", summarize)
    return requests


@pytest.fixture
def new_engine(tmp_path):
    engines = []

    def build(*, sweep=True, threshold=1500, leaf_chunk_tokens=400, fresh_tail_count=4):
        engine = LCMEngine(config=LCMConfig(
            fresh_tail_count=fresh_tail_count,
            leaf_chunk_tokens=leaf_chunk_tokens,
            threshold_full_sweep_enabled=sweep,
            database_path=str(tmp_path / "lcm.db"),
        ))
        engine.on_session_start(SESSION, platform="cli", context_length=200_000)
        engine.threshold_tokens = threshold
        engines.append(engine)
        return engine

    yield build
    for engine in engines:
        engine.shutdown()


def compress(engine, messages, **kwargs):
    return engine.compress(list(messages), current_tokens=count_messages_tokens(messages), **kwargs)


def leaves(engine):
    return engine._dag.get_session_nodes(SESSION, depth=0)


@pytest.mark.parametrize("sweep", [True, False])
@pytest.mark.parametrize("bound_after_commit", [False, True])
def test_running_turn_reuses_the_background_summaries(new_engine, summaries, sweep, bound_after_commit):
    held = history(8)
    running = None if bound_after_commit else new_engine(sweep=sweep)
    if running is not None:
        running.ingest(list(held))
    background = new_engine(sweep=sweep)
    compress(background, held)
    written = [(node.node_id, node.source_ids) for node in leaves(background)]
    requests = len(summaries)
    assert written and requests

    running = running or new_engine(sweep=sweep)
    grown = held + turn(8, words=10)
    result = compress(running, grown)

    assert len(summaries) == requests
    assert [(node.node_id, node.source_ids) for node in leaves(running)] == written
    assert count_messages_tokens(result) < running.threshold_tokens
    assert running.last_compression_status == "compacted"
    shown = text_of(result)
    assert all(shown.count(f"SUMMARY-{number}\n") == 1 for number in range(1, requests + 1))
    covered = {store_id for _, source_ids in written for store_id in source_ids}
    stored = running._store.get_session_messages_after(SESSION, after_store_id=0, limit=1000)
    assert len(stored) == len(grown)
    raw = [row for row in stored if row["store_id"] not in covered]
    assert all(row["content"] in shown for row in raw)

    # The next message is stored once, and nothing else is stored again.
    running.ingest(result + [{"role": "user", "content": "next question"}])
    assert running._store.get_session_count(SESSION) == len(grown) + 1


def test_only_the_new_part_is_summarized_when_the_turn_grew_a_lot(new_engine, summaries):
    held = history(8)
    running = new_engine()
    running.ingest(list(held))
    background = new_engine()
    compress(background, held)
    requests = len(summaries)

    compress(running, held + history(8, start=8))

    new_requests = summaries[requests:]
    assert new_requests
    covered = {store_id for node in leaves(background)[:requests] for store_id in node.source_ids}
    covered_text = [row["content"] for row in background._store.get_batch(sorted(covered)).values()]
    assert not any(text and text in request for text in covered_text for request in new_requests)
    all_ids = [store_id for node in leaves(running) for store_id in node.source_ids]
    assert len(all_ids) == len(set(all_ids))


def test_without_a_sweep_the_turn_stops_below_the_threshold(new_engine, summaries):
    held = history(8)
    running = new_engine(sweep=False)
    running.ingest(list(held))
    compress(new_engine(sweep=False), held)
    requests = len(summaries)

    running.threshold_tokens = 100_000
    result = running.compress(held + history(8, start=8), current_tokens=100_001)

    assert len(summaries) == requests
    assert "ask-8" in text_of(result)


@pytest.mark.parametrize("sweep", [True, False])
@pytest.mark.parametrize("bound_after_commit", [False, True])
def test_the_next_compaction_of_a_chat_reuses_them_too(new_engine, summaries, sweep, bound_after_commit):
    """A new engine stores the messages after the first summary again, in new rows."""
    background = new_engine(sweep=sweep)
    held = compress(background, with_host_times(history(8))) + with_host_times(history(8, start=8), 1_795_000_100.0)
    running = None if bound_after_commit else new_engine(sweep=sweep)
    if running is not None:
        running.ingest(list(held))
    compress(background, held)
    requests = len(summaries)

    running = running or new_engine(sweep=sweep)
    result = compress(running, held + with_host_times(turn(16, words=10), 1_795_000_200.0))

    assert len(summaries) == requests
    shown = text_of(result)
    assert all(shown.count(f"SUMMARY-{number}\n") == 1 for number in range(1, requests + 1))
    if bound_after_commit:
        # Each row after the frontier is still raw in the chat, so no copy waits for a summary.
        waiting = running._store.get_session_messages_after(
            SESSION, after_store_id=running._last_compacted_store_id, limit=1000)
        assert waiting and all(row["content"] in shown for row in waiting)


@pytest.mark.parametrize("host_times", [False, True])
def test_new_message_with_the_text_of_a_covered_message_is_kept(new_engine, summaries, host_times):
    def message(time):
        return {"role": "user", "content": "continue", **({"timestamp": time} if host_times else {})}

    engine = new_engine(threshold=1, leaf_chunk_tokens=1)  # one leaf per message
    first = compress(engine, [message(1_795_000_000.0)] + turn(1))
    assert [len(node.source_ids) for node in leaves(engine)] == [1]

    compress(engine, first + [message(1_795_000_100.0)] + turn(2))

    all_ids = [store_id for node in leaves(engine) for store_id in node.source_ids]
    repeated = [row["store_id"] for row in engine._store.get_session_messages_after(SESSION, after_store_id=0, limit=1000)
                if row["content"] == "continue"]
    assert len(repeated) == 2
    assert set(repeated) <= set(all_ids)


@pytest.mark.parametrize("digest_of", [None, 5], ids=["earlier version", "another text"])
def test_leaf_is_not_reused_when_only_its_rows_and_size_match(new_engine, summaries, digest_of):
    held = history(3)
    engine = new_engine(threshold=300, leaf_chunk_tokens=100_000)
    engine.ingest(list(held))
    rows = [row["store_id"] for row in engine._store.get_session_messages_after(SESSION, after_store_id=0, limit=8)]
    engine._dag.add_node(SummaryNode(
        session_id=SESSION, summary="existing", token_count=2,
        source_token_count=count_messages_tokens(held[:8]), source_ids=rows, created_at=1.0,
        source_digest="" if digest_of is None else engine._leaf_source_digest(history(2, start=digest_of))))

    compress(engine, held)

    assert len(summaries) == 1


def test_leaf_that_ends_before_a_tool_result_is_not_reused(new_engine, summaries):
    held = history(3)
    running = new_engine(threshold=300, leaf_chunk_tokens=100_000)
    running.ingest(list(held))
    background = new_engine(threshold=300, leaf_chunk_tokens=100_000)
    compress(background, held[:2] + history(1, start=5))
    assert [node.source_ids for node in leaves(background)] == [[1, 2]]

    compress(running, held)

    assert len(summaries) == 2
    assert "ask-0" in summaries[1] and "result-0" in summaries[1]


def test_deleting_a_leaf_deletes_its_digest(new_engine, summaries):
    engine = new_engine(threshold=300)
    compress(engine, history(3))
    assert engine._dag.get_leaves_with_source_digest(SESSION)

    engine._dag.delete_session_nodes(SESSION)

    assert engine._dag.connection.execute("SELECT COUNT(*) FROM lcm_leaf_source_digests").fetchone()[0] == 0


@pytest.mark.parametrize("raw_cut", ["head" + _L3_TRUNCATION_MARKER + "tail", "head"])
def test_raw_cut_is_replaced_by_a_real_summary(new_engine, summaries, monkeypatch, raw_cut):
    held = history(3)
    running = new_engine(threshold=300, leaf_chunk_tokens=100_000)
    running.ingest(list(held))
    background = new_engine(threshold=300, leaf_chunk_tokens=100_000)
    with monkeypatch.context() as failing:
        failing.setattr(engine_module, "summarize_with_escalation", lambda **_: (raw_cut, 3))
        compress(background, held)
    assert len(leaves(background)) == 1

    compress(running, held)

    assert len(summaries) == 1


def test_explicit_focus_still_writes_its_own_summary(new_engine, summaries):
    held = history(3)
    running = new_engine(threshold=300, leaf_chunk_tokens=100_000)
    running.ingest(list(held))
    background = new_engine(threshold=300, leaf_chunk_tokens=100_000)
    compress(background, held)

    compress(running, held, focus_topic="the tool results")

    assert len(summaries) == 2


def put_back(engine, result, rows):
    """Hermes can put rows of the previous reply back behind the summary. It then reports the new length."""
    messages = result[:1] + rows + result[1:]
    engine.on_session_start(SESSION, platform="cli", boundary_reason="compression", old_session_id=SESSION,
                            active_message_count=len(messages))
    return messages


@pytest.mark.parametrize("sweep", [True, False])
def test_messages_that_the_host_put_back_are_summarized_again(new_engine, summaries, sweep):
    """The chat already shows their summary. A reuse would free nothing, because they would be put back again."""
    held = with_host_times(history(8))
    engine = new_engine(sweep=sweep, threshold=100_000)
    engine._config.summary_prefix_target_tokens = 1  # A sweep then condenses its leaves, too.
    result = engine.compress(list(held), current_tokens=100_001)
    for _ in range(5):
        requests = len(summaries)
        result = engine.compress(put_back(engine, result, held[:28]), current_tokens=100_001)
        assert any("ask-0 " in request for request in summaries[requests:])
    assert re.search(r"Summary \(d[1-9]", text_of(result))  # A condensed summary shows the first leaves by now.


@pytest.mark.parametrize("sweep", [True, False])
def test_a_compaction_that_the_host_discarded_is_not_written_again(new_engine, summaries, sweep):
    """The same messages come again, without the summary."""
    held = with_host_times(history(8))
    engine = new_engine(sweep=sweep)
    compress(engine, held)
    requests = len(summaries)

    result = compress(engine, held)

    assert len(summaries) == requests
    assert text_of(result).count("SUMMARY-1\n") == 1


def test_leaf_that_lists_no_rows_is_reused(new_engine, summaries):
    """A leaf lists none when the host had put back all the messages that it was written from."""
    held = with_host_times(history(8))
    engine = new_engine(threshold=100_000, leaf_chunk_tokens=100_000)
    result = engine.compress(list(held), current_tokens=100_001)
    engine._dag.add_node(SummaryNode(
        session_id=SESSION, summary="existing", token_count=2,
        source_token_count=count_messages_tokens(held[:12]), source_ids=[], created_at=1.0,
        source_digest=engine._leaf_source_digest(held[:12])))
    requests = len(summaries)

    engine.compress(put_back(engine, result, held[:12]), current_tokens=100_001)

    assert engine.last_compression_status == "compacted"
    assert len(summaries) == requests
