"""Summaries that are written while the chat still works.

The model calls run on other threads. So each test names a request by its text, never by the order
of the calls.
"""
import contextlib
import contextvars
import json
import re
import sqlite3
import sys
import threading
import time
from types import ModuleType, SimpleNamespace

import pytest

import hermes_lcm.compaction as compaction_module
import hermes_lcm.engine as engine_module
import hermes_lcm.prepare_ahead as prepare_ahead
import hermes_lcm.tokens as tokens_module
from hermes_lcm import message_patterns, tools as lcm_tools
from hermes_lcm.config import LCMConfig, live_switch
from hermes_lcm.engine import LCMEngine
from hermes_lcm.ingest_protection import (
    _QUARANTINED_ASSISTANT_MIN_CHARS,
    assistant_output_quarantine_reason,
    redact_sensitive_text,
)
from hermes_lcm.prepare_ahead import PreparedSummaries
from hermes_lcm.tokens import count_messages_tokens

SESSION = "long-chat"
THRESHOLD = 2_000
WAIT = 10  # seconds, only used up when a test fails


def turn(index, words=60):
    """One user message and one finished tool call, about 220 tokens."""
    return [
        {"role": "user", "content": f"ask-{index} " + "word " * words},
        {"role": "assistant", "content": "", "tool_calls": [
            {"id": f"call-{index}", "type": "function", "function": {"name": "read", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": f"call-{index}", "content": f"result-{index} " + "data " * words},
        {"role": "assistant", "content": f"answer-{index} " + "word " * words},
    ]


def history(turns, start=0):
    return [message for index in range(start, start + turns) for message in turn(index)]


def work(index, words=60):
    """What a running turn adds: a tool call and a comment, but no user message, so the focus stays."""
    return turn(index, words)[1:]


def running(turns, steps=2):
    """A chat in which the last turn has taken some more steps, as it mostly has when the chat gets full."""
    return history(turns) + [message for index in range(turns, turns + steps) for message in work(index)]


# Exactly two turns. Even a tool call does not fit any more.
CHUNK = count_messages_tokens(history(2)) + 5


def text_of(messages):
    return "\n".join(str(message.get("content") or "") for message in messages)


def names(text):
    """The messages that a text holds, for example ``ask-3``."""
    return re.findall(r"(?:ask|result|answer|note)-\d+", text)


class Model:
    """Stands in for the summary model. It can hold the requests that hold a name, or fail them."""

    def __init__(self):
        self.requests = []
        self.held = {}
        self.failing = set()
        self.sweep_waits_for = 0  # the sweep's own call ends when this many requests have started
        self.started = threading.Condition()

    def __call__(self, **request):
        early = threading.current_thread().name == "lcm-early-summary"
        found = names(request["text"])
        with self.started:
            self.requests.append({**request, "early": early, "names": found})
            self.started.notify_all()
        if not early:
            self.wait_for(self.sweep_waits_for)
        for name, gate in self.held.items():
            if name in found:
                assert gate.wait(WAIT)
        if self.failing & set(found):
            return "raw cut", 3
        kind = "MERGED" if request["depth"] else "SUMMARY"
        return f"{kind} {' '.join(dict.fromkeys(found))}\n[Expand for details about: {found[0]}]", 1

    def asked(self, *, early):
        return [request["names"] for request in self.requests if request["early"] == early]

    def wait_for(self, count):
        with self.started:
            assert self.started.wait_for(lambda: len(self.requests) >= count, WAIT)


@pytest.fixture
def model(monkeypatch):
    stand_in = Model()
    monkeypatch.setattr(engine_module, "summarize_with_escalation", stand_in)
    # The real sizes fit chats of several hundred thousand tokens.
    monkeypatch.setattr(prepare_ahead, "_MIN_CLOSED_REST_TOKENS", 100)
    monkeypatch.setattr(prepare_ahead, "_MAX_RAW_REST", 300 / THRESHOLD)
    return stand_in


@pytest.fixture
def new_engine(tmp_path):
    engines = []

    def build(*, source="desktop", session=SESSION, clone_of=None, **settings):
        with contextlib.closing(sqlite3.connect(tmp_path / "state.db")) as db, db:
            db.execute("CREATE TABLE IF NOT EXISTS sessions (id TEXT PRIMARY KEY, source TEXT)")
            db.execute("INSERT OR REPLACE INTO sessions VALUES (?, ?)", (session, source))
        engine = clone_of.clone_for_agent() if clone_of else LCMEngine(config=LCMConfig(**{
            "fresh_tail_count": 4,
            "leaf_chunk_tokens": CHUNK,
            "threshold_full_sweep_enabled": True,
            "prepare_ahead_enabled": True,
            "database_path": str(tmp_path / "lcm.db"),
            **settings,
        }), hermes_home=str(tmp_path))
        engine.on_session_start(session, platform="desktop", context_length=200_000)
        engine.threshold_tokens = THRESHOLD
        engines.append(engine)
        return engine

    yield build
    for engine in engines:
        engine.shutdown()


def before_request(engine, messages, share=0.92):
    """What Hermes does before each model request, when the last prompt had this share of the threshold."""
    engine.last_prompt_tokens = int(THRESHOLD * share)
    assert engine.select_context([{"role": "system", "content": "s"}], conversation_messages=messages) is None


def finish(engine):
    """Wait until every early call is done."""
    for call in list(engine._prepared._calls.values()):
        assert call.done.wait(WAIT)


def compress(engine, messages, **kwargs):
    return engine.compress([dict(message) for message in messages], current_tokens=THRESHOLD, **kwargs)


def leaves(engine, session=SESSION):
    return engine._dag.get_session_nodes(session, depth=0)


def covered(engine, session=SESSION):
    """The stored messages of each leaf, by name."""
    return [
        [name for store_id in node.source_ids for name in names(text_of([engine._store.get(store_id)]))]
        for node in leaves(engine, session)
    ]


def assert_nothing_lost(engine, messages, result, session=SESSION):
    """Every message is stored once, and is either in one leaf or still in the chat."""
    stored = engine._store.get_session_messages_after(session, after_store_id=0, limit=1000)
    assert [row["content"] for row in stored] == [message["content"] for message in messages]
    in_leaves = [store_id for node in leaves(engine, session) for store_id in node.source_ids]
    assert len(in_leaves) == len(set(in_leaves))
    raw = [message for message in result if "Summary (d" not in str(message.get("content"))]
    for row in stored:
        assert (row["store_id"] in in_leaves) != (row["content"] in [message["content"] for message in raw] and bool(row["content"])) \
            or not row["content"]


# -- before the compaction --------------------------------------------------


def test_the_hook_asks_for_the_full_chunks_and_stores_nothing(new_engine, model):
    engine = new_engine()
    messages = history(8)

    before_request(engine, messages, share=0.89)
    assert not model.requests
    before_request(engine, messages)
    finish(engine)

    # Two turns fill a chunk. The seventh turn could still grow, and the last one is the fresh tail.
    assert sorted([name for name in found if name.startswith("ask")] for found in model.asked(early=True)) \
        == [["ask-0", "ask-1"], ["ask-2", "ask-3"], ["ask-4", "ask-5"]]
    assert engine._store.get_session_count(SESSION) == 0
    assert not engine._dag.get_session_nodes(SESSION)

    before_request(engine, messages)  # the same request again
    finish(engine)
    assert len(model.requests) == 3


def test_a_sweep_stores_the_early_summaries_in_order(new_engine, model):
    engine = new_engine()
    messages = running(6)
    before_request(engine, messages)
    finish(engine)

    messages += work(8)
    result = compress(engine, messages)

    assert not model.asked(early=False)
    assert [found[0] for found in covered(engine)] == ["ask-0", "ask-2", "ask-4"]
    assert_nothing_lost(engine, messages, result)
    # What came out of the fresh tail since then would need a new summary. It stays as it is.
    status = engine.get_status()["threshold_full_sweep"]
    assert (status["stop_reason"], status["status"]) == ("short_rest_kept", "completed")
    shown = text_of(result)
    assert shown.index("SUMMARY ask-0") < shown.index("SUMMARY ask-2") < shown.index("SUMMARY ask-4")
    assert "result-6 data" in shown


def test_a_message_that_the_host_takes_back_is_not_stored(new_engine, model):
    """Hermes adds reminders to itself during a turn and removes them when it ends."""
    engine = new_engine()
    messages = history(8)
    before_request(engine, messages + [{"role": "user", "content": "note-1 [System: continue]"}])
    finish(engine)

    messages += [{"role": "assistant", "content": "answer-90 the real answer"}, *work(8)]
    result = compress(engine, messages)

    assert_nothing_lost(engine, messages, result)
    assert "note-1" not in text_of(engine._store.get_session_messages_after(SESSION, after_store_id=0, limit=1000))


def test_a_request_is_the_same_early_and_in_the_sweep(new_engine, model):
    early = new_engine(session="early", sensitive_patterns_enabled=True)
    plain = new_engine(session="plain", sensitive_patterns_enabled=True, prepare_ahead_enabled=False)
    messages = history(9)
    for index in (8, 32):  # one opens a chunk, and one is part of the focus
        messages[index]["content"] = messages[index]["content"][:200] + ' password = "hunter2hunter2"'
    before_request(early, messages)
    finish(early)
    compress(early, messages)
    compress(plain, messages)

    prepared = [request for request in model.requests if request["early"]]
    live = [request for request in model.requests if not request["early"]]
    assert len(prepared) == len(live) == early._early_leaves_used == 4
    assert "hunter2" not in repr(model.requests) and "sensitive redaction" in repr(prepared)
    for request in prepared:
        twin = next(other for other in live if other["names"] == request["names"])
        # An early request cannot know the row numbers, because its messages are not stored yet.
        assert twin["source_provenance"].pop("store_ids")
        assert {**request, "early": None, "circuit_breaker": None, "spend_guard": None} \
            == {**twin, "early": None, "circuit_breaker": None, "spend_guard": None}
        # Early calls cannot use up the limits of a compaction.
        assert request["circuit_breaker"] is not twin["circuit_breaker"]
        assert request["spend_guard"] is not twin["spend_guard"]
        assert request["spend_guard"]._calls is not twin["spend_guard"]._calls
        assert request["circuit_breaker"]._failures is not twin["circuit_breaker"]._failures


# -- what makes an early summary unusable ------------------------------------


def test_a_changed_message_gets_a_new_summary(new_engine, model):
    engine = new_engine()
    messages = history(8)
    before_request(engine, messages)
    finish(engine)

    messages[2] = {**messages[2], "content": "result-70 " + "other " * 60}
    messages += work(8)
    result = compress(engine, messages)

    assert ["result-70" in found for found in model.asked(early=False)] == [True]
    assert "result-70" in covered(engine)[0] and "result-0" not in covered(engine)[0]
    assert_nothing_lost(engine, messages, result)


def test_a_new_focus_gets_new_summaries(new_engine, model):
    engine = new_engine()
    messages = history(8)
    before_request(engine, messages)
    finish(engine)
    first = {request["focus_topic"] for request in model.requests}

    messages += turn(8)
    before_request(engine, messages, share=0.95)
    finish(engine)
    second = {request["focus_topic"] for request in model.requests} - first

    assert len(first) == len(second) == 1
    assert len(model.requests) == 6 + 1  # the seventh and eighth turn now fill a chunk, too
    compress(engine, messages)
    assert not model.asked(early=False)
    assert all(node.summary for node in leaves(engine))


def test_a_new_focus_stops_the_calls_for_the_old_one(new_engine, model):
    engine = new_engine()
    messages = running(6, steps=1)
    model.held["ask-0"] = threading.Event()
    before_request(engine, messages)
    model.wait_for(2)
    old = next(call for call in engine._prepared._calls.values() if not call.done.is_set())

    before_request(engine, messages + work(7))
    assert not old.cancelled.is_set()
    before_request(engine, messages + turn(7))
    assert old.cancelled.is_set()

    model.held["ask-0"].set()
    finish(engine)
    messages += turn(7)
    assert_nothing_lost(engine, messages, compress(engine, messages))
    assert not model.asked(early=False)


def test_only_the_part_of_the_focus_that_the_model_sees_counts():
    request = {"text": "t", "focus_topic": "Recent user focus:\n- " + "a" * 300}
    assert prepare_ahead.request_key(request) == prepare_ahead.request_key({**request, "focus_topic": request["focus_topic"] + "b"})
    assert prepare_ahead.request_key(request) != prepare_ahead.request_key({**request, "focus_topic": "b"})
    assert prepare_ahead.request_key(request) != prepare_ahead.request_key({**request, "text": "u"})


def test_a_failed_early_summary_is_written_by_the_sweep(new_engine, model):
    engine = new_engine()
    messages = history(7)
    model.failing = {"ask-2"}
    before_request(engine, messages)
    finish(engine)
    before_request(engine, messages)  # it is not tried again before each request
    finish(engine)
    assert len(model.asked(early=True)) == 3

    model.failing, model.sweep_waits_for = set(), 5
    messages += work(7)
    result = compress(engine, messages)

    assert [found[0] for found in model.asked(early=False)] == ["ask-2"]
    # It had to wait for this one. So the short end of the backlog got its summary at the same time.
    assert [found[0] for found in covered(engine)] == ["ask-0", "ask-2", "ask-4", "ask-6"]
    assert "raw cut" not in text_of(result)
    assert_nothing_lost(engine, messages, result)


def test_a_restart_only_costs_the_head_start(new_engine, model, monkeypatch):
    engine = new_engine()
    messages = history(7)
    before_request(engine, messages)
    finish(engine)
    engine.shutdown()
    monkeypatch.setattr(prepare_ahead, "_BY_DATABASE", {})

    engine = new_engine()
    messages += work(7)
    model.sweep_waits_for = 3 + 4
    result = compress(engine, messages)

    # Nothing was ready. The sweep writes one summary itself, and the others at the same time.
    assert [found[0] for found in model.asked(early=False)] == ["ask-0"]
    assert len(leaves(engine)) == 4
    assert_nothing_lost(engine, messages, result)


def test_an_explicit_focus_gets_its_own_summaries(new_engine, model):
    engine = new_engine()
    messages = history(9)
    before_request(engine, messages)
    finish(engine)

    compress(engine, messages, focus_topic="the budget")

    assert {request["focus_topic"] for request in model.requests if not request["early"]} == {"the budget"}
    assert len(model.asked(early=False)) == len(leaves(engine))


# -- the end of the backlog --------------------------------------------------


def test_the_last_chunk_is_closed_shortly_before_the_threshold(new_engine, model):
    engine = new_engine()
    messages = running(6, steps=3)
    before_request(engine, messages, share=0.97)
    finish(engine)
    assert "result-6" in [found[0] for found in model.asked(early=True)]

    messages += [{"role": "assistant", "content": "answer-90 " + "word " * 20}, *work(9)]
    before_request(engine, messages[:-4], share=0.98)  # one short chunk per compaction is enough
    finish(engine)
    assert len(model.requests) == 4
    result = compress(engine, messages)

    assert not model.asked(early=False)
    assert [found[0] for found in covered(engine)] == ["ask-0", "ask-2", "ask-4", "result-6"]
    assert_nothing_lost(engine, messages, result)


def test_a_large_rest_is_not_left_in_the_chat(new_engine, model):
    engine = new_engine()
    messages = running(6)
    before_request(engine, messages)
    finish(engine)

    messages += work(8, words=10) + work(9)  # the rest is now more than the limit and less than a chunk
    result = compress(engine, messages)

    assert model.asked(early=False)[0][0] == "result-6"
    assert_nothing_lost(engine, messages, result)
    assert "result-6 data" not in text_of(result)


@pytest.mark.parametrize("passes", [12, 4])
def test_a_result_is_never_separated_from_its_call(new_engine, model, monkeypatch, passes):
    """A sweep can end after any chunk, and the chat then drops a result without its call."""
    for module in (compaction_module, prepare_ahead):
        monkeypatch.setattr(module, "_THRESHOLD_FULL_SWEEP_MAX_PASSES", passes)
    engine = new_engine()
    messages = history(7)
    before_request(engine, messages)
    finish(engine)

    messages += work(7) + work(8) + work(9)
    chat = compress(engine, messages)
    # By its size, the fourth chunk would end after the call of result-8.
    assert [found[-1] for found in covered(engine)][:4] == ["answer-1", "answer-3", "answer-5", "result-8"]
    assert_nothing_lost(engine, messages, chat)

    more = history(7, start=10)
    assert_nothing_lost(engine, messages + more, compress(engine, chat + more))


def test_a_rest_is_written_when_the_chat_would_stay_nearly_full(new_engine, model):
    engine = new_engine(fresh_tail_count=88)
    messages = running(2, steps=1) + history(22, start=3)  # outside the fresh tail: one chunk and a short rest
    before_request(engine, messages)
    finish(engine)

    result = compress(engine, messages)

    assert [found[0] for found in model.asked(early=False)] == ["result-2"]
    assert_nothing_lost(engine, messages, result)


def test_images_neither_slow_the_hook_nor_make_a_short_rest_look_expensive(new_engine, model, monkeypatch):
    """LCM counts the data of an image as text, which is many times what the provider counts."""
    image = {"type": "image_url", "image_url": {"url": "data:image/png;base64," + "iVBORw0K" * 20_000}}
    engine = new_engine()
    messages = history(7)
    messages[2] = {**messages[2], "content": [{"type": "text", "text": "result-0 screenshot"}, image]}
    before_request(engine, messages)
    finish(engine)

    counted = []
    count = tokens_module._count_tokens_core
    monkeypatch.setattr(tokens_module, "_count_tokens_core", lambda text: counted.append(len(text)) or count(text))
    messages += work(7)
    before_request(engine, messages)
    finish(engine)
    assert max(counted, default=0) < 10_000

    messages += work(8)
    result = compress(engine, messages)
    assert not model.asked(early=False)
    assert engine.get_status()["threshold_full_sweep"]["stop_reason"] == "short_rest_kept"
    assert "result-7 data" in text_of(result)


def test_the_kept_rest_opens_the_first_chunk_of_the_next_sweep(new_engine, model):
    engine = new_engine()
    messages = running(6)
    before_request(engine, messages)
    finish(engine)
    messages += work(8)
    chat = compress(engine, messages)
    assert engine.get_status()["threshold_full_sweep"]["stop_reason"] == "short_rest_kept"
    assert not engine.should_compress_preflight(chat)  # the rest alone starts no compaction

    more = history(7, start=9)
    result = compress(engine, chat + more)

    assert covered(engine)[3][0] == "result-6"
    assert_nothing_lost(engine, messages + more, result)


def joined_by_the_host(messages):
    """Hermes joins two user messages in a row, also when the first one holds the summaries."""
    chat = []
    for message in messages:
        if chat and chat[-1]["role"] == message["role"] == "user":
            chat[-1] = {**chat[-1], "content": f"{chat[-1]['content']}\n\n{message['content']}"}
        else:
            chat.append(message)
    return chat


def test_a_user_message_is_not_lost_with_the_summaries_before_it(new_engine, model):
    engine = new_engine()
    messages = history(7)
    before_request(engine, messages)
    finish(engine)
    messages += work(7)  # the end of the backlog starts with the seventh user message
    chat = joined_by_the_host(compress(engine, messages))

    more = work(8) + history(7, start=9)
    result = compress(engine, chat + more)

    assert_nothing_lost(engine, messages + more, result)


def test_a_changed_history_does_not_part_a_result_from_its_call(new_engine, model):
    engine = new_engine()
    messages = history(7)
    reminder = {"role": "user", "content": "note-1 [System: continue]"}
    held = messages[:25] + [reminder] + messages[25:] + turn(7)
    before_request(engine, held, share=0.97)  # closes the last chunk behind the reminder
    finish(engine)
    chunks = engine._early_plan().chunks
    identity = engine._message_replay_identity(messages[24])
    assert chunks[identity][0] == 5

    # The reminder is gone, and the messages behind it moved up. Make the size agree by chance.
    now = messages + turn(7)
    chunks[identity] = (2, prepare_ahead._characters(now[24:26]), 0)
    assert now[26]["role"] == "tool"
    assert engine._early_chunk(now[24:]) == []
    result = compress(engine, now)
    assert_nothing_lost(engine, now, result)


# -- while a sweep waits -----------------------------------------------------


@pytest.fixture
def host(monkeypatch):
    """What early summaries use of Hermes: per thread a cancel check, a progress hook and a reading hook."""
    here = threading.local()

    class AuxiliaryExplicitCancellation(BaseException):
        pass

    @contextlib.contextmanager
    def install(name, value):
        previous = getattr(here, name, None)
        setattr(here, name, value)
        try:
            yield
        finally:
            setattr(here, name, previous)

    client = ModuleType("agent.auxiliary_client")
    client.AuxiliaryExplicitCancellation = AuxiliaryExplicitCancellation
    client.aux_interrupt_protection = lambda cancel_check=None, cancel_event=None: install(
        "cancel_check", cancel_event.is_set if cancel_event else cancel_check)
    client.aux_progress_hook = lambda hook: install("progress", hook)
    client._capture_aux_cancel_check = lambda: getattr(here, "cancel_check", None)
    client._captured_aux_cancel_requested = lambda check: bool(check())
    client._notify_aux_progress = lambda: here.progress() if getattr(here, "progress", None) else None
    reading = ModuleType("agent.local_prompt_progress")
    reading.prompt_reading_hook = lambda hook: install("reading", hook)
    reading.current_prompt_reading_hook = lambda: getattr(here, "reading", None)
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", client)
    monkeypatch.setitem(sys.modules, "agent.local_prompt_progress", reading)
    return client, reading


def test_a_sweep_waits_for_a_summary_that_is_being_written(new_engine, model):
    engine = new_engine()
    messages = history(7)
    model.held["ask-4"] = threading.Event()
    before_request(engine, messages)
    model.wait_for(3)

    threading.Timer(0.3, model.held["ask-4"].set).start()
    messages += work(7)
    started = time.monotonic()
    result = compress(engine, messages)

    assert time.monotonic() - started >= 0.25
    # The sweep had to wait anyway, so the rest was written at the same time.
    assert not model.asked(early=False)
    assert [found[0] for found in covered(engine)] == ["ask-0", "ask-2", "ask-4", "ask-6"]
    assert_nothing_lost(engine, messages, result)


def test_a_wait_ends_at_the_time_limit_of_the_sweep(new_engine, model, monkeypatch):
    engine = new_engine()
    messages = running(6)
    model.held["ask-2"] = threading.Event()
    before_request(engine, messages)
    model.wait_for(3)

    messages += work(8)
    with monkeypatch.context() as short:
        short.setattr(compaction_module, "_THRESHOLD_FULL_SWEEP_MAX_SECONDS", 0.5)
        short.setattr(prepare_ahead, "_POLL_SECONDS", WAIT)
        started = time.monotonic()
        chat = compress(engine, messages)
        assert time.monotonic() - started < WAIT
    assert [found[0] for found in covered(engine)] == ["ask-0"]
    status = engine.get_status()["threshold_full_sweep"]
    assert (status["status"], status["stop_reason"]) == ("partial", "time_budget_exhausted")
    assert_nothing_lost(engine, messages, chat)

    # The call goes on, and the next sweep uses its answer.
    model.held["ask-2"].set()
    finish(engine)
    result = compress(engine, chat)
    assert [found[0] for found in covered(engine)][:3] == ["ask-0", "ask-2", "ask-4"]
    assert sum("ask-2" in request["names"] for request in model.requests) == 1
    assert_nothing_lost(engine, messages, result)


def test_the_first_summary_of_a_sweep_gets_the_time_it_needs(new_engine, model, monkeypatch):
    """The sweep would have to ask for it itself, and that would take longer."""
    engine = new_engine()
    messages = running(6)
    model.held["ask-0"] = threading.Event()
    before_request(engine, messages)
    model.wait_for(3)

    monkeypatch.setattr(compaction_module, "_THRESHOLD_FULL_SWEEP_MAX_SECONDS", 0.3)
    threading.Timer(0.8, model.held["ask-0"].set).start()
    messages += work(8)
    result = compress(engine, messages)

    assert not model.asked(early=False)
    assert [found[0] for found in covered(engine)] == ["ask-0"]
    assert engine.get_status()["threshold_full_sweep"]["stop_reason"] == "time_budget_exhausted"
    assert_nothing_lost(engine, messages, result)


def test_a_stop_ends_the_calls_and_stores_no_further_summary(new_engine, model, host):
    client, _ = host
    engine = new_engine()
    messages = history(13)
    for name in ("ask-2", "ask-4", "ask-6", "ask-8"):
        model.held[name] = threading.Event()
    before_request(engine, messages)
    model.wait_for(5)  # the first one is ready, four are being written, and the last one waits for a slot
    calls = list(engine._prepared._calls.values())
    another = threading.Event()
    engine._prepared.start("another chat", "another chat", lambda: (another.wait(WAIT), ("summary", 1))[1])

    stopped = threading.Event()
    threading.Timer(0.3, stopped.set).start()
    messages += work(13)
    with client.aux_interrupt_protection(cancel_check=stopped.is_set), pytest.raises(client.AuxiliaryExplicitCancellation):
        compress(engine, messages)
    assert [found[0] for found in covered(engine)] == ["ask-0"]
    assert [call.cancelled.is_set() for call in calls] == [False] + 5 * [True]
    assert engine._prepared.is_asked("another chat")

    another.set()
    for gate in model.held.values():
        gate.set()
    for call in calls:
        assert call.done.wait(WAIT)
    assert len(model.requests) == 5  # no further one after the stop
    assert [found[0] for found in covered(engine)] == ["ask-0"]

    result = compress(engine, messages)
    # A retry writes a chunk that was stored before the stop once more, without sources, with or
    # without early summaries (#745).
    assert [found[0] for found in covered(engine) if found][:6] == ["ask-0", "ask-2", "ask-4", "ask-6", "ask-8", "ask-10"]
    assert_nothing_lost(engine, messages, result)


def test_an_error_leaves_the_calls_for_the_next_try(new_engine, model, monkeypatch):
    engine = new_engine()
    messages = running(6)
    model.held["ask-2"] = threading.Event()
    before_request(engine, messages)
    model.wait_for(3)
    messages += work(8)
    with monkeypatch.context() as broken, pytest.raises(ValueError):
        broken.setattr(engine._dag, "add_node", lambda node: (_ for _ in ()).throw(ValueError("disk")))
        compress(engine, messages)

    model.held["ask-2"].set()
    assert_nothing_lost(engine, messages, compress(engine, messages))
    assert not model.asked(early=False)
    assert len(model.requests) == len({request["text"] for request in model.requests})  # nothing twice


def test_a_stop_keeps_what_is_ready_out_of_the_database(new_engine, model, host):
    client, _ = host
    engine = new_engine()
    messages = running(6)
    before_request(engine, messages)
    finish(engine)

    messages += work(8)
    with client.aux_interrupt_protection(cancel_check=lambda: True), pytest.raises(client.AuxiliaryExplicitCancellation):
        compress(engine, messages)
    assert not leaves(engine)

    assert_nothing_lost(engine, messages, compress(engine, messages))
    assert not model.asked(early=False)
    assert len(model.requests) == 3


def test_the_host_sees_that_the_awaited_summary_makes_progress(new_engine, monkeypatch, host):
    """Hermes gives up a background compaction after 100 seconds without a sign of life."""
    client, reading = host
    go_on = threading.Event()

    def write():
        here = client._notify_aux_progress
        here()  # before the compaction waits: not its progress
        reading.current_prompt_reading_hook()(7.0)
        assert go_on.wait(WAIT)
        reading.current_prompt_reading_hook()(2.0)
        here()
        time.sleep(0.6)
        here()
        return "summary", 1

    prepared = PreparedSummaries()
    prepared.start("key", "chat", write)
    call = prepared._calls["key"]
    while not call.outputs:
        time.sleep(0.01)
    ticks, seconds = [], []
    threading.Timer(0.3, go_on.set).start()
    waiting = threading.current_thread()
    with client.aux_progress_hook(lambda: ticks.append(threading.current_thread())), \
            reading.prompt_reading_hook(seconds.append):
        assert prepared.take("key") == ("summary", 1)

    assert set(ticks) == {waiting} and len(ticks) >= 2
    assert seconds == [2.0]


def test_a_cancelled_call_frees_its_slot(host):
    client, _ = host
    prepared = PreparedSummaries(slots=1)
    running = threading.Event()

    def write():
        running.set()
        for _ in range(WAIT * 100):
            if client._captured_aux_cancel_requested(client._capture_aux_cancel_check()):
                raise client.AuxiliaryExplicitCancellation()
            time.sleep(0.01)

    prepared.start("old", "chat", write)
    assert running.wait(WAIT)
    prepared.start("other", "another chat", lambda: ("summary", 1))
    prepared.cancel("chat")

    assert prepared._calls["other"].done.wait(WAIT)
    assert prepared.take("other") == ("summary", 1)
    assert not prepared.is_asked("old")


def test_a_host_without_a_cancel_event_gets_early_summaries_too(host):
    client, _ = host
    client.aux_interrupt_protection = lambda active=True: contextlib.nullcontext()
    prepared = PreparedSummaries()
    prepared.start("key", "chat", lambda: ("summary", 1))
    assert prepared._calls["key"].done.wait(WAIT)
    assert prepared.take("key") == ("summary", 1)


def test_an_early_summary_stays_out_of_the_telemetry_of_the_running_turn(monkeypatch):
    unmanaged = contextvars.ContextVar("unmanaged", default=False)

    @contextlib.contextmanager
    def managed_callback_guard():
        token = unmanaged.set(True)
        try:
            yield
        finally:
            unmanaged.reset(token)

    relay_runtime = ModuleType("agent.relay_runtime")
    relay_runtime.managed_callback_guard = managed_callback_guard
    monkeypatch.setitem(sys.modules, "agent.relay_runtime", relay_runtime)
    seen = []
    prepared = PreparedSummaries()

    prepared.start("key", "chat", lambda: seen.append(unmanaged.get()) or ("summary", 1))

    assert prepared._calls["key"].done.wait(WAIT)
    assert seen == [True]
    assert not unmanaged.get()  # the turn itself keeps its telemetry


def test_a_call_without_a_slot_is_left_to_the_sweep():
    prepared = PreparedSummaries(slots=1)
    gate = threading.Event()
    calls = []
    prepared.start("busy", "chat", lambda: (gate.wait(WAIT), ("summary", 1))[1])
    while not prepared._calls["busy"].running:
        time.sleep(0.01)
    prepared.start("queued", "chat", lambda: calls.append(1) or ("summary", 1))
    call = prepared._calls["queued"]

    assert prepared.take("queued") is None
    gate.set()
    assert call.done.wait(WAIT)
    assert not calls  # it never reaches the model
    assert prepared.take("busy") == ("summary", 1)


def test_the_number_of_kept_answers_is_limited():
    prepared = PreparedSummaries(keep=2)
    for key in "abc":
        prepared.start(key, "chat", lambda key=key: (key, 1))
        prepared._calls[key].done.wait(WAIT)
    assert [prepared.take(key) for key in "abc"] == [None, ("b", 1), ("c", 1)]


def test_answers_that_a_chat_needs_do_not_count_towards_the_limit():
    prepared = PreparedSummaries(keep=1)
    prepared.plan("quiet chat").leaf_calls = ["a", "b"]
    for key in "abc":
        prepared.start(key, "chat", lambda key=key: (key, 1))
        prepared._calls[key].done.wait(WAIT)
    assert [prepared.take(key) for key in "abc"] == [("a", 1), ("b", 1), ("c", 1)]


@pytest.mark.parametrize("change", ["used", "reset"])
def test_answers_that_no_chat_needs_anymore_count_towards_the_limit(change):
    prepared = PreparedSummaries(keep=2)
    prepared.plan("quiet chat").leaf_calls = ["a", "b", "c"]
    for key in "abcde":
        prepared.start(key, "chat", lambda key=key: (key, 1))
        prepared._calls[key].done.wait(WAIT)
    if change == "used":
        assert [prepared.take(key) for key in "abc"] == [("a", 1), ("b", 1), ("c", 1)]
    else:
        prepared.forget("quiet chat")
    assert [key for key in "abcde" if prepared.is_ready(key)] == ["d", "e"]


# -- several chats and engines ----------------------------------------------


def test_two_chats_at_the_same_time_keep_their_own_summaries(new_engine, model):
    first = new_engine(session="first")
    second = new_engine(session="second", clone_of=first)
    histories = {first: history(8), second: history(8, start=20)}
    results = {}

    def run(engine, messages):
        before_request(engine, messages)
        messages += turn(int(names(messages[-1]["content"])[0].split("-")[1]) + 1)
        results[engine] = compress(engine, messages)

    threads = [threading.Thread(target=run, args=item) for item in histories.items()]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(WAIT)

    for session, engine in (("first", first), ("second", second)):
        assert_nothing_lost(engine, histories[engine], results[engine], session)
        numbers = {int(name.split("-")[1]) for found in covered(engine, session) for name in found}
        assert numbers <= (set(range(9)) if engine is first else set(range(20, 29)))


def test_a_background_compaction_uses_what_the_chat_prepared(new_engine, model):
    chat = new_engine()
    messages = running(6)
    before_request(chat, messages)
    finish(chat)

    background = new_engine(clone_of=chat)
    messages += work(8)
    result = compress(background, messages)

    assert not model.asked(early=False)
    assert_nothing_lost(background, messages, result)


def test_a_turn_beside_a_background_compaction_leaves_it_its_calls(new_engine, model):
    """The turn can start with a new message, which changes the focus."""
    chat = new_engine()
    background = new_engine(clone_of=chat)
    messages = history(8)
    model.held["ask-2"] = threading.Event()
    results = []
    compaction = threading.Thread(target=lambda: results.append(compress(background, messages)))
    compaction.start()
    model.wait_for(4)  # the sweep writes the first summary itself, and then it waits for the second

    before_request(chat, messages + turn(8))
    asked = len(model.requests)
    model.held["ask-2"].set()
    compaction.join(WAIT)

    assert asked == 4
    assert [found[0] for found in model.asked(early=False)] == ["ask-0"]
    assert_nothing_lost(background, messages, results[0])

    before_request(chat, messages + turn(8))  # after the compaction, the hook asks again
    finish(chat)
    assert len(model.requests) > 4


def test_a_background_compaction_can_empty_the_plan_during_the_hook(new_engine, model, monkeypatch, caplog):
    engine = new_engine()
    messages = history(8)
    before_request(engine, messages)
    finish(engine)
    real = engine._early_chunk

    def found_and_gone(rest):
        chunk = real(rest)
        engine._early_plan().chunks = {}
        return chunk

    monkeypatch.setattr(engine, "_early_chunk", found_and_gone)
    before_request(engine, messages)
    assert len(model.requests) == 3
    assert "could not start" not in caplog.text


def test_a_reset_stops_what_the_chat_asked_for(new_engine, model, host):
    engine = new_engine()
    model.held["ask-0"] = threading.Event()
    before_request(engine, history(8), share=0.97)
    model.wait_for(4)
    call = next(call for call in engine._prepared._calls.values() if not call.done.is_set())

    engine.on_session_reset()

    assert call.cancelled.is_set()
    assert not engine._early_plan().chunks
    model.held["ask-0"].set()


# -- summaries of summaries --------------------------------------------------


def long_chat(engine, sweeps, *, start=0):
    """Fill the chat and compact it, as often as asked. Returns all messages and the last context."""
    everything, chat = [], []
    for index in range(sweeps):
        new = history(9, start=start + index * 9)
        everything += new
        before_request(engine, chat + new)
        finish(engine)
        chat = compress(engine, chat + new)
        finish(engine)
    return everything, chat


def test_condensations_are_written_after_a_sweep_and_stored_by_the_next(new_engine, model):
    engine = new_engine(summary_prefix_target_tokens=60, incremental_max_depth=3)
    everything, _ = long_chat(engine, 1)

    merges = [request for request in model.requests if request["depth"] == 1]
    assert merges and all(request["early"] for request in merges)
    assert not engine._dag.get_session_nodes(SESSION, depth=1)

    new = history(9, start=9)
    result = compress(engine, _ + new)

    stored = engine._dag.get_session_nodes(SESSION, depth=1)
    assert len(stored) == 1
    # It stands for its sources, and each message is still reachable once.
    first_leaves = leaves(engine)[: len(stored[0].source_ids)]
    assert stored[0].source_ids == [node.node_id for node in first_leaves]
    assert "MERGED ask-0" in text_of(result) and "SUMMARY ask-0" not in text_of(result)
    assert not [request for request in model.requests if request["depth"] and not request["early"]]


def test_a_busy_chat_does_not_push_out_what_a_quiet_one_needs(new_engine, model):
    """All chats of a profile share the kept answers, and a quiet chat may need its own only hours later."""
    quiet = new_engine(summary_prefix_target_tokens=60)
    busy = new_engine(session="busy", clone_of=quiet)
    quiet._prepared._keep = 8  # more than one sweep asks for, fewer than the busy chat does
    _, chat = long_chat(quiet, 1)
    chat += history(9, start=9)
    before_request(quiet, chat, share=0.98)
    finish(quiet)
    long_chat(busy, 3, start=100)
    asked = len(model.requests)

    compress(quiet, chat)
    finish(quiet)

    assert len(quiet._dag.get_session_nodes(SESSION, depth=1)) == 1
    # Every summary was there. The only call is for the condensation that the sweep after this one stores.
    assert [(request["depth"], request["early"]) for request in model.requests[asked:]] == [(1, True)]
    # What the quiet chat has used makes room again.
    needed = quiet._early_plan().needed() | busy._early_plan().needed()
    assert len(quiet._prepared._calls.keys() - needed) <= 8


def test_a_sweep_that_stops_at_its_limit_frees_the_answers_that_it_used(new_engine, model):
    engine = new_engine()
    messages = history(27)
    before_request(engine, messages, share=0.98)
    finish(engine)
    prepared = engine._prepared
    prepared._keep = 2

    compress(engine, messages)

    assert len(leaves(engine)) == 12 and engine._last_threshold_full_sweep["stop_reason"] == "pass_budget_exhausted"
    assert engine._early_plan().leaf_calls  # the rest of the backlog is still planned
    assert len(prepared._calls) == 2


def test_a_late_condensation_is_the_one_that_the_sweep_would_have_written(new_engine, model):
    """It is stored one sweep later, but it was asked for when today's sweep asks, with the same focus."""
    early = new_engine(session="early", summary_prefix_target_tokens=60)
    plain = new_engine(session="plain", summary_prefix_target_tokens=60, prepare_ahead_enabled=False)
    messages, new = history(9), history(9, start=9)
    chats = {engine: compress(engine, messages) for engine in (early, plain)}
    finish(early)
    for engine, chat in chats.items():
        compress(engine, chat + new)

    def first(session):
        node = early._dag.get_session_nodes(session, depth=1)[0]
        sources = [early._dag.get_node(node_id).summary for node_id in node.source_ids]
        request = next(request for request in model.requests if request["depth"] == 1
                       and request["source_provenance"]["node_ids"] == node.source_ids)
        return node.summary, sources, request["focus_topic"], request["text"], request["token_budget"]

    assert first("early") == first("plain")
    assert "ask-8" in first("early")[2]  # the focus of the first sweep, in both


def test_a_condensation_is_dropped_when_its_sources_are_gone(new_engine, model):
    engine = new_engine(summary_prefix_target_tokens=60)
    _, chat = long_chat(engine, 1)
    planned = engine._early_plan().condensations[0][0]
    nodes = [node for node in engine._summary_frontier_nodes() if node.node_id in planned]
    engine._condense_summary_nodes(nodes, focus_topic="another compaction was faster")

    compress(engine, chat + history(9, start=9))

    sources = [source for node in engine._dag.get_session_nodes(SESSION, depth=1) for source in node.source_ids]
    assert set(planned) <= set(sources) and len(sources) == len(set(sources))


def test_a_condensation_for_other_settings_is_not_stored(new_engine, model):
    engine = new_engine(summary_prefix_target_tokens=60)
    _, chat = long_chat(engine, 1)
    assert engine._early_plan().condensations

    engine._config.custom_instructions = "Keep every date."
    compress(engine, chat + history(4, start=9))  # two more leaves: too few to condense at once
    finish(engine)

    assert not engine._dag.get_session_nodes(SESSION, depth=1)
    asked = [request["custom_instructions"] for request in model.requests if request["depth"]]
    assert asked[0] == "" and set(asked[1:]) == {"Keep every date."}  # asked again, with the new settings


def test_an_early_condensation_is_not_used_after_the_switch_is_off(new_engine, model):
    engine = new_engine(summary_prefix_target_tokens=60, fresh_tail_count=12)
    messages = history(11)
    chat = compress(engine, messages)
    finish(engine)
    planned, focus_topic, _ = engine._early_plan().condensations[0]

    # Only work follows, so the next compaction has the same focus and asks for the same condensation.
    engine._config.prepare_ahead_enabled = False
    asked = len(model.requests)
    compress(engine, chat + [message for index in range(11, 15) for message in work(index)] + messages[-12:])

    live = [request for request in model.requests[asked:] if request["depth"]]
    assert (list(planned), focus_topic) in [(request["source_provenance"]["node_ids"], request["focus_topic"]) for request in live]
    assert not [request for request in live if request["early"]]


def test_a_prefix_far_above_its_target_is_condensed_at_once(new_engine, model):
    engine = new_engine(summary_prefix_target_tokens=5)
    compress(engine, history(9))

    assert [request["depth"] for request in model.requests if not request["early"] and request["depth"]]
    assert engine._dag.get_session_nodes(SESSION, depth=1)


# -- when it applies ----------------------------------------------------------


@pytest.mark.parametrize(("settings", "source"), [
    ({"prepare_ahead_enabled": False}, "desktop"),
    ({"threshold_full_sweep_enabled": False}, "desktop"),
    ({"large_output_externalization_enabled": True}, "desktop"),  # a summary then gets references
    ({}, "kanban"),
    ({}, "cron"),
    ({}, "subagent"),
    ({}, "oneshot"),
    ({}, "a2a"),
])
def test_where_early_summaries_stay_off(new_engine, model, settings, source):
    engine = new_engine(source=source, **settings)
    messages = history(9)
    before_request(engine, messages, share=0.99)
    result = compress(engine, messages)

    assert not model.asked(early=True)
    assert model.requests and all(request["source_provenance"]["store_ids"] for request in model.requests if not request["depth"])
    assert_nothing_lost(engine, messages, result)


def test_a_chat_with_ignored_messages_gets_none(new_engine, model):
    """Only a compaction knows how to leave such messages out of a request."""
    # LCM needs the package regex to use a pattern. One that it cannot use counts, too.
    engine = new_engine(ignore_message_patterns=["^secret"])
    messages = history(9)
    before_request(engine, messages, share=0.99)
    compress(engine, messages)
    assert model.requests and not model.asked(early=True)


def test_what_was_ignored_once_stays_out_of_every_request(new_engine, model, monkeypatch):
    """The pattern is gone after a restart. The reply to an ignored message must still not reach the model."""
    class Pattern:  # the package "regex" is optional
        def __init__(self, pattern):
            self.pattern, self._compiled = pattern, re.compile(pattern)

        def search(self, text, *, timeout=None):
            return self._compiled.search(text)

    monkeypatch.setattr(message_patterns, "_regex_engine", SimpleNamespace(error=re.error, compile=Pattern))
    engine = new_engine(ignore_message_patterns=["SECRET"])
    chat = compress(engine, [
        *history(7),
        {"role": "user", "content": "SECRET " + "word " * 60},
        {"role": "assistant", "content": "note-1 answers it " + "word " * 60},
        *history(1, start=7)[:1],
        {"role": "assistant", "content": "answer-7 " + "word " * 60},
        *history(1, start=8)[:1],
    ])
    assert "note-1" in text_of(chat)
    engine.shutdown()

    engine = new_engine()
    chat += work(8) + history(9, start=9)
    before_request(engine, chat)
    finish(engine)
    compress(engine, chat)

    assert len(leaves(engine)) > 6
    assert not [request for request in model.requests if "note-1" in request["names"]]


@pytest.mark.parametrize("stored", [False, True], ids=["new", "stored"])
@pytest.mark.parametrize("secret", ["", 'password = "' + "x" * 900 + '" '], ids=["plain", "with a secret"])
def test_a_broken_answer_is_not_sent_early(new_engine, model, secret, stored):
    """LCM moves such an answer into a file, and a summary gets a reference. It looks before it hides secrets."""
    engine = new_engine(sensitive_patterns_enabled=bool(secret))
    broken = ("note-7 " + secret + "again and again. " * 4_000)[:_QUARANTINED_ASSISTANT_MIN_CHARS]
    messages = history(4) + [{"role": "assistant", "content": broken}] + history(5, start=4)
    if secret:  # then it is too short to count as broken
        assert not assistant_output_quarantine_reason(redact_sensitive_text(broken, engine._config))
    if stored:  # as at the start of a turn
        engine._ingest_messages(messages[:-2])
    before_request(engine, messages, share=0.99)
    finish(engine)
    assert len(model.asked(early=True)) >= 4

    result = compress(engine, messages)
    assert not [request for request in model.requests if "note-7" in request["text"] or "again" in request["text"]]
    assert [request for request in model.requests if "[Externalized" in request["text"]]
    # The reference is only known once LCM has stored the answer.
    assert (engine._early_leaves_used == len(leaves(engine))) == stored
    everything = engine._store.get_session_messages_after(SESSION, after_store_id=0, limit=1000)
    in_leaves = [store_id for node in leaves(engine) for store_id in node.source_ids]
    assert in_leaves == [row["store_id"] for row in everything][:len(in_leaves)]
    assert len(in_leaves) + len([message for message in result if "Summary (d" not in str(message.get("content"))]) == len(messages)


def test_attendance_belongs_to_a_session_of_one_profile(new_engine, model, tmp_path):
    """The host can bind an engine to another profile, and both can have a session of the same name."""
    engine = new_engine()
    before_request(engine, history(8))
    model.wait_for(3)

    other = tmp_path / "other"
    other.mkdir()
    with contextlib.closing(sqlite3.connect(other / "state.db")) as db, db:
        db.execute("CREATE TABLE sessions (id TEXT PRIMARY KEY, source TEXT)")
        db.execute("INSERT INTO sessions VALUES (?, 'kanban')", (SESSION,))
    engine.on_session_start(SESSION, platform="desktop", context_length=200_000, hermes_home=str(other))
    engine.threshold_tokens = THRESHOLD
    before_request(engine, history(8, start=20))
    assert len(model.requests) == 3


def test_a_session_that_the_host_does_not_know_gets_none(new_engine, model, tmp_path):
    engine = new_engine()
    with contextlib.closing(sqlite3.connect(tmp_path / "state.db")) as db, db:
        db.execute("DELETE FROM sessions")
    before_request(engine, history(8))
    assert not model.requests
    (tmp_path / "state.db").unlink()
    before_request(engine, history(8))
    assert not model.requests


def test_the_switch_works_while_the_host_runs(tmp_path, monkeypatch):
    config = tmp_path / "config.yaml"

    def switch(value):
        config.write_text(f"lcm:\n  threshold_full_sweep_enabled: true\n  prepare_ahead_enabled: {value}\n# {time.monotonic_ns()}\n")

    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("LCM_PREPARE_AHEAD_ENABLED", raising=False)
    monkeypatch.setenv("LCM_DATABASE_PATH", str(tmp_path / "lcm.db"))
    switch("false")
    engine = LCMEngine(config=LCMConfig.from_env(), hermes_home=str(tmp_path))
    engine.on_session_start(SESSION, platform="desktop", context_length=200_000)
    try:
        def shown():
            status = json.loads(lcm_tools.lcm_status({}, engine=engine))
            assert engine._config.prepare_ahead_enabled is False  # as loaded
            return status["config"]["prepare_ahead_enabled"]

        assert shown() is False
        switch("true")
        assert shown() is True
        switch("maybe")
        assert shown() is False
        switch("true")
        assert shown() is True
        config.unlink()  # for example, while another process replaces the file
        assert shown() is False
        switch("true")
        monkeypatch.setenv("LCM_PREPARE_AHEAD_ENABLED", "false")
        assert shown() is False
    finally:
        engine.shutdown()


def test_a_profile_without_a_file_does_not_take_over_the_switch(tmp_path, monkeypatch):
    """One gateway serves several profiles, and all of them get the configuration of the first."""
    first, second = tmp_path / "first", tmp_path / "second"
    first.mkdir()
    second.mkdir()
    (first / "config.yaml").write_text("lcm:\n  prepare_ahead_enabled: true\n")
    monkeypatch.setenv("HERMES_HOME", str(first))
    monkeypatch.delenv("LCM_PREPARE_AHEAD_ENABLED", raising=False)
    config = LCMConfig.from_env()

    assert config.prepare_ahead_enabled is True
    assert live_switch("prepare_ahead_enabled", config, str(first)) is True
    assert live_switch("prepare_ahead_enabled", config, str(second)) is False
    monkeypatch.setenv("LCM_PREPARE_AHEAD_ENABLED", "true")
    assert live_switch("prepare_ahead_enabled", config, str(second)) is True


def test_a_problem_in_the_hook_does_not_reach_the_host(new_engine, model, monkeypatch, caplog):
    engine = new_engine()
    monkeypatch.setattr(engine, "_start_early_leaves", lambda *args, **kwargs: 1 / 0)
    messages = history(9)
    before_request(engine, messages)
    assert "could not start early summaries" in caplog.text
    assert_nothing_lost(engine, messages, compress(engine, messages))
