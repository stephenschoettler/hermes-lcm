"""Threshold full sweep: configurable budget and deadline-safe summary calls."""

from __future__ import annotations

import threading
import time

import pytest

import hermes_lcm.compaction as compaction_module
import hermes_lcm.engine as engine_module
import hermes_lcm.escalation as escalation_module
import hermes_lcm.tools as lcm_tools
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
from hermes_lcm.escalation import (
    SummaryCircuitBreaker,
    SummaryDeadlineExhausted,
    SummaryRoutesUnavailable,
    SummarySpendGuard,
    _deadline_call_timeout,
    summarize_with_escalation,
)
from hermes_lcm.sweep_scope import sweep_call_scope, sweep_stream_deadline
from hermes_lcm.tokens import count_message_tokens, count_messages_tokens


def _sweep_messages(count: int, *, words: int = 20, prefix: str = "fact") -> list[dict]:
    messages = [{"role": "system", "content": "system"}]
    for index in range(count):
        messages.append({
            "role": "user" if index % 2 == 0 else "assistant",
            "content": f"{prefix}-{index} " + ("token " * words),
        })
    messages += [
        {"role": "user", "content": "fresh request"},
        {"role": "assistant", "content": "fresh answer"},
    ]
    return messages


def _engine(tmp_path, name: str, **overrides) -> LCMEngine:
    settings = {
        "fresh_tail_count": 2,
        "leaf_chunk_tokens": 1,
        "threshold_full_sweep_enabled": True,
        "summary_prefix_target_tokens": 1_000_000,
        "database_path": str(tmp_path / f"{name}.db"),
    }
    settings.update(overrides)
    instance = LCMEngine(config=LCMConfig(**settings))
    instance._session_id = "test-session"
    instance.threshold_tokens = 1
    return instance


def _first_word_summary(request) -> tuple[str, int]:
    labels = [line.split()[1] for line in request["text"].splitlines() if line.startswith("[")]
    return "summary of " + " ".join(labels), 1


# -- settings -----------------------------------------------------------------


def test_sweep_budget_defaults_match_previous_constants():
    config = LCMConfig()
    assert config.threshold_full_sweep_max_passes == 12
    assert config.threshold_full_sweep_max_seconds == 120.0
    assert config.threshold_full_sweep_min_call_seconds == 30.0


def test_sweep_budget_reads_env(monkeypatch):
    monkeypatch.setenv("LCM_THRESHOLD_FULL_SWEEP_MAX_PASSES", "30")
    monkeypatch.setenv("LCM_THRESHOLD_FULL_SWEEP_MAX_SECONDS", "150")
    monkeypatch.setenv("LCM_THRESHOLD_FULL_SWEEP_MIN_CALL_SECONDS", "45")
    config = LCMConfig.from_env()
    assert config.threshold_full_sweep_max_passes == 30
    assert config.threshold_full_sweep_max_seconds == 150.0
    assert config.threshold_full_sweep_min_call_seconds == 45.0


def test_configured_pass_budget_replaces_constant(tmp_path, monkeypatch):
    instance = _engine(
        tmp_path, "pass_budget", threshold_full_sweep_max_passes=3,
        threshold_full_sweep_min_call_seconds=0,
    )
    monkeypatch.setattr(
        instance,
        "_summarize_leaf_chunk_with_rescue",
        lambda chunk, focus_topic=None, deadline=None: (
            chunk, count_messages_tokens(chunk), "bounded", 1, 0
        ),
    )
    try:
        instance.compress(_sweep_messages(10), current_tokens=10_000)
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert telemetry["leaf_passes"] == 3
        assert telemetry["stop_reason"] == "pass_budget_exhausted"
        assert telemetry["max_passes"] == 3
    finally:
        instance.shutdown()


def test_lcm_status_reports_configured_sweep_budget(tmp_path):
    import json

    instance = _engine(
        tmp_path, "status", threshold_full_sweep_max_passes=30,
        threshold_full_sweep_max_seconds=150.0,
    )
    try:
        payload = json.loads(lcm_tools.lcm_status({}, engine=instance))
        assert payload["config"]["threshold_full_sweep_max_passes"] == 30
        assert payload["config"]["threshold_full_sweep_max_seconds"] == 150.0
        assert payload["config"]["threshold_full_sweep_min_call_seconds"] == 30.0
    finally:
        instance.shutdown()


# -- deadline-safe calls ----------------------------------------------------------


def test_escalation_refuses_call_below_min_seconds_without_spend_or_fallback(monkeypatch):
    calls = []
    monkeypatch.setattr(
        escalation_module, "_call_llm_for_summary",
        lambda *args, **kwargs: calls.append(kwargs) or "never",
    )
    deadline = time.monotonic() + 5.0
    with pytest.raises(SummaryDeadlineExhausted):
        summarize_with_escalation(
            text="source " * 200, source_tokens=400, token_budget=100,
            deadline=deadline, min_call_seconds=30.0,
        )
    assert calls == []


def test_escalation_does_not_start_l2_once_budget_is_too_short(monkeypatch):
    clock = {"now": 0.0}
    monkeypatch.setattr(escalation_module.time, "monotonic", lambda: clock["now"])
    timeouts = []

    def failing_l1(prompt, max_tokens, model="", timeout=None):
        timeouts.append(timeout)
        clock["now"] = 95.0  # L1 used most of the budget and failed
        return None

    monkeypatch.setattr(escalation_module, "_call_llm_for_summary", failing_l1)
    with pytest.raises(SummaryDeadlineExhausted):
        summarize_with_escalation(
            text="source " * 200, source_tokens=400, token_budget=100,
            timeout=60.0, deadline=100.0, min_call_seconds=30.0,
        )
    assert timeouts == [60.0]


def test_escalation_without_deadline_keeps_l3_fallback(monkeypatch):
    monkeypatch.setattr(escalation_module, "_call_llm_for_summary", lambda *a, **k: None)
    summary, level = summarize_with_escalation(
        text="source " * 2000, source_tokens=4000, token_budget=100,
    )
    assert level == 3 and summary


def test_sweep_stops_before_a_call_that_cannot_finish(tmp_path, monkeypatch):
    """The live failure: 4 passes used 118s of 120s and a 2s call was sent."""
    instance = _engine(
        tmp_path, "min_call", threshold_full_sweep_max_seconds=120.0,
        threshold_full_sweep_min_call_seconds=30.0,
    )
    clock = {"now": 0.0}
    monkeypatch.setattr(engine_module.time, "monotonic", lambda: clock["now"])
    monkeypatch.setattr(compaction_module.time, "monotonic", lambda: clock["now"])
    provider_timeouts = []

    def fake_summary(**kwargs):
        provider_timeouts.append(kwargs["timeout"])
        clock["now"] += 29.5
        return "real summary", 1

    monkeypatch.setattr(engine_module, "summarize_with_escalation", fake_summary)
    try:
        instance.compress(_sweep_messages(12), current_tokens=10_000)
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert telemetry["leaf_passes"] == 4
        assert telemetry["stop_reason"] == "time_budget_exhausted"
        assert telemetry["status"] == "partial"
        assert all(timeout >= 30.0 for timeout in provider_timeouts)
        nodes = instance._dag.get_session_nodes("test-session")
        assert [node.summary for node in nodes] == ["real summary"] * 4
    finally:
        instance.shutdown()


def test_condensation_respects_min_call_seconds(tmp_path, monkeypatch):
    instance = _engine(tmp_path, "condense_min_call", threshold_full_sweep_min_call_seconds=30.0)
    monkeypatch.setattr(engine_module.time, "monotonic", lambda: 80.0)
    calls = []
    monkeypatch.setattr(
        engine_module, "summarize_with_escalation",
        lambda **kwargs: calls.append(kwargs) or ("x", 1),
    )
    monkeypatch.setattr(instance, "_summary_frontier_tokens", lambda: 10_000)
    try:
        passes, reason = instance._run_threshold_sweep_condensation(
            target_tokens=100, pass_budget=5, deadline=100.0,
        )
        assert (passes, reason) == (0, "time_budget_exhausted")
        assert calls == []
    finally:
        instance.shutdown()


# -- active-token target ------------------------------------------------------------


# -- review round 1 regressions ------------------------------------------------------


def _counting_engine(tmp_path, name, behaviour, **overrides):
    """Engine whose every started summary call goes through ``behaviour``."""
    settings = dict(
        threshold_full_sweep_min_call_seconds=0, threshold_full_sweep_max_passes=40,
    )
    settings.update(overrides)
    instance = _engine(tmp_path, name, **settings)
    started = []
    lock = threading.Lock()

    def run_request(request, deadline=None, stop_check=None):
        label = request["text"].split()[1]
        with lock:
            started.append(label)
        return behaviour(label, request, len(started))

    monkeypatch_target = instance
    return instance, started, run_request, monkeypatch_target


def _two_message_chunks(instance, monkeypatch):
    """Size leaf chunks to two sweep messages (rescue can still shrink to one)."""
    per_message = count_message_tokens(_sweep_messages(1)[1])
    instance._config.leaf_chunk_tokens = per_message * 2


def test_started_calls_never_exceed_pass_budget_with_rescue(tmp_path, monkeypatch):
    """max_passes=3 with a retry-worthy failure must not start more than 3 calls."""
    def behaviour(label, request, count):
        if label == "fact-0" and "fact-1" in request["text"]:
            raise TimeoutError("provider read timed out")
        return _first_word_summary(request)

    instance, started, run_request, _ = _counting_engine(
        tmp_path, "budget_rescue", behaviour, threshold_full_sweep_max_passes=3,
    )
    monkeypatch.setattr(instance, "_run_leaf_summary_request", run_request)
    _two_message_chunks(instance, monkeypatch)
    try:
        instance.compress(_sweep_messages(12), current_tokens=10_000)
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert len(started) <= 3
        assert telemetry["stop_reason"] == "pass_budget_exhausted"
        assert telemetry["leaf_passes"] + telemetry["spent_calls"] <= 3
    finally:
        instance.shutdown()


def _fake_aux_with_protection(monkeypatch):
    """Minimal agent.auxiliary_client: interrupt protection + cancellation type."""
    import contextlib
    import sys
    import types

    protection = threading.local()
    fake_aux = types.ModuleType("agent.auxiliary_client")
    fake_aux._aux_progress = threading.local()
    fake_aux._aux_stream_deadline = threading.local()
    fake_aux._aux_interrupt_protection = protection

    class AuxiliaryExplicitCancellation(BaseException):
        pass

    @contextlib.contextmanager
    def aux_interrupt_protection(active=True, cancel_check=None, cancel_event=None):
        previous = getattr(protection, "cancel_check", None)
        if cancel_check is not None:
            protection.cancel_check = cancel_check
        try:
            yield
        finally:
            protection.cancel_check = previous

    fake_aux.AuxiliaryExplicitCancellation = AuxiliaryExplicitCancellation
    fake_aux.aux_interrupt_protection = aux_interrupt_protection
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", fake_aux)
    return fake_aux, protection


def _streaming_call(protection, cancellation, seconds=2.0):
    """Behave like Hermes streaming: poll the explicit-cancel check per chunk."""
    for _ in range(int(seconds / 0.01)):
        check = getattr(protection, "cancel_check", None)
        if check is not None and check():
            raise cancellation()
        time.sleep(0.01)
    return "streamed summary"


def test_streaming_call_stopped_at_sweep_deadline_is_clean_not_a_failure(tmp_path, monkeypatch):
    """Neon round 2: a stream cut at the sweep deadline must not reach Hermes' fallback path."""
    fake_aux, protection = _fake_aux_with_protection(monkeypatch)
    calls = []

    def fake_call_llm_for_summary(prompt, max_tokens, model="", timeout=None):
        calls.append(model)
        # Hermes turns an explicit cancel into this BaseException; a provider
        # timeout would have been an Exception routed to fallbacks instead.
        return _streaming_call(protection, fake_aux.AuxiliaryExplicitCancellation, seconds=5.0)

    monkeypatch.setattr(escalation_module, "_call_llm_for_summary", fake_call_llm_for_summary)
    breaker = SummaryCircuitBreaker(failure_threshold=1, cooldown_seconds=300)
    instance = _engine(
        tmp_path, "deadline_stream", threshold_full_sweep_min_call_seconds=0,
        threshold_full_sweep_max_seconds=0.3, summary_fallback_models=["fallback-a"],
    )
    instance._summary_circuit_breaker = breaker
    try:
        t0 = time.monotonic()
        instance.compress(_sweep_messages(4), current_tokens=10_000)
        assert time.monotonic() - t0 < 2.0
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert telemetry["stop_reason"] == "time_budget_exhausted"
        assert calls == [""]  # no fallback model, no L2
        assert breaker.allows("") and breaker.allows("fallback-a")
        assert instance._dag.get_session_nodes("test-session") == []  # no L3 fallback stored
    finally:
        instance.shutdown()


def test_open_circuit_stops_sweep_instead_of_writing_l3_nodes(tmp_path, monkeypatch):
    monkeypatch.setattr(escalation_module, "_call_llm_for_summary", lambda *a, **k: "never")
    breaker = SummaryCircuitBreaker(failure_threshold=1, cooldown_seconds=300)
    breaker.record_failure("")
    instance = _engine(tmp_path, "open_circuit", threshold_full_sweep_min_call_seconds=0)
    instance._summary_circuit_breaker = breaker
    try:
        instance.compress(_sweep_messages(6), current_tokens=10_000)
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert telemetry["stop_reason"] == "summary_routes_unavailable"
        assert instance._dag.get_session_nodes("test-session") == []
    finally:
        instance.shutdown()


def test_sweep_stream_deadline_caps_host_deadline(monkeypatch):
    import contextlib
    import sys
    import types

    local = threading.local()
    fake_aux = types.ModuleType("agent.auxiliary_client")
    fake_aux._aux_stream_deadline = local

    @contextlib.contextmanager
    def aux_stream_deadline(deadline):
        previous = getattr(local, "value", None)
        local.value = deadline
        try:
            yield
        finally:
            local.value = previous

    fake_aux.aux_stream_deadline = aux_stream_deadline
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", fake_aux)
    local.value = 1_000.0
    with sweep_stream_deadline(100.0):
        assert local.value() == 100.0
    assert local.value == 1_000.0
    local.value = lambda: 50.0
    with sweep_stream_deadline(100.0):
        assert local.value() == 50.0
    local.value = None
    with sweep_stream_deadline(100.0):
        assert local.value() == 100.0


def test_min_call_floor_never_exceeds_call_timeout_or_sweep_budget(tmp_path, monkeypatch):
    with monkeypatch.context() as frozen:
        frozen.setattr(escalation_module.time, "monotonic", lambda: 0.0)
        # 25s left, 15s per-call timeout, 30s floor: the call fits its own timeout.
        assert _deadline_call_timeout(15.0, 25.0, 30.0) == 15.0
        with pytest.raises(SummaryDeadlineExhausted):
            _deadline_call_timeout(60.0, 25.0, 30.0)

    # Real clock from here on.
    short_budget = _engine(
        tmp_path, "short_budget", threshold_full_sweep_max_seconds=20.0,
        threshold_full_sweep_min_call_seconds=30.0,
    )
    short_timeout = _engine(
        tmp_path, "short_timeout", threshold_full_sweep_max_seconds=25.0,
        threshold_full_sweep_min_call_seconds=30.0, summary_timeout_ms=15_000,
    )
    try:
        assert short_budget._threshold_sweep_min_call_seconds() == 0.0
        assert short_timeout._threshold_sweep_min_call_seconds() == 15.0
        for instance in (short_budget, short_timeout):
            monkeypatch.setattr(
                instance, "_run_leaf_summary_request",
                lambda request, deadline=None, stop_check=None: _first_word_summary(request),
            )
            instance.compress(_sweep_messages(4), current_tokens=10_000)
            assert instance.get_status()["threshold_full_sweep"]["leaf_passes"] >= 1
    finally:
        short_budget.shutdown()
        short_timeout.shutdown()


def test_deadline_refusal_leaves_breaker_and_spend_guard_untouched(monkeypatch):
    breaker = SummaryCircuitBreaker(failure_threshold=1, cooldown_seconds=300)
    guard = SummarySpendGuard(max_calls=1, window_seconds=600.0)
    monkeypatch.setattr(escalation_module, "_call_llm_for_summary", lambda *a, **k: "x")
    with pytest.raises(SummaryDeadlineExhausted):
        summarize_with_escalation(
            text="source " * 200, source_tokens=400, token_budget=100,
            fallback_models=["fallback-a"], circuit_breaker=breaker, spend_guard=guard,
            deadline=time.monotonic() + 1.0, min_call_seconds=30.0,
        )
    assert breaker.allows("") and breaker.allows("fallback-a")
    assert guard.allows()


def test_extraction_runs_under_sweep_scope_and_is_skipped_when_no_call_fits(tmp_path, monkeypatch):

    scoped = []
    real_scope = sweep_call_scope

    def recording_scope(deadline, stop_check=None):
        scoped.append(deadline)
        return real_scope(deadline, stop_check)

    monkeypatch.setattr(engine_module, "sweep_call_scope", recording_scope)
    calls = []
    monkeypatch.setattr(
        engine_module, "extract_before_compaction",
        lambda **kwargs: calls.append(kwargs["timeout"]),
    )
    instance = _engine(
        tmp_path, "extraction", threshold_full_sweep_min_call_seconds=0,
        extraction_enabled=True,
    )
    monkeypatch.setattr(
        instance, "_run_leaf_summary_request",
        lambda request, deadline=None, stop_check=None: _first_word_summary(request),
    )
    try:
        instance.compress(_sweep_messages(4), current_tokens=10_000)
        assert calls, "extraction ran"
        assert scoped and all(isinstance(value, float) for value in scoped)
    finally:
        instance.shutdown()

    # No call fits the remaining budget: extraction is skipped, not started.
    calls.clear()
    clock = {"now": 0.0}
    monkeypatch.setattr(compaction_module.time, "monotonic", lambda: clock["now"])
    skip = _engine(
        tmp_path, "extraction_skip", threshold_full_sweep_min_call_seconds=30.0,
        threshold_full_sweep_max_seconds=100.0, extraction_enabled=True,
    )

    def slow_summary(request, deadline=None, stop_check=None):
        clock["now"] += 80.0  # leaves 20s, below the 30s floor
        return _first_word_summary(request)

    monkeypatch.setattr(skip, "_run_leaf_summary_request", slow_summary)
    try:
        skip.compress(_sweep_messages(6), current_tokens=10_000)
        assert len(calls) == 1  # only before the first (fitting) call
        assert skip.get_status()["threshold_full_sweep"]["stop_reason"] == "time_budget_exhausted"
    finally:
        skip.shutdown()


def test_mid_sweep_routes_unavailable_reports_partial(tmp_path, monkeypatch):
    calls = {"n": 0}

    def run_request(request, deadline=None, stop_check=None):
        calls["n"] += 1
        if calls["n"] >= 3:
            raise SummaryRoutesUnavailable("summary spend guard active")
        return _first_word_summary(request)

    instance = _engine(tmp_path, "routes_mid", threshold_full_sweep_min_call_seconds=0)
    monkeypatch.setattr(instance, "_run_leaf_summary_request", run_request)
    try:
        instance.compress(_sweep_messages(8), current_tokens=10_000)
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert telemetry["leaf_passes"] == 2
        assert telemetry["stop_reason"] == "summary_routes_unavailable"
        assert telemetry["status"] == "partial"
        assert len(instance._dag.get_session_nodes("test-session")) == 2  # no L3 fallback stored
    finally:
        instance.shutdown()


def test_spend_guard_refusal_raises_routes_unavailable_only_with_deadline(monkeypatch):
    monkeypatch.setattr(escalation_module, "_call_llm_for_summary", lambda *a, **k: "x")
    guard = SummarySpendGuard(max_calls=1, window_seconds=600.0)
    assert guard.try_record_call()
    with pytest.raises(SummaryRoutesUnavailable):
        summarize_with_escalation(
            text="source " * 200, source_tokens=400, token_budget=100,
            spend_guard=guard, deadline=time.monotonic() + 100, min_call_seconds=0,
        )
    # Without a deadline (ordinary compaction) the L3 fallback is kept.
    _summary, level = summarize_with_escalation(
        text="source " * 2000, source_tokens=4000, token_budget=100, spend_guard=guard,
    )
    assert level == 3


def test_outer_cancel_event_does_not_hide_sweep_deadline_stop(monkeypatch):
    fake_aux, protection = _fake_aux_with_protection(monkeypatch)
    host_event = threading.Event()
    protection.cancel_event = host_event
    with pytest.raises(SummaryDeadlineExhausted):
        with sweep_call_scope(time.monotonic() + 0.1):
            assert getattr(protection, "cancel_event", None) is None
            _streaming_call(protection, fake_aux.AuxiliaryExplicitCancellation, seconds=2.0)
    assert protection.cancel_event is host_event
    # A real host cancel is re-raised unchanged, not turned into a sweep stop.
    host_event.set()
    with pytest.raises(fake_aux.AuxiliaryExplicitCancellation):
        with sweep_call_scope(time.monotonic() + 10):
            _streaming_call(protection, fake_aux.AuxiliaryExplicitCancellation, seconds=2.0)


def test_sequential_rescue_attempts_count_against_pass_budget(tmp_path, monkeypatch):
    started = []

    def run_request(request, deadline=None, stop_check=None):
        started.append(request["message_count"])
        if request["message_count"] > 1:
            raise TimeoutError("provider read timed out")
        return _first_word_summary(request)

    instance = _engine(
        tmp_path, "seq_rescue_budget", threshold_full_sweep_min_call_seconds=0,
        threshold_full_sweep_max_passes=3,
    )
    _two_message_chunks(instance, monkeypatch)
    monkeypatch.setattr(instance, "_run_leaf_summary_request", run_request)
    try:
        instance.compress(_sweep_messages(12), current_tokens=10_000)
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert len(started) <= 3
        assert telemetry["stop_reason"] == "pass_budget_exhausted"
        assert telemetry["leaf_passes"] + telemetry["spent_calls"] <= 3
    finally:
        instance.shutdown()


def test_non_retry_worthy_error_with_full_lookahead_is_leaf_error_not_budget(tmp_path, monkeypatch):
    """Neon round 4: a fatal error must not be reported as pass_budget_exhausted."""
    def run_request(request, deadline=None, stop_check=None):
        if "fact-1 " in request["text"]:
            raise ValueError("fatal provider response")
        return _first_word_summary(request)

    instance = _engine(
        tmp_path, "fatal_full_lookahead",
        threshold_full_sweep_min_call_seconds=0, threshold_full_sweep_max_passes=4,
    )
    monkeypatch.setattr(instance, "_run_leaf_summary_request", run_request)
    try:
        instance.compress(_sweep_messages(10), current_tokens=10_000)
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert telemetry["leaf_passes"] == 1
        assert telemetry["stop_reason"] == "leaf_summary_error"
        assert telemetry["budget_exhausted"] is False
    finally:
        instance.shutdown()


def test_budget_capped_rescue_on_first_pass_stops_cleanly(tmp_path, monkeypatch):
    def run_request(request, deadline=None, stop_check=None):
        raise TimeoutError("provider read timed out")

    instance = _engine(
        tmp_path, "capped_first", threshold_full_sweep_min_call_seconds=0,
        threshold_full_sweep_max_passes=1,
    )
    _two_message_chunks(instance, monkeypatch)
    monkeypatch.setattr(instance, "_run_leaf_summary_request", run_request)
    try:
        instance.compress(_sweep_messages(6), current_tokens=10_000)
        telemetry = instance.get_status()["threshold_full_sweep"]
        assert telemetry["stop_reason"] == "pass_budget_exhausted"
        assert instance.get_status()["last_compression_status"] != "error"
    finally:
        instance.shutdown()


def test_old_host_without_cancel_check_keeps_host_cancel_event(monkeypatch):
    import contextlib
    import sys
    import types

    protection = threading.local()
    fake_aux = types.ModuleType("agent.auxiliary_client")
    fake_aux._aux_interrupt_protection = protection
    fake_aux._aux_stream_deadline = threading.local()

    @contextlib.contextmanager
    def aux_interrupt_protection(active=True):  # no cancel_check / cancel_event
        yield

    fake_aux.aux_interrupt_protection = aux_interrupt_protection
    monkeypatch.setitem(sys.modules, "agent.auxiliary_client", fake_aux)
    host_event = threading.Event()
    protection.cancel_event = host_event
    with sweep_call_scope(time.monotonic() + 10):
        assert protection.cancel_event is host_event
    assert protection.cancel_event is host_event
