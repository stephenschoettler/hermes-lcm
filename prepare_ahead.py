"""Write the summaries of the next threshold sweep while the chat still works.

A full chunk of old messages normally stays as it is until the compaction, so its summary can be
asked for before the chat reaches the threshold. This module makes such calls and keeps the answers
in memory, each under a hash of the complete request. The hook stores no message and no summary, and
it changes no request of the chat. ``compress()`` still stores the nodes and moves the frontier, in
order. It takes an answer only for exactly the same request, and what is missing is written during
the compaction.
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import json
import logging
import math
import sqlite3
import sys
import threading
import time
import weakref
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Collection, Dict, Iterator, List, Optional

from .compaction import _THRESHOLD_FULL_SWEEP_MAX_PASSES
from .config import live_switch
from .dag import SummaryNode
from .escalation import _normalized_focus_topic
from .ingest_protection import quarantine_suspicious_assistant_messages
from .tokens import count_messages_tokens

logger = logging.getLogger(__name__)

# Shares of the compaction threshold, measured with the last prompt that the provider counted.
_START_AT = 0.90  # full chunks
_CLOSE_REST_AT = 0.97  # the unfinished last chunk, so that its summary is ready in time too
_MIN_CLOSED_REST_TOKENS = 6_000
# A larger rest is worth a wait: every later request would carry it. 25,000 tokens in a chat that
# is compacted at 382,500.
_MAX_RAW_REST = 0.065
# A compaction that leaves less than this share free is followed by the next one within a few calls.
_MIN_ROOM = 0.10
# Summaries are condensed one sweep late. From this many times its target, the prefix cannot wait.
_CONDENSE_NOW_AT_TARGETS = 3
# A condensation asks for 40% of its source.
_CONDENSATION_SAVES = 0.6

# Nobody waits at a screen in these sessions. "a2a" holds the messages of another agent.
_NOBODY_WAITS = frozenset({"a2a", "batch", "cron", "curator", "kanban", "oneshot", "subagent", "tool", "webhook"})

_POLL_SECONDS = 0.25
_MAX_PLANS = 256

Answer = tuple[str, int]  # summary text, escalation level


class _Call:
    """One early request to the summary model."""

    def __init__(self, chat: str) -> None:
        self.chat = chat
        self.running = False  # False while it waits for a slot
        self.done = threading.Event()
        self.cancelled = threading.Event()
        self.answer: Optional[Answer] = None  # stays None when the model gave no summary
        self.taken = False  # whether a compaction has got the answer
        # Signs of life, for the compaction that waits for this call.
        self.outputs = 0
        self.prompt_seconds = 0.0

    def saw_output(self) -> None:
        self.outputs += 1

    def read_prompt(self, seconds: float) -> None:
        self.prompt_seconds += seconds


@dataclass
class _Plan:
    """What the next compaction of one chat has to know about the summaries that were asked for."""

    # First message of a chunk (its replay identity) -> messages, characters and tokens in the chunk.
    chunks: Dict[tuple, tuple[int, int, int]] = field(default_factory=dict)
    rest_closed: bool = False
    # Keys of the calls for those chunks.
    leaf_calls: Collection[str] = ()
    # Node ids, focus topic and key of each condensation.
    condensations: List[tuple[tuple[int, ...], Optional[str], str]] = field(default_factory=list)
    # Keys of the calls that the last sweep asked for or took over.
    sweep_calls: Collection[str] = ()

    def needed(self) -> set[str]:
        """Keys of the calls whose answers the next compaction takes."""
        return {*self.leaf_calls, *(key for *_, key in self.condensations)}


def request_key(request: Dict[str, Any]) -> str:
    """Name a summary request by everything that the model is asked."""
    # The prompt shows only the normalized start of the focus topic.
    seen = {**request, "focus_topic": _normalized_focus_topic(request["focus_topic"])}
    text = json.dumps(seen, sort_keys=True, default=str)
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def _characters(messages: List[Dict[str, Any]]) -> int:
    """Size of some messages, to see before each request whether they changed. Counting tokens takes long for images."""
    return sum(len(str(message.get("content"))) + len(str(message.get("tool_calls"))) for message in messages)


@contextlib.contextmanager
def _observed(call: _Call) -> Iterator[None]:
    """Run a model call so that it can be cancelled and reports its signs of life."""
    hooks: list[Any] = []
    # An older host lacks some of these hooks, or its interrupt protection takes no cancel event.
    with contextlib.suppress(ImportError, TypeError):
        from agent.auxiliary_client import aux_interrupt_protection, aux_progress_hook

        hooks += [aux_interrupt_protection(cancel_event=call.cancelled), aux_progress_hook(call.saw_output)]
    with contextlib.suppress(ImportError):
        from agent.local_prompt_progress import prompt_reading_hook

        hooks.append(prompt_reading_hook(call.read_prompt))
    # The copied context also names the running turn, whose telemetry scopes must close last-in, first-out.
    # A call beside the turn would open its own scopes between them, and none of those could close in order.
    with contextlib.suppress(ImportError):
        from agent.relay_runtime import managed_callback_guard

        hooks.append(managed_callback_guard())
    with contextlib.ExitStack() as scope:
        for hook in hooks:
            scope.enter_context(hook)
        yield


def _host_link(call: _Call) -> Callable[[], None]:
    """Return what a compaction runs while it waits for a call of another thread.

    The host then sees the wait as it sees a call on this thread. Output and prompt reading hold its
    time limits open. Its Stop ends the wait, and so does a time limit that it has enforced.
    """
    reading_hook = None
    with contextlib.suppress(ImportError):
        from agent.local_prompt_progress import current_prompt_reading_hook

        reading_hook = current_prompt_reading_hook()
    try:
        from agent.auxiliary_client import (
            AuxiliaryExplicitCancellation,
            _capture_aux_cancel_check,
            _captured_aux_cancel_requested,
            _notify_aux_progress,
        )
    except ImportError:  # an older host
        return lambda: None
    cancel_check = _capture_aux_cancel_check()
    outputs, prompt_seconds = call.outputs, call.prompt_seconds

    def check() -> None:
        nonlocal outputs, prompt_seconds
        if cancel_check is not None and _captured_aux_cancel_requested(cancel_check):
            raise AuxiliaryExplicitCancellation()
        now_outputs, now_seconds = call.outputs, call.prompt_seconds
        if now_outputs != outputs:
            outputs = now_outputs
            _notify_aux_progress()
        if now_seconds > prompt_seconds and reading_hook is not None:
            reading_hook(now_seconds - prompt_seconds)
        prompt_seconds = now_seconds

    return check


class PreparedSummaries:
    """Early summary calls and their answers, shared by the engines of one LCM database."""

    def __init__(self, *, slots: int = 4, keep: int = 64) -> None:
        self._slots = threading.BoundedSemaphore(slots)
        self._keep = keep
        self._lock = threading.Lock()
        self._calls: OrderedDict[str, _Call] = OrderedDict()
        self._plans: OrderedDict[str, _Plan] = OrderedDict()

    def plan(self, chat: str) -> _Plan:
        with self._lock:
            plan = self._plans.setdefault(chat, _Plan())
            self._plans.move_to_end(chat)
            while len(self._plans) > _MAX_PLANS:
                self._plans.popitem(last=False)
            return plan

    def start(self, key: str, chat: str, ask: Callable[[], Answer], *, retry: bool = False) -> None:
        """Ask in the background. A known request is not asked again, except a failed one with ``retry``."""
        with self._lock:
            known = self._calls.get(key)
            if known is not None:
                self._calls.move_to_end(key)
                if not retry or known.answer is not None or not known.done.is_set():
                    return
            elif not self._drop_extra(coming=1):
                return
            call = self._calls[key] = _Call(chat)
        # The context carries the profile, so that the call uses its account and settings.
        run = contextvars.copy_context().run
        threading.Thread(target=run, args=(self._write, call, ask), name="lcm-early-summary", daemon=True).start()

    def _drop_extra(self, *, coming: int = 0) -> bool:
        """Drop the oldest answers beyond the limit. The caller holds the lock.

        An answer that a chat needs does not count until a compaction has taken it. A quiet chat can do
        that hours later, so busy ones must not push it out. Returns whether the ``coming`` calls fit.
        """
        needed = set().union(*(plan.needed() for plan in self._plans.values()))
        others = [key for key, call in self._calls.items() if call.taken or key not in needed]
        extra = max(0, len(others) + coming - self._keep)
        finished = [key for key in others if self._calls[key].done.is_set()]
        for key in finished[:extra]:
            del self._calls[key]
        return extra <= len(finished)

    def _write(self, call: _Call, ask: Callable[[], Answer]) -> None:
        try:
            with self._slots:
                with self._lock:
                    if call.cancelled.is_set():
                        return
                    call.running = True
                started = time.monotonic()
                with _observed(call):
                    text, level = ask()
            seconds = time.monotonic() - started
            if level < 3:
                call.answer = (text, level)
                logger.info("LCM early summary ready after %.1fs (level %d, %d chars)", seconds, level, len(text))
            else:  # a raw cut; compress() decides itself whether it needs one
                logger.info("LCM early summary failed after %.1fs", seconds)
        except BaseException as exc:
            # The host cancels with a BaseException, which must not reach the thread's excepthook.
            logger.info("LCM early summary stopped: %s", exc)
        finally:
            call.done.set()

    def is_ready(self, key: str) -> bool:
        with self._lock:
            call = self._calls.get(key)
            return call is not None and call.answer is not None

    def is_asked(self, key: str) -> bool:
        """Whether the answer is there or still on its way."""
        with self._lock:
            call = self._calls.get(key)
            return call is not None and (call.answer is not None or not call.done.is_set())

    def any_unfinished(self, keys: Collection[str]) -> bool:
        with self._lock:
            return any(key in self._calls and not self._calls[key].done.is_set() for key in keys)

    def take(self, key: str, deadline: float = math.inf) -> Optional[Answer]:
        """Return the answer to exactly this request, or None when the caller has to ask the model.

        A call that is still being written is waited for, because a new one would take longer. At the
        deadline the wait ends, and the call goes on.
        """
        with self._lock:
            call = self._calls.get(key)
            if call is not None and not call.running and not call.done.is_set():
                # All slots are busy, maybe with other chats. The caller is faster on its own.
                call.cancelled.set()
                del self._calls[key]
                call = None
        if call is None:
            return None
        check = _host_link(call)
        while not call.done.wait(max(0.0, min(_POLL_SECONDS, deadline - time.monotonic()))):
            check()
            if time.monotonic() >= deadline:
                raise TimeoutError("threshold full sweep time budget exhausted")
        check()
        with self._lock:
            call.taken = True
            self._drop_extra()
        return call.answer

    def stop(self, keys: Collection[str]) -> None:
        """Stop those of these calls that are unfinished."""
        with self._lock:
            for key in keys:
                call = self._calls.get(key)
                if call is not None and not call.done.is_set():
                    call.cancelled.set()
                    del self._calls[key]

    def cancel(self, chat: Optional[str] = None, *, keep: Collection[str] = ()) -> None:
        """Stop the unfinished calls of one chat, or of all chats, and drop answers beyond the limit."""
        with self._lock:
            keys = [key for key, call in self._calls.items() if key not in keep and chat in (None, call.chat)]
        self.stop(keys)
        with self._lock:
            self._drop_extra()

    def forget(self, chat: str) -> None:
        """The chat was reset: nothing that it asked for is needed again."""
        with self._lock:
            self._plans.pop(chat, None)
        self.cancel(chat)


_BY_DATABASE: weakref.WeakValueDictionary[str, PreparedSummaries] = weakref.WeakValueDictionary()
_BY_DATABASE_LOCK = threading.Lock()


def prepared_summaries(db_path: str | Path) -> PreparedSummaries:
    """Return the early summaries of one database.

    The engines of a process share them: the host can compact a chat with another engine than the
    one that asked. They go when the last engine of the database does.
    """
    key = str(Path(db_path).resolve())
    with _BY_DATABASE_LOCK:
        prepared = _BY_DATABASE.get(key)
        if prepared is None:
            prepared = _BY_DATABASE[key] = PreparedSummaries()
        return prepared


def _session_source(state_db: Path, session_id: str) -> Optional[str]:
    """Return where the host says that a session comes from, or None when it does not know the session."""
    with contextlib.closing(sqlite3.connect(f"{state_db.resolve().as_uri()}?mode=ro", uri=True, timeout=1)) as db:
        row = db.execute("SELECT source FROM sessions WHERE id = ?", (session_id,)).fetchone()
    return row[0] if row else None


class PrepareAheadMixin:
    """The engine's side: which summaries the next sweep needs, and what it does with them."""

    def select_context(
        self,
        request_messages: List[Dict[str, Any]],
        *,
        conversation_messages: Optional[List[Dict[str, Any]]] = None,
        incoming_message: Optional[Dict[str, Any]] = None,
        budget_tokens: int = 0,
    ) -> None:
        """Host hook before each model request. It starts summaries and leaves the request as it is.

        The conversation can still hold messages that the host takes back later, for example a
        reminder to itself. So nothing is stored here.
        """
        try:
            if (
                conversation_messages
                and 0 < self.threshold_tokens * _START_AT <= self.last_prompt_tokens
                and self._prepares_ahead()
                # Hermes can compact the chat in the background during this turn. Calls with the focus of
                # a new message would stop those that the compaction waits for.
                and not self._prepared.any_unfinished(self._early_plan().sweep_calls)
            ):
                self._start_early_leaves(self._as_compress_reads_it(conversation_messages))
        except Exception:
            logger.warning("LCM could not start early summaries", exc_info=True)

    def _prepares_ahead(self) -> bool:
        """Whether this chat gets its summaries early."""
        return bool(
            live_switch("prepare_ahead_enabled", self._config, self._hermes_home)
            and self._config.threshold_full_sweep_enabled
            and self._session_id
            and not self._bypasses_lcm_context_management()
            and self._is_attended_chat()
            and not self._holds_text_back()
        )

    def _as_compress_reads_it(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """These messages without broken answers and secrets, as compress() gets them. It stores nothing.

        The order matters. LCM knows a broken answer by its length and its words, and both can be
        different without the secrets.
        """
        messages = quarantine_suspicious_assistant_messages(
            messages,
            self._config,
            self._hermes_home,
            self._session_id,
            externalize=[False] * len(messages),
            prefer_existing_externalized=[True] * len(messages),
        )
        return self._redact_active_replay_messages(messages)

    def _holds_text_back(self) -> bool:
        """Whether LCM may keep more of this chat out of its summaries. Only compress() knows what.

        With large-output externalization, a summary gets a reference instead of a large text. What a
        pattern has ignored stays out after the pattern is gone, and so do the replies to it.
        """
        if self._config.large_output_externalization_enabled or self._config.ignore_message_patterns:
            return True
        keys = [*self._ignored_placeholder_metadata_keys(), *self._ignored_dependent_reply_metadata_keys()]
        try:
            return any(self._store.read_metadata_json(key) for key in keys)
        except Exception:
            logger.debug("LCM cannot tell what was ignored in session %s", self._session_id, exc_info=True)
            return True

    def _is_attended_chat(self) -> bool:
        """Whether a person waits in this session. An unattended run loses nothing by waiting itself."""
        chat = (self._hermes_home, self._session_id)
        known, attended = self._attended_chat
        if known != chat:
            try:
                source = _session_source(self._state_db_path(), self._session_id)
            except Exception:
                logger.debug("LCM cannot tell where session %s comes from", self._session_id, exc_info=True)
                source = None
            if source is None:
                return False
            attended = source not in _NOBODY_WAITS
            self._attended_chat = (chat, attended)
        return attended

    def _early_chat(self) -> str:
        return self._conversation_id or self._session_id

    def _early_plan(self) -> _Plan:
        return self._prepared.plan(self._early_chat())

    def _early_chunk(self, messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Return the chunk that opens these messages if its summary was asked for early, else nothing."""
        if not messages:
            return []
        length, characters, _ = self._early_plan().chunks.get(self._message_replay_identity(messages[0]), (0, 0, 0))
        chunk = messages[:length]
        if len(chunk) < length or _characters(chunk) != characters:
            return []
        # The history can have changed since. A tool result must still stay with its call.
        if length < len(messages) and messages[length].get("role") == "tool":
            return []
        return chunk

    def _whole_chunk(self, messages: List[Dict[str, Any]], limit: int) -> List[Dict[str, Any]]:
        """Select the chunk that opens these messages, with all results of its tool calls, even above the limit.

        A sweep can end after any chunk. The chat then drops a result whose call is gone, before a
        summary has seen it.
        """
        end = len(self._select_oldest_leaf_chunk(messages, limit))
        while end < len(messages) and messages[end].get("role") == "tool":
            end += 1
        return messages[:end]

    def _start_early_leaves(self, messages: List[Dict[str, Any]], *, sweeping: bool = False) -> None:
        """Ask for the summary of each chunk that the next sweep will select.

        With ``sweeping``, that sweep starts now. What is still missing is then written at the same
        time, except a summary that the sweep gets to without a wait: it writes that one itself.
        """
        prepared, plan, chat = self._prepared, self._early_plan(), self._early_chat()
        limit = self._working_leaf_chunk_tokens(sys.maxsize)
        start, end = self._leading_anchor_count(messages), self._fresh_tail_start(messages)
        keys: list[str] = []
        while start < end and len(keys) < _THRESHOLD_FULL_SWEEP_MAX_PASSES:
            if self._is_replayed_context_scaffold_message(messages[start]):
                start += 1
                continue
            known = self._early_chunk(messages[start:])
            chunk = known or self._whole_chunk(messages[start:], limit)
            if start + len(chunk) > end:
                # It reaches into the fresh tail, so newer messages can still join it.
                known, chunk = [], messages[start:end]
                rest_tokens = count_messages_tokens(chunk)
                if sweeping:
                    # A short rest is only written while the sweep has to wait anyway.
                    close = self._rest_is_large(rest_tokens) or not all(map(prepared.is_ready, keys))
                else:
                    close = not plan.rest_closed and self.last_prompt_tokens >= self.threshold_tokens * _CLOSE_REST_AT
                if not close or rest_tokens < _MIN_CLOSED_REST_TOKENS:
                    break
                plan.rest_closed = True
            identity = self._message_replay_identity(chunk[0])
            size = plan.chunks.get(identity) if known else None
            if size is None:  # also when a compaction in the background has just emptied the plan
                size = plan.chunks[identity] = (len(chunk), _characters(chunk), count_messages_tokens(chunk))
            focus_topic = self._derive_auto_focus_topic(messages[start:])
            request = self._leaf_request(chunk, focus_topic, source_tokens=size[2])
            key = request_key(request)
            if not sweeping or prepared.is_asked(key) or not all(map(prepared.is_ready, keys)):
                prepared.start(key, chat, self._early_call(request), retry=sweeping)
            keys.append(key)
            start += len(chunk)
        # A new message from the user changes the focus, and so every request. Calls for the old
        # requests would only hold the slots.
        plan.leaf_calls = keys
        wanted = plan.needed()
        prepared.cancel(chat, keep=wanted)
        if sweeping:
            self._sweep_calls = plan.sweep_calls = wanted

    def _stop_sweep_calls(self) -> None:
        """End what a stopped sweep asked for. Without this, only its wait would end."""
        self._prepared.stop(self._sweep_calls)

    def _rest_is_large(self, tokens: int) -> bool:
        return tokens >= self.threshold_tokens * _MAX_RAW_REST

    def _rest_can_stay_raw(
        self,
        rest: List[Dict[str, Any]],
        *,
        before: List[Dict[str, Any]],
        after: List[Dict[str, Any]],
        prompt_tokens: int,
    ) -> bool:
        """Whether a sweep can end before the last messages outside the fresh tail.

        Where that backlog ends is only known now, so its last summary cannot be ready. A short end
        is not worth a wait. It stays as it is and opens the first chunk of the next sweep, unless
        the chat would then be nearly full again.

        ``prompt_tokens``, the size before the sweep, comes from the provider. LCM's own counts are
        often lower, and far higher with images. So only the ratio of two of them is used.
        """
        # The host can join a user message onto the summaries before it. The next sweep would then drop
        # it together with them. And a tool result does not stay in a chat without its call.
        if rest[0].get("role") != "assistant":
            return False
        if self._early_chunk(rest) or self._rest_is_large(count_messages_tokens(rest)):
            return False
        left = (count_messages_tokens(after) + self._summary_frontier_tokens()) / max(1, count_messages_tokens(before))
        return prompt_tokens * left <= self.threshold_tokens * (1 - _MIN_ROOM)

    def _end_early_sweep(self, target_tokens: int, focus_topic: Optional[str], *, drained: bool) -> tuple[int, bool]:
        """Store the condensations that are ready and start the next ones.

        A sweep that has not ``drained`` the backlog ran into a limit or an error. The next one then
        still needs the leaf calls.

        Returns how many were stored, and whether the rest of the condensation can wait for the next sweep.
        """
        prepared, plan, chat = self._prepared, self._early_plan(), self._early_chat()
        stored = self._store_early_condensations()
        later = self._summary_frontier_tokens() < _CONDENSE_NOW_AT_TARGETS * target_tokens
        if later:
            self._start_early_condensations(target_tokens, focus_topic)
        if drained:
            plan.chunks, plan.leaf_calls, plan.rest_closed = {}, (), False
        prepared.cancel(chat, keep=plan.needed())
        return stored, later

    def _store_early_condensations(self) -> int:
        prepared, plan = self._prepared, self._early_plan()
        frontier = {node.node_id: node for node in self._summary_frontier_nodes()}
        stored = 0
        unfinished = []
        for node_ids, focus_topic, key in plan.condensations:
            nodes = [frontier[node_id] for node_id in node_ids if node_id in frontier]
            if len(nodes) < len(node_ids) or request_key(self._condensation_request(nodes, focus_topic)) != key:
                continue  # another compaction has condensed them, or the settings have changed
            answer = prepared.take(key) if prepared.is_ready(key) else None
            if answer is not None:
                try:
                    self._condense_summary_nodes(nodes, focus_topic=focus_topic, answer=answer)
                    stored += 1
                except Exception:
                    logger.warning("LCM could not store an early condensation", exc_info=True)
            elif prepared.is_asked(key):
                unfinished.append((node_ids, focus_topic, key))
        plan.condensations = unfinished
        return stored

    def _start_early_condensations(self, target_tokens: int, focus_topic: Optional[str]) -> None:
        """Write what a sweep would condense now, for the next sweep to store."""
        prepared, plan, chat = self._prepared, self._early_plan(), self._early_chat()
        busy = {node_id for node_ids, *_ in plan.condensations for node_id in node_ids}
        frontier = self._summary_frontier_nodes()
        tokens = sum(
            node.token_count * (1 - _CONDENSATION_SAVES if node.node_id in busy else 1) for node in frontier
        )
        while tokens > target_tokens:
            group: List[SummaryNode] = self._select_threshold_sweep_condensation_group(
                [node for node in frontier if node.node_id not in busy]
            )
            if not group:
                return
            request = self._condensation_request(group, focus_topic)
            key = request_key(request)
            prepared.start(key, chat, self._early_call(request))
            node_ids = tuple(node.node_id for node in group)
            plan.condensations.append((node_ids, focus_topic, key))
            busy.update(node_ids)
            tokens -= _CONDENSATION_SAVES * request["source_tokens"]
