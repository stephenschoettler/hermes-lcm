"""Ingest-cursor reconciliation and replay-identity for the LCM engine (WS5 Seam 4).

The ``ReconcileMixin`` holds the machinery that reconciles the persisted store
tail against the active message list after a process restart, plus the stable
replay-identity primitives it relies on. These methods were lifted verbatim out
of ``LCMEngine`` and continue to run bound to the engine instance (``self`` is
the ``LCMEngine``), so they read the engine's runtime state (``_store``,
``_session_id``, ``_config``, ``_ingest_cursor`` is written by the engine from
the value these return) and call back into engine helpers through normal
attribute lookup. ``LCMEngine`` mixes this in, so no call site and no test
changes.

``_PRESERVED_OBJECTIVE_CONTEXT_PREFIX`` lives here (used by the reconciliation
scan) and is re-exported to ``engine.py``; the two tool-call-identity
staticmethods reference the mixin class directly rather than ``LCMEngine`` to
avoid an import cycle (staticmethod resolution is identical).
"""

from __future__ import annotations

import bisect
import hashlib
import json
import re
import sqlite3
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence

from .externalize import (
    extract_externalized_ref,
    externalized_tool_result_has_persisted_output_marker,
    find_externalized_tool_result_content_for_call,
    load_externalized_payload,
)
from .ingest_protection import (
    _add_inline_persisted_output_generation_metadata,
    _add_inline_persisted_output_identity_metadata,
    _expected_persisted_output_chars,
    _has_inline_persisted_output_generation_metadata,
    _has_lossy_sensitive_redaction,
    _is_hermes_persisted_output_marker,
    _json_has_duplicate_object_keys,
    _persisted_output_marker_identity_digest,
    _persisted_output_saved_path,
    recover_hermes_persisted_output_with_file_stat,
    redact_sensitive_value,
)
from .message_content import normalize_content_value, text_content_for_pattern_matching
from .sanitize import _clean_active_assistant_message
from .store import _normalize_observed_at

import logging

logger = logging.getLogger(__name__)

_PRESERVED_OBJECTIVE_CONTEXT_PREFIX = "[Current user objective preserved from compacted history]"

# A short rebound batch is indistinguishable from a deliberate delta that
# legitimately repeats durable content (a "retry" turn, a fresh singleton
# quirk).  The engine's existing contract preserves those, so the multiset
# replay dedup only takes over once the incoming batch is large enough to be a
# transcript rebuild rather than a delta.  Between the two sizes, a batch that
# repeats a provider id is a retry sequence, not a plain transcript replay, and
# keeps the legacy path so the retry is preserved.
_MULTISET_REPLAY_MIN_MESSAGES = 8
_MULTISET_REPLAY_SHORT_MIN_MESSAGES = 4


@dataclass
class _ProviderIdCopies:
    """Stored occurrences of one provider id (tool call id / assistant call id).

    Occurrences are counted, not listed: a session may reuse one id for
    thousands of rows, and a per-row copy of the occurrence list makes the
    whole classification quadratic.  ``timed`` keeps one counter per host
    occurrence time (an exact lookup); ``untimed_at`` keeps the LCM write times
    of the copies that carry no host time, in ascending order, so the bounded
    fallback match is a bisect instead of a scan.
    """

    timed: dict[float, int] = field(default_factory=dict)
    untimed_at: list[float] = field(default_factory=list)

    def add(self, observed_at: float | None, ingested_at: float) -> None:
        if observed_at is None:
            self.untimed_at.append(ingested_at)
        else:
            self.timed[observed_at] = self.timed.get(observed_at, 0) + 1

    def sort(self) -> None:
        self.untimed_at.sort()


def _host_occurrence_time(msg: Dict[str, Any], *, stored_row: bool = False) -> float | None:
    """Host observation time for one occurrence, when the host supplied one.

    A stored row only proves a host time when the store recorded the host
    timestamp as its source; LCM write time (``ingested_at``) and legacy rows
    without a source must never be used to tell two occurrences apart.  On the
    incoming side the host passes the source time as ``timestamp``.
    """
    if stored_row:
        if msg.get("observed_at_source") != "host_message_timestamp":
            return None
        return _normalize_observed_at(msg.get("observed_at"))
    return _normalize_observed_at(msg.get("timestamp"))


class ReconcileMixin:
    @staticmethod
    def _canonicalize_tool_call_identity_value(value: Any) -> Any:
        if isinstance(value, dict):
            return {
                key: ReconcileMixin._canonicalize_tool_call_identity_value(val)
                for key, val in value.items()
            }
        if isinstance(value, list):
            return [ReconcileMixin._canonicalize_tool_call_identity_value(item) for item in value]
        if isinstance(value, str):
            stripped = value.strip()
            if stripped and stripped[0] in "[{":
                if _json_has_duplicate_object_keys(value):
                    return value
                try:
                    parsed = json.loads(value)
                except (TypeError, ValueError, json.JSONDecodeError):
                    return value
                if isinstance(parsed, (dict, list)):
                    canonical = ReconcileMixin._canonicalize_tool_call_identity_value(parsed)
                    return json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
            return value
        return value

    @staticmethod
    def _stable_tool_calls_identity(tool_calls: Any) -> str:
        if not tool_calls:
            return ""
        try:
            canonical = ReconcileMixin._canonicalize_tool_call_identity_value(tool_calls)
            return json.dumps(canonical, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        except (TypeError, ValueError):
            return str(tool_calls)

    def _has_durable_persisted_output_replay_identity(self, msg: Dict[str, Any]) -> bool:
        role = str(msg.get("role") or "unknown")
        content = normalize_content_value(msg.get("content")) or ""
        if role != "tool" or not _is_hermes_persisted_output_marker(content):
            return False
        expected_chars = _expected_persisted_output_chars(content)
        persisted_output_source_path = _persisted_output_saved_path(content)
        persisted_output_preview_sha256, allow_redacted_preview_match = self._persisted_output_marker_replay_proof(content)
        if (
            expected_chars is None
            or not persisted_output_source_path
            or not persisted_output_preview_sha256
        ):
            return False
        recovered_with_stat = recover_hermes_persisted_output_with_file_stat(content)
        if recovered_with_stat is None:
            return False
        require_live_file_freshness = True
        durable_content = find_externalized_tool_result_content_for_call(
            tool_call_id=str(msg.get("tool_call_id") or "").strip(),
            session_id=str(msg.get("session_id") or self._session_id or ""),
            expected_chars=expected_chars,
            persisted_output_source_path=persisted_output_source_path,
            persisted_output_preview_sha256=persisted_output_preview_sha256,
            require_persisted_output_file_not_newer=require_live_file_freshness,
            allow_redacted_preview_match=allow_redacted_preview_match,
            config=self._config,
            hermes_home=self._hermes_home,
        )
        if durable_content is None:
            return False
        if recovered_with_stat is not None:
            recovered_content, _file_stat = recovered_with_stat
            if not self._recovered_content_matches_durable_identity(recovered_content, durable_content):
                return False
        return True

    def _message_replay_identity(self, msg: Dict[str, Any], *, stored_row: bool = False) -> tuple[str, str, str, str]:
        role = str(msg.get("role") or "unknown")
        content = normalize_content_value(msg.get("content")) or ""
        if (
            role == "tool"
            and _is_hermes_persisted_output_marker(content)
            and bool(getattr(self._config, "large_output_externalization_enabled", True))
        ):
            expected_chars = _expected_persisted_output_chars(content)
            persisted_output_source_path = _persisted_output_saved_path(content)
            persisted_output_preview_sha256, allow_redacted_preview_match = self._persisted_output_marker_replay_proof(content)
            durable_content = None
            recovered_with_stat = recover_hermes_persisted_output_with_file_stat(content) if not stored_row else None
            recovered_content = recovered_with_stat[0] if recovered_with_stat is not None else None
            recovered_identity_content = None
            if recovered_content is not None:
                recovered_identity_content = normalize_content_value(
                    redact_sensitive_value(
                        recovered_content,
                        self._config,
                        parse_json_strings=False,
                    )
                )
            require_live_file_freshness = recovered_with_stat is not None

            def live_file_generation_identity() -> str:
                try:
                    live_stat = Path(str(persisted_output_source_path)).stat()
                    return (
                        "[LCM persisted-output live file: "
                        f"path={persisted_output_source_path}; "
                        f"mtime_ns={live_stat.st_mtime_ns}; "
                        f"chars={expected_chars}]"
                    )
                except OSError:
                    return (
                        "[LCM persisted-output live file: "
                        f"path={persisted_output_source_path}; "
                        f"chars={expected_chars}]"
                    )

            if (
                not stored_row
                and expected_chars is not None
                and persisted_output_source_path
                and persisted_output_preview_sha256
                and recovered_with_stat is not None
            ):
                durable_content = find_externalized_tool_result_content_for_call(
                    tool_call_id=str(msg.get("tool_call_id") or "").strip(),
                    session_id=str(msg.get("session_id") or self._session_id or ""),
                    expected_chars=expected_chars,
                    persisted_output_source_path=persisted_output_source_path,
                    persisted_output_preview_sha256=persisted_output_preview_sha256,
                    require_persisted_output_file_not_newer=require_live_file_freshness,
                    allow_redacted_preview_match=allow_redacted_preview_match,
                    config=self._config,
                    hermes_home=self._hermes_home,
                )
            if durable_content is not None and (
                recovered_content is None or self._recovered_content_matches_durable_identity(recovered_content, durable_content)
            ):
                content = durable_content
            elif recovered_content is not None:
                stale_durable_content = find_externalized_tool_result_content_for_call(
                    tool_call_id=str(msg.get("tool_call_id") or "").strip(),
                    session_id=str(msg.get("session_id") or self._session_id or ""),
                    expected_chars=expected_chars,
                    persisted_output_source_path=persisted_output_source_path,
                    persisted_output_preview_sha256=persisted_output_preview_sha256,
                    allow_redacted_preview_match=allow_redacted_preview_match,
                    config=self._config,
                    hermes_home=self._hermes_home,
                )
                if (
                    stale_durable_content is not None
                    and self._recovered_content_matches_durable_identity(recovered_content, stale_durable_content)
                    and not _has_lossy_sensitive_redaction(stale_durable_content)
                    and not _has_lossy_sensitive_redaction(recovered_identity_content)
                ):
                    content = stale_durable_content
                elif stale_durable_content is not None:
                    content = live_file_generation_identity()
                elif recovered_with_stat is not None:
                    content = _add_inline_persisted_output_generation_metadata(
                        _add_inline_persisted_output_identity_metadata(
                            content,
                            _persisted_output_marker_identity_digest(content),
                        ),
                        recovered_with_stat[1],
                    )
                elif recovered_identity_content is not None:
                    content = recovered_identity_content
        tool_calls = msg.get("tool_calls")
        if stored_row:
            session_id = str(msg.get("session_id") or self._session_id or "")
            content = self._restore_ingest_payload_placeholders_in_content_identity(
                content,
                session_id=session_id,
            )
            tool_calls = self._restore_ingest_payload_placeholders_in_value(tool_calls, session_id=session_id)
        ref = extract_externalized_ref(content)
        if ref and "quarantined_assistant_output" not in content:
            payload = load_externalized_payload(
                ref,
                config=self._config,
                hermes_home=self._hermes_home,
            )
            if payload is not None and isinstance(payload.get("content"), str):
                content = payload["content"]
        tool_calls_identity = self._stable_tool_calls_identity(tool_calls)
        return (
            role,
            content,
            str(msg.get("tool_call_id") or "").strip(),
            tool_calls_identity,
        )

    @staticmethod
    def _matches_store_tail_suffix(
        stored_tail: list[tuple[str, str, str, str]],
        candidate_prefix: list[tuple[str, str, str, str]],
    ) -> bool:
        if not candidate_prefix:
            return True
        if len(candidate_prefix) > len(stored_tail):
            return False
        return stored_tail[-len(candidate_prefix) :] == candidate_prefix

    @staticmethod
    def _strip_inline_persisted_output_generation_identity(
        identity: tuple[str, str, str, str],
    ) -> tuple[str, str, str, str]:
        role, content, tool_call_id, tool_calls = identity
        if role != "tool" or not isinstance(content, str):
            return identity
        stripped = re.sub(
            r"\n?\[LCM persisted-output file generation: "
            r"size=\d+; mtime_ns=\d+; ctime_ns=\d+\]\n?(?=</persisted-output>)",
            "\n",
            content,
        )
        return (role, stripped, tool_call_id, tool_calls)

    def _stored_row_has_durable_persisted_output_marker(self, row: Dict[str, Any]) -> bool:
        if str(row.get("role") or "") != "tool":
            return False
        content = normalize_content_value(row.get("content")) or ""
        ref = extract_externalized_ref(content)
        if not ref:
            return False
        return externalized_tool_result_has_persisted_output_marker(
            ref,
            config=self._config,
            hermes_home=self._hermes_home,
        )

    @staticmethod
    def _persisted_output_durable_wildcard_identity(
        identity: tuple[str, str, str, str],
    ) -> tuple[str, str, str, str]:
        role, _content, tool_call_id, tool_calls = identity
        return (role, "[LCM persisted-output durable replay]", tool_call_id, tool_calls)

    def _matches_persisted_output_durable_full_replay(
        self,
        candidate_messages: list[Dict[str, Any]],
        candidate_prefix: list[tuple[str, str, str, str]],
        stored_tail: list[tuple[str, str, str, str]],
        stored_tail_rows: list[Dict[str, Any]] | None,
    ) -> bool:
        if not stored_tail_rows or len(candidate_prefix) != len(stored_tail) or len(candidate_messages) != len(candidate_prefix):
            return False
        transformed_candidate: list[tuple[str, str, str, str]] = []
        transformed_stored: list[tuple[str, str, str, str]] = []
        saw_persisted_output = False
        for candidate_msg, candidate_identity, stored_identity, stored_row in zip(
            candidate_messages,
            candidate_prefix,
            stored_tail,
            stored_tail_rows,
        ):
            candidate_content = normalize_content_value(candidate_msg.get("content")) or ""
            candidate_is_persisted_marker = (
                str(candidate_msg.get("role") or "") == "tool"
                and _is_hermes_persisted_output_marker(candidate_content)
            )
            stored_is_persisted_output = self._stored_row_has_durable_persisted_output_marker(stored_row)
            if candidate_is_persisted_marker or stored_is_persisted_output:
                if (
                    not candidate_is_persisted_marker
                    or not stored_is_persisted_output
                    or not self._has_durable_persisted_output_replay_identity(candidate_msg)
                ):
                    return False
                saw_persisted_output = True
                transformed_candidate.append(self._persisted_output_durable_wildcard_identity(candidate_identity))
                transformed_stored.append(self._persisted_output_durable_wildcard_identity(stored_identity))
                continue
            transformed_candidate.append(candidate_identity)
            transformed_stored.append(stored_identity)
        return saw_persisted_output and transformed_candidate == transformed_stored

    @classmethod
    def _identity_content_for_active_cleanup(cls, content: str) -> Any:
        """Decode canonical stored JSON content before active-cleanup checks.

        Structured assistant content is persisted as deterministic JSON. Active
        replay cleanup sees the original list/dict shape, so restart
        reconciliation has to decode the stored identity before deciding whether
        a durable assistant row could be absent from sanitized active context.
        """
        if not isinstance(content, str):
            return content
        try:
            decoded = json.loads(content)
        except (TypeError, ValueError, json.JSONDecodeError):
            return content
        if isinstance(decoded, (list, dict)) and normalize_content_value(decoded) == content:
            return decoded
        return content

    @classmethod
    def _active_cleanup_replay_identity(
        cls,
        identity: tuple[str, str, str, str],
    ) -> tuple[str, str, str, str] | None:
        role, content, tool_call_id, tool_calls = identity
        if role != "assistant":
            return identity
        msg: dict[str, Any] = {
            "role": role,
            "content": cls._identity_content_for_active_cleanup(content),
        }
        if tool_calls:
            try:
                decoded_tool_calls = json.loads(tool_calls)
            except (TypeError, ValueError, json.JSONDecodeError):
                decoded_tool_calls = tool_calls
            msg["tool_calls"] = decoded_tool_calls
        cleaned = _clean_active_assistant_message(msg)
        if cleaned is None:
            return None
        return (
            role,
            normalize_content_value(cleaned.get("content")) or "",
            tool_call_id,
            tool_calls,
        )

    @staticmethod
    def _is_quarantined_assistant_replay_identity(identity: tuple[str, str, str, str]) -> bool:
        role, content, _tool_call_id, _tool_calls = identity
        if role != "assistant":
            return False
        text = str(content or "").strip()
        return bool(
            re.fullmatch(
                r"\[Externalized LCM ingest payload: assistant output quarantined; "
                r"kind=quarantined_assistant_output; "
                r"reason=[A-Za-z0-9_.:/-]+; "
                r"field=[A-Za-z0-9_.:/<>\[\]-]+; "
                r"chars=\d+; bytes=\d+; "
                r"ref=[^\]\s]+\]",
                text,
            )
            or re.fullmatch(
                r"\[LCM active replay placeholder: assistant output quarantined; "
                r"kind=quarantined_assistant_output; "
                r"reason=[A-Za-z0-9_.:/-]+; "
                r"scope=ignored_message_pattern; field=content; "
                r"chars=\d+; bytes=\d+; "
                r"sha256=[0-9a-f]{16}\]",
                text,
            )
        )

    def _stored_tail_for_sanitized_active_replay(
        self,
        stored_tail: list[tuple[str, str, str, str]],
    ) -> list[tuple[str, str, str, str]]:
        """Mirror active-context cleanup for restart replay reconciliation.

        Raw storage remains lossless. This view is used only to reconcile a
        restarted process when the host replays sanitized active context where
        assistant rows may be removed or have internal content stripped.
        """
        sanitized_tail: list[tuple[str, str, str, str]] = []
        for identity in stored_tail:
            cleaned_identity = self._active_cleanup_replay_identity(identity)
            if cleaned_identity is not None:
                sanitized_tail.append(cleaned_identity)
        return sanitized_tail

    def _find_reconciled_cursor_for_store_tail(
        self,
        messages: List[Dict[str, Any]],
        stored_tail: list[tuple[str, str, str, str]],
        *,
        stored_tail_rows: list[Dict[str, Any]] | None = None,
        allow_empty_prefix: bool,
        session_count: int,
        raw_session_count: int,
    ) -> int | None:
        sanitized_replay_tail = self._stored_tail_for_sanitized_active_replay(stored_tail)
        effective_session_count = len(sanitized_replay_tail)
        sanitized_tail_collapsed = len(sanitized_replay_tail) < len(stored_tail)
        boundary_messages = list(stored_tail_rows or [])
        if not boundary_messages:
            for role, content, tool_call_id, tool_calls in stored_tail:
                try:
                    decoded_tool_calls = json.loads(tool_calls) if tool_calls else []
                except (TypeError, ValueError, json.JSONDecodeError):
                    decoded_tool_calls = []
                boundary_messages.append({
                    "role": role,
                    "content": content,
                    "tool_call_id": tool_call_id,
                    "tool_calls": decoded_tool_calls,
                })
        effective_fresh_tail_count = self._fresh_tail_boundary(boundary_messages).count
        empty_prefix_cursor: int | None = None
        for cursor in range(len(messages), -1, -1):
            candidate_messages = messages[:cursor]
            candidate_visible_messages = [
                msg
                for msg in candidate_messages
                if not self._is_reconcile_scaffold_message(msg)
                and not self._matches_ignore_message_patterns(msg)
            ]
            candidate_non_placeholder_messages = [
                msg
                for msg in candidate_visible_messages
                if not self._is_volatile_ignored_quarantine_placeholder(
                    msg,
                    text_content_for_pattern_matching(msg.get("content")) or "",
                )
                and not self._is_ignored_active_replay_placeholder(
                    msg,
                    text_content_for_pattern_matching(msg.get("content")) or "",
                )
                and not (
                    self._compiled_ignore_message_patterns
                    and self._is_quarantined_assistant_replay_identity(
                        self._message_replay_identity(msg)
                    )
                    and self._matches_ignore_message_patterns(msg, stored_row=True)
                )
            ]
            filtered_candidate_placeholders = len(candidate_non_placeholder_messages) < len(candidate_visible_messages)
            candidate_has_scaffold_evidence = any(
                self._is_reconcile_scaffold_message(msg) for msg in candidate_messages
            )
            candidate_has_quarantined_replay_evidence = any(
                self._is_quarantined_assistant_replay_identity(self._message_replay_identity(msg))
                for msg in candidate_messages
            )
            candidate_identity_messages = (
                candidate_non_placeholder_messages
                if candidate_non_placeholder_messages or filtered_candidate_placeholders
                else candidate_visible_messages
            )
            candidate_visible_prefix = [
                self._message_replay_identity(msg)
                for msg in candidate_visible_messages
            ]
            candidate_prefix = [
                self._message_replay_identity(msg)
                for msg in candidate_identity_messages
            ]
            if not candidate_prefix:
                empty_prefix_cursor = cursor
                if allow_empty_prefix and (
                    not filtered_candidate_placeholders
                    or candidate_has_scaffold_evidence
                    or candidate_has_quarantined_replay_evidence
                ):
                    return cursor
                continue

            matches_sanitized_tail = (
                len(candidate_prefix) <= len(sanitized_replay_tail)
                and self._matches_store_tail_suffix(sanitized_replay_tail, candidate_prefix)
            )
            matches_raw_tail = self._matches_store_tail_suffix(stored_tail, candidate_prefix)
            matches_visible_sanitized_tail = (
                filtered_candidate_placeholders
                and bool(candidate_visible_prefix)
                and len(candidate_visible_prefix) <= len(sanitized_replay_tail)
                and self._matches_store_tail_suffix(sanitized_replay_tail, candidate_visible_prefix)
            )
            matches_visible_raw_tail = (
                filtered_candidate_placeholders
                and bool(candidate_visible_prefix)
                and self._matches_store_tail_suffix(stored_tail, candidate_visible_prefix)
            )
            early_candidate_has_unrecoverable_persisted_marker = any(
                str(msg.get("role") or "") == "tool"
                and _is_hermes_persisted_output_marker(normalize_content_value(msg.get("content")) or "")
                and recover_hermes_persisted_output_with_file_stat(
                    normalize_content_value(msg.get("content")) or ""
                )
                is None
                for msg in candidate_identity_messages
            )
            if (matches_visible_sanitized_tail or matches_visible_raw_tail) and not early_candidate_has_unrecoverable_persisted_marker:
                return cursor
            candidate_has_persisted_marker = any(
                str(msg.get("role") or "") == "tool"
                and _is_hermes_persisted_output_marker(normalize_content_value(msg.get("content")) or "")
                for msg in candidate_identity_messages
            )
            matches_durable_persisted_output_full_replay = self._matches_persisted_output_durable_full_replay(
                candidate_identity_messages,
                candidate_prefix,
                stored_tail,
                stored_tail_rows,
            )
            candidate_has_unrecoverable_persisted_marker = any(
                str(msg.get("role") or "") == "tool"
                and _is_hermes_persisted_output_marker(normalize_content_value(msg.get("content")) or "")
                and recover_hermes_persisted_output_with_file_stat(
                    normalize_content_value(msg.get("content")) or ""
                )
                is None
                for msg in candidate_identity_messages
            )
            matches_inline_generation_cleanup_tail = False
            if candidate_has_unrecoverable_persisted_marker:
                generationless_sanitized_tail = [
                    self._strip_inline_persisted_output_generation_identity(identity)
                    for identity in sanitized_replay_tail
                ]
                generationless_candidate_prefix = [
                    self._strip_inline_persisted_output_generation_identity(identity)
                    for identity in candidate_prefix
                ]
                matches_inline_generation_cleanup_tail = self._matches_store_tail_suffix(
                    generationless_sanitized_tail,
                    generationless_candidate_prefix,
                )
            raw_tail_suffix = stored_tail[-len(candidate_prefix) :] if matches_raw_tail else []
            raw_suffix_needs_cleanup_equivalence = any(
                self._active_cleanup_replay_identity(identity) != identity
                for identity in raw_tail_suffix
            )
            if (
                not matches_sanitized_tail
                and not matches_raw_tail
                and not matches_inline_generation_cleanup_tail
                and not matches_durable_persisted_output_full_replay
            ):
                continue

            # Matching a stored suffix is not enough evidence by itself.  A
            # gateway restart may provide only newly arrived delta messages; if
            # the first delta happens to repeat the durable tail, treating that
            # row as replay silently loses it.  Only advance the cursor when the
            # incoming prefix proves replay by covering the full durable session.
            # A system prompt is a strong anchor. Older/minimal transcripts can
            # start directly with user/assistant turns, so multi-row full replay
            # is accepted only when active cleanup did not collapse the durable
            # tail; otherwise a fresh delta can repeat the remaining visible
            # suffix and must be preserved.
            candidate_has_system = any(identity[0] == "system" for identity in candidate_prefix)
            candidate_dropped_quarantine_replay_placeholder = any(
                self._is_volatile_ignored_quarantine_placeholder(
                    msg,
                    text_content_for_pattern_matching(msg.get("content")) or "",
                )
                or self._is_ignored_active_replay_placeholder(
                    msg,
                    text_content_for_pattern_matching(msg.get("content")) or "",
                )
                or (
                    self._compiled_ignore_message_patterns
                    and self._is_quarantined_assistant_replay_identity(
                        self._message_replay_identity(msg)
                    )
                    and self._matches_ignore_message_patterns(msg, stored_row=True)
                )
                for msg in candidate_messages
            )
            has_quarantined_singleton_replay = (
                matches_sanitized_tail
                and len(candidate_prefix) == 1
                and effective_session_count == 1
                and self._is_quarantined_assistant_replay_identity(candidate_prefix[0])
                and self._is_quarantined_assistant_replay_identity(sanitized_replay_tail[0])
            )
            candidate_singleton_original_content = (
                normalize_content_value(candidate_identity_messages[0].get("content")) or ""
                if len(candidate_identity_messages) == 1
                else ""
            )
            has_externalized_singleton_replay = (
                matches_raw_tail
                and len(candidate_prefix) == 1
                and raw_session_count == 1
                and bool(extract_externalized_ref(candidate_singleton_original_content))
                and candidate_prefix == stored_tail
            )
            has_persisted_marker_singleton_replay = (
                matches_raw_tail
                and not candidate_has_unrecoverable_persisted_marker
                and len(candidate_prefix) == 1
                and raw_session_count == 1
                and candidate_prefix == stored_tail
                and candidate_prefix[0][0] == "tool"
                and _is_hermes_persisted_output_marker(candidate_singleton_original_content)
            )
            has_durable_persisted_marker_suffix_replay = (
                (matches_sanitized_tail or matches_raw_tail)
                and any(
                    str(msg.get("role") or "") == "tool"
                    and _is_hermes_persisted_output_marker(normalize_content_value(msg.get("content")) or "")
                    and self._has_durable_persisted_output_replay_identity(msg)
                    for msg in candidate_messages
                )
            )
            has_filtered_full_replay = (
                matches_sanitized_tail
                and candidate_dropped_quarantine_replay_placeholder
                and len(candidate_prefix) >= effective_session_count
                and effective_session_count > 0
            )
            has_inline_generation_cleanup_replay = (
                matches_inline_generation_cleanup_tail
                and candidate_has_unrecoverable_persisted_marker
                and len(candidate_prefix) >= effective_session_count
                and effective_session_count > 0
            )
            has_inline_persisted_generation_suffix_replay = (
                matches_sanitized_tail
                and any(
                    str(msg.get("role") or "") == "tool"
                    and _is_hermes_persisted_output_marker(normalize_content_value(msg.get("content")) or "")
                    and _has_inline_persisted_output_generation_metadata(normalize_content_value(msg.get("content")) or "")
                    for msg in candidate_identity_messages
                )
            )
            if candidate_has_unrecoverable_persisted_marker:
                continue
            has_raw_persisted_marker_exact_replay = (
                candidate_has_persisted_marker
                and not candidate_has_unrecoverable_persisted_marker
                and matches_raw_tail
                and candidate_prefix == stored_tail[-len(candidate_prefix) :]
            )
            has_persisted_marker_specific_replay_evidence = (
                not candidate_has_persisted_marker
                or has_durable_persisted_marker_suffix_replay
                or matches_durable_persisted_output_full_replay
                or has_inline_generation_cleanup_replay
                or has_inline_persisted_generation_suffix_replay
                or has_persisted_marker_singleton_replay
                or has_raw_persisted_marker_exact_replay
            )
            has_effective_full_replay = (
                has_persisted_marker_specific_replay_evidence
                and matches_sanitized_tail
                and len(candidate_prefix) >= effective_session_count
                and (
                    candidate_has_system
                    or (effective_session_count > 1 and not sanitized_tail_collapsed)
                    or has_quarantined_singleton_replay
                    or has_filtered_full_replay
                )
            )

            has_scaffold_evidence = any(
                self._is_reconcile_scaffold_message(msg) for msg in candidate_messages
            )
            has_raw_full_replay = (
                has_persisted_marker_specific_replay_evidence
                and matches_raw_tail
                and not has_scaffold_evidence
                and len(candidate_messages) >= raw_session_count
                and raw_session_count > 1
            )
            has_preserved_objective_scaffold = any(
                str(msg.get("role") or "") != "system"
                and (normalize_content_value(msg.get("content")) or "").lstrip().startswith(
                    _PRESERVED_OBJECTIVE_CONTEXT_PREFIX
                )
                for msg in candidate_messages
            )
            candidate_suffix_has_user_turn = any(identity[0] == "user" for identity in candidate_prefix)
            has_scaffold_suffix_replay = (
                has_persisted_marker_specific_replay_evidence
                and matches_sanitized_tail
                and has_preserved_objective_scaffold
                and not candidate_suffix_has_user_turn
            )
            has_raw_cleanup_replay = (
                has_persisted_marker_specific_replay_evidence
                and matches_raw_tail
                and has_scaffold_evidence
                and cursor < len(messages)
                and len(candidate_prefix) >= max(1, effective_fresh_tail_count)
                and raw_suffix_needs_cleanup_equivalence
            )
            if (
                has_effective_full_replay
                or has_externalized_singleton_replay
                or has_persisted_marker_singleton_replay
                or has_durable_persisted_marker_suffix_replay
                or matches_durable_persisted_output_full_replay
                or has_inline_generation_cleanup_replay
                or has_inline_persisted_generation_suffix_replay
                or has_raw_full_replay
                or has_scaffold_suffix_replay
                or has_raw_cleanup_replay
            ):
                return cursor
        return empty_prefix_cursor if allow_empty_prefix else None

    def _record_ingest_reconciliation(
        self,
        *,
        action: str,
        reason: str,
        cursor: int,
        incoming: int,
        session_count: int,
        stored_tail_count: int,
        effective_incoming: int | None = None,
        already_stored: int | None = None,
        persisted: int | None = None,
    ) -> None:
        self._last_ingest_reconciliation = {
            "action": action,
            "reason": reason,
            "cursor": cursor,
            "incoming": incoming,
            "session_count": session_count,
            "stored_tail_count": stored_tail_count,
        }
        if effective_incoming is not None:
            self._last_ingest_reconciliation["effective_incoming"] = effective_incoming
        if already_stored is not None:
            self._last_ingest_reconciliation["already_stored"] = already_stored
        if persisted is not None:
            self._last_ingest_reconciliation["persisted"] = persisted

    def _is_reconcile_scaffold_message(self, msg: Dict[str, Any]) -> bool:
        """True for context scaffolding the reconcile paths must skip.

        A ``role == "tool"`` row is never scaffolding here: a tool result may
        quote a summary block, but it is a real durable row.  The shared
        ``_is_replayed_context_scaffold_message`` predicate stays role-agnostic
        because the close-receipt paths in ``engine.py`` also run it over saved
        views, so the guard lives at the reconcile call sites.
        """
        return (
            str(msg.get("role") or "") != "tool"
            and self._is_replayed_context_scaffold_message(msg)
        )

    def _effective_replay_identities(
        self,
        messages: List[Dict[str, Any]],
    ) -> list[tuple[str, str, str, str]]:
        return [
            self._message_replay_identity(msg)
            for msg in messages
            if not self._is_reconcile_scaffold_message(msg)
            and not self._matches_ignore_message_patterns(msg)
        ]

    def _is_suspicious_stale_no_overlap_snapshot(
        self,
        incoming_identities: list[tuple[str, str, str, str]],
        stored_tail: list[tuple[str, str, str, str]],
        stored_head: list[tuple[str, str, str, str]],
    ) -> bool:
        """Return true for short stale snapshots with no durable-tail overlap.

        A restarted gateway can hand LCM a stale, short in-memory snapshot from
        the beginning of a longer session.  When that snapshot has no overlap
        with the durable tail, appending it as a delta creates duplicate rows.
        Fail closed only when the short batch is proven stale by matching the
        contiguous durable-store prefix; singleton no-overlap deltas remain
        ambiguous and are preserved.
        """
        if len(incoming_identities) <= 1:
            return False
        if incoming_identities[0][0] != "system":
            return False
        if not stored_tail or len(incoming_identities) >= len(stored_tail):
            return False
        if set(incoming_identities).intersection(stored_tail):
            return False
        if len(incoming_identities) > len(stored_head):
            return False
        return stored_head[: len(incoming_identities)] == incoming_identities

    @staticmethod
    def _tool_call_ids_from_identity(tool_calls_identity: str) -> tuple[str, ...]:
        """Provider ids carried by a canonical ``tool_calls`` identity.

        The id is what makes an assistant tool-call turn and its result unique;
        argument text is deliberately not part of the id set.
        """
        if not tool_calls_identity:
            return ()
        try:
            parsed = json.loads(tool_calls_identity)
        except (TypeError, ValueError, json.JSONDecodeError):
            return ()
        if isinstance(parsed, dict):
            parsed = [parsed]
        if not isinstance(parsed, list):
            return ()
        ids: list[str] = []
        for call in parsed:
            if not isinstance(call, dict):
                continue
            for key in ("id", "call_id", "tool_call_id"):
                value = call.get(key)
                if isinstance(value, str):
                    # A blank/whitespace-only value is not a provider id: two
                    # unrelated rows that both carry one must not collapse into
                    # the same occurrence.
                    stripped = value.strip()
                    if stripped:
                        ids.append(stripped)
                        break
        return tuple(sorted(set(ids)))

    def _incoming_has_duplicate_provider_ids(self, messages: List[Dict[str, Any]]) -> bool:
        """True when the batch repeats a tool id or assistant call id.

        A plain transcript replay has one row per provider id.  Repeated ids
        mean the batch contains retries and must keep the legacy path, which
        preserves a retried result that reuses its id with new content.
        """
        seen_tool_ids: set[str] = set()
        seen_call_ids: set[str] = set()
        for msg in messages:
            role = str(msg.get("role") or "unknown")
            tool_call_id = str(msg.get("tool_call_id") or "").strip()
            if role == "tool" and tool_call_id:
                if tool_call_id in seen_tool_ids:
                    return True
                seen_tool_ids.add(tool_call_id)
                continue
            call_ids = self._tool_call_ids_from_identity(
                self._stable_tool_calls_identity(msg.get("tool_calls"))
            )
            if role == "assistant" and call_ids:
                if any(call_id in seen_call_ids for call_id in call_ids):
                    return True
                seen_call_ids.update(call_ids)
        return False

    def _closed_compaction_reopen(
        self,
        messages: List[Dict[str, Any]],
        *,
        generation: Any = None,
    ) -> bool:
        """True when the close-receipt contract owns this replayed batch.

        Upstream's first-cold-followup contract (#722) covers a compacted chat
        that was finalized (closed) by a native, in-place compaction and then
        reopened: the replayed view starts with a context scaffold, and only a
        valid ``closed_compaction_view_v1`` receipt may skip the prefix it
        covers.  When the receipt is missing or invalid the replayed tail is
        unproven and must be stored again, so the multiset fallback has to stand
        down here.  A plain process restart / gateway rebind can also leave the
        same session finalized and rebound, but no receipt is ever written for
        it: only a native compaction close writes the
        ``closed_compaction_close_v1`` marker this gate requires.  The lifecycle
        predicate itself lives in ``_closed_compaction_generation`` so this gate
        and the receipt restore cannot drift apart.

        ``_ingest_messages`` evaluates the generation once per ingest
        (``generation``) and passes it into both this gate and the receipt
        restore, so the two cannot read different lifecycle snapshots and the
        gate never inspects a rewritten batch.  A caller without a snapshot
        reads the lifecycle here instead.  A lifecycle read error, a rebind
        away from the snapshot's store/session/chat, and a marker row whose
        payload is empty, ``null``, a list or any other non-dict value all fail
        CLOSED: if the batch still starts with a context scaffold it may be the
        unproven tail of a closed compaction reopen, so the multiset fallback
        must stand down and the tail is stored again, exactly as #722 requires.
        """
        if not self._session_id or not self._conversation_id or not messages:
            return False
        if (
            str(messages[0].get("role") or "") == "tool"
            or not self._is_replayed_context_scaffold_message(messages[0])
        ):
            return False
        try:
            if generation is None:
                state = self._closed_compaction_generation()
            else:
                if (
                    generation.store is not self._store
                    or (generation.session_id, generation.conversation_id)
                    != (self._session_id, self._conversation_id)
                ):
                    # The engine rebound to another store/session/chat while this
                    # batch was being classified: assume the unproven reopen.
                    logger.debug("LCM closed-compaction gate lost its binding; failing closed")
                    return True
                if generation.error:
                    return True
                state = generation.state
            if state is None:
                return False
            # The marker is written only by a native compaction close for this
            # finalized generation, and it names that generation's close time.
            marker_key = f"closed_compaction_close_v1:{self._conversation_id}"
            marker = self._store.read_metadata_json(marker_key)
            if isinstance(marker, dict):
                return (
                    marker.get("session") == self._session_id
                    and marker.get("closed_at") == state.last_finalized_at
                )
            # A marker row that exists but holds an empty/``null``/list/other
            # payload is not proof that this close was not a native compaction
            # close: fail closed and store the unproven tail again.
            if not self._store.has_metadata_key(marker_key):
                return False
            return True
        except (sqlite3.Error, KeyError, ValueError, TypeError):
            logger.debug("LCM could not read lifecycle state for ingest reconciliation", exc_info=True)
            return True

    def _scaffold_remainder_proves_replay(
        self,
        remainder: List[Dict[str, Any]],
        stored_tail: list[tuple[str, str, str, str]],
        stored_tail_rows: List[Dict[str, Any]],
    ) -> bool:
        """True when a short post-scaffold remainder provably replays the tail.

        A remainder of two or three messages after a scaffold-only prefix is
        normally ambiguous: a genuine delta that repeats a short durable turn
        looks exactly like a replay.  The engine keeps the legacy wholesale
        persist unless a per-occurrence signal, not the text, proves the
        overlap: a provider id whose occurrence the store already holds, or the
        same host observation time on the same stripped multiset identity (role,
        stripped content and tool calls) that the multiset difference itself
        uses.  Comparing the raw replay identity here missed the primary
        Hermes reload divergence, the stripped outer whitespace, and then
        duplicated the replayed row.

        A provider id alone is not occurrence proof: a restarted provider reuses
        ids, so the id must classify the same way it would in the multiset
        difference (a timed id whose every stored copy has another host time is
        a new occurrence, not a replay).
        """
        stored_times_by_identity: dict[tuple[str, str], set[float]] = {}
        stored_tool_id_copies: dict[str, _ProviderIdCopies] = {}
        stored_call_id_copies: dict[str, _ProviderIdCopies] = {}
        for identity, row in zip(stored_tail, stored_tail_rows):
            role, content, _tool_call_id, tool_calls = identity
            key = self._multiset_text_identity(role, content or "", tool_calls)
            observed_at = _host_occurrence_time(row, stored_row=True)
            ingested_at = row.get("ingested_at")
            ingested_at = (
                float(ingested_at) if isinstance(ingested_at, (int, float)) else float("-inf")
            )
            if observed_at is not None:
                stored_times_by_identity.setdefault(key, set()).add(observed_at)
            tool_call_id = str(row.get("tool_call_id") or "").strip()
            if role == "tool" and tool_call_id:
                stored_tool_id_copies.setdefault(tool_call_id, _ProviderIdCopies()).add(
                    observed_at, ingested_at
                )
            if role == "assistant":
                for call_id in self._tool_call_ids_from_identity(tool_calls):
                    stored_call_id_copies.setdefault(call_id, _ProviderIdCopies()).add(
                        observed_at, ingested_at
                    )
        for copies in stored_tool_id_copies.values():
            copies.sort()
        for copies in stored_call_id_copies.values():
            copies.sort()
        for msg in remainder:
            role = str(msg.get("role") or "unknown")
            if (
                role != "tool"
                and self._is_replayed_context_scaffold_message(msg)
            ) or self._matches_ignore_message_patterns(msg):
                continue
            tool_call_id = str(msg.get("tool_call_id") or "").strip()
            observed_at = _host_occurrence_time(msg)
            if role == "tool" and tool_call_id:
                if self._classify_provider_id(
                    stored_tool_id_copies.get(tool_call_id), observed_at
                ) != "new":
                    return True
                continue
            call_ids = self._tool_call_ids_from_identity(
                self._stable_tool_calls_identity(msg.get("tool_calls"))
            )
            if role == "assistant" and call_ids:
                if all(
                    self._classify_provider_id(
                        stored_call_id_copies.get(call_id), observed_at
                    )
                    != "new"
                    for call_id in call_ids
                ):
                    return True
                continue
            _role, content, _tool_call_id, tool_calls = self._message_replay_identity(msg)
            key = self._multiset_text_identity(role, content or "", tool_calls)
            if observed_at is not None and observed_at in stored_times_by_identity.get(
                key, set()
            ):
                return True
        return False

    @staticmethod
    def _multiset_text_identity(
        role: str,
        text: str,
        tool_calls_identity: str = "",
    ) -> tuple[str, str]:
        """Normalised, hashed identity for rows that carry no unique provider id.

        Leading/trailing whitespace is tolerated because Hermes reloads
        user/assistant content through ``sanitize_context(content).strip()``
        (hermes_state_messages.py ``_loaded_view_content``) while LCM stored
        the live in-memory string.  Nothing else is normalised: internal
        whitespace and every other byte must still match.  Content is hashed
        so a whole-session scan never retains message bodies.
        """
        digest = hashlib.sha256()
        digest.update(role.encode("utf-8", "surrogatepass"))
        digest.update(b"\x00")
        digest.update((text or "").strip().encode("utf-8", "surrogatepass"))
        if tool_calls_identity:
            digest.update(b"\x00")
            digest.update(tool_calls_identity.encode("utf-8", "surrogatepass"))
        return ("text", digest.hexdigest())

    def _multiset_persisted_indices(
        self,
        messages: List[Dict[str, Any]],
        *,
        strict: bool = False,
    ) -> tuple[list[int], int, int]:
        """Incoming indexes whose replay identity is not already stored.

        Returns ``(new_indices, stored_rows_scanned, already_stored)``.

        Matching is a multiset difference over the normalised replay identity,
        so legitimate repeats survive (two real "ok" turns are stored twice)
        while a replayed transcript is not written again.  Provider ids name
        occurrences, not rows: the same ``tool_call_id`` / call id may
        legitimately be reused by a retry or a restarted provider.  A tool
        result or assistant tool-call turn therefore matches a stored occurrence
        only when every id it carries has an available stored copy; when both
        sides are timed, a different host time proves a new occurrence and is
        stored.  Assistant ``tool_calls`` match only against stored copies, never
        against another row of the same batch, so a retried turn that reuses its
        id is stored even when the first attempt was never stored.  A tool row
        whose ``<persisted-output>`` marker is unproved or changed is never
        suppressed, and an exact host time alone does not suppress a tool row
        whose content differs from the stored occurrence.

        Text alone cannot tell a replay from a genuine new turn that happens to
        repeat stored text, so the host observation time is used whenever the
        store kept it (``observed_at`` with
        ``observed_at_source='host_message_timestamp'``).  Each exact pass runs
        over the whole batch before the next pass starts, so an ambiguous row
        can never steal a stored occurrence that a proved row in the same batch
        matches exactly:

        1. exact timed matches, for text and provider ids: timed incoming <->
           timed stored with the same host time;
        2. untimed incoming <-> untimed stored, by count;
        3. untimed incoming <-> a remaining timed stored copy, by count.  Kept
           on purpose: production replays commonly drop the host time of a
           replayed row whose original had one (211 text and 1,747 tool copies
           in the largest real session), so an untimed copy is a replay until
           proved otherwise;
        4. timed incoming <-> untimed stored only when that stored row was
           written at or after the incoming host time minus one second.  A
           legacy row written long before the incoming occurrence cannot be
           that occurrence; a row written around the same moment could be.  The
           timed rows run in descending host time, so the latest occurrence
           claims such a copy before an older missed row can.

        Depleted counters are deleted and untimed copies are consumed through a
        start cursor, so a session that reuses one id (or one text) for thousands
        of rows stays linear instead of quadratic.

        ``strict=True`` is the short-batch mode (1-3 effective messages, or a
        one-message post-scaffold remainder).  A short batch is normally
        indistinguishable from a genuine delta, so only rows proved by an
        exact host-time match on the stripped identity, or a provider id with a
        matching host time, are treated as replay.  Untimed rows and untimed
        stored copies never match in this mode.
        """
        # Per text identity: stored copies that carry a host occurrence time
        # (counted per timestamp) and untimed copies (ordered by LCM write
        # time, which only bounds the pass-4 fallback).  ``untimed_cursor``
        # advances past the copies pass 2 consumed.
        stored_timed_counts: dict[tuple[str, str], dict[float, int]] = {}
        stored_untimed_ingested: dict[tuple[str, str], list[float]] = {}
        untimed_cursor: dict[tuple[str, str], int] = {}
        # Provider ids are keyed to every stored occurrence: timed copies are
        # counted per host time, untimed copies keep the LCM write time that
        # bounds the timed fallback.
        stored_tool_id_copies: dict[str, _ProviderIdCopies] = {}
        stored_call_id_copies: dict[str, _ProviderIdCopies] = {}
        # Tool rows only: stripped-content/marker evidence per stored occurrence,
        # so an exact host time alone cannot suppress a changed result.
        stored_tool_content_at: dict[tuple[str, float], list[tuple[str, str | None, bool]]] = {}
        stored_rows = 0
        for row in self._store.iter_session_message_identities(self._session_id):
            stored_rows += 1
            role = str(row.get("role") or "unknown")
            tool_call_id = str(row.get("tool_call_id") or "").strip()
            observed_at = _host_occurrence_time(row, stored_row=True)
            ingested_at = row.get("ingested_at")
            ingested_at = (
                float(ingested_at) if isinstance(ingested_at, (int, float)) else float("-inf")
            )
            if role == "tool" and tool_call_id:
                # Tool results are unique by provider id; content may differ
                # legitimately (an externalized stored payload vs. the live
                # text), so the id is the identity and the content is only the
                # changed-preview guard.  The host time is kept so a reused id
                # with a different occurrence time is not dropped.
                stored_tool_id_copies.setdefault(tool_call_id, _ProviderIdCopies()).add(
                    observed_at, ingested_at
                )
                if observed_at is not None:
                    content = normalize_content_value(row.get("content")) or ""
                    stored_tool_content_at.setdefault((tool_call_id, observed_at), []).append(
                        self._tool_content_evidence(content)
                    )
                continue
            tool_calls_identity = self._stable_tool_calls_identity(row.get("tool_calls"))
            call_ids = self._tool_call_ids_from_identity(tool_calls_identity)
            if role == "assistant" and call_ids:
                for call_id in call_ids:
                    stored_call_id_copies.setdefault(call_id, _ProviderIdCopies()).add(
                        observed_at, ingested_at
                    )
                continue
            _role, content, _tool_call_id, identity_tool_calls = self._message_replay_identity(
                row, stored_row=True
            )
            key = self._multiset_text_identity(role, content or "", identity_tool_calls)
            if observed_at is None:
                stored_untimed_ingested.setdefault(key, []).append(ingested_at)
            else:
                timed = stored_timed_counts.setdefault(key, {})
                timed[observed_at] = timed.get(observed_at, 0) + 1
        for ingested_times in stored_untimed_ingested.values():
            ingested_times.sort()
        for copies in stored_tool_id_copies.values():
            copies.sort()
        for copies in stored_call_id_copies.values():
            copies.sort()

        # Only the leading contiguous scaffold prefix is engine scaffolding that
        # _ingest_messages never persists; a scaffold-looking message later in
        # the batch (or a tool result quoting one) is a real row and must still
        # be matched or stored.
        leading_scaffold_count = 0
        for msg in messages:
            if (
                str(msg.get("role") or "") == "tool"
                or not self._is_replayed_context_scaffold_message(msg)
            ):
                break
            leading_scaffold_count += 1

        provider_rows: list[tuple[int, str, str, tuple[str, ...], float | None]] = []
        text_rows: list[tuple[int, tuple[str, str], float | None]] = []
        for idx, msg in enumerate(messages):
            if idx < leading_scaffold_count:
                continue
            if self._matches_ignore_message_patterns(msg):
                # Ignored rows are never persisted by _ingest_messages, so they
                # can neither be a delta nor proof that something is stored.
                continue
            role = str(msg.get("role") or "unknown")
            tool_call_id = str(msg.get("tool_call_id") or "").strip()
            observed_at = _host_occurrence_time(msg)
            if role == "tool" and tool_call_id:
                provider_rows.append((idx, role, tool_call_id, (), observed_at))
                continue
            tool_calls_identity = self._stable_tool_calls_identity(msg.get("tool_calls"))
            call_ids = self._tool_call_ids_from_identity(tool_calls_identity)
            if role == "assistant" and call_ids:
                provider_rows.append((idx, role, "", call_ids, observed_at))
                continue
            _role, content, _tool_call_id, identity_tool_calls = self._message_replay_identity(msg)
            key = self._multiset_text_identity(role, content or "", identity_tool_calls)
            text_rows.append((idx, key, observed_at))

        matched: set[int] = set()
        rejected_provider_rows: set[int] = set()
        already_stored = 0
        # Pass 1: every provider id with an exact timed stored occurrence claims
        # it across the whole batch first, so an untimed retry cannot steal the
        # occurrence a timed replay matches exactly.  A tool row whose exact
        # occurrence holds a different result is a new attempt, not a replay.
        for idx, role, tool_call_id, call_ids, observed_at in provider_rows:
            ids = (tool_call_id,) if role == "tool" else call_ids
            copies_by_id = stored_tool_id_copies if role == "tool" else stored_call_id_copies
            if observed_at is None or not all(
                self._classify_provider_id(copies_by_id.get(pid), observed_at, strict=strict)
                == "consume_exact"
                for pid in ids
            ):
                continue
            if role == "tool" and not self._tool_exact_content_proves_same_occurrence(
                stored_tool_content_at.get((tool_call_id, observed_at), ()),
                normalize_content_value(messages[idx].get("content")) or "",
                messages[idx],
            ):
                rejected_provider_rows.add(idx)
                continue
            for pid in ids:
                self._consume_provider_id(copies_by_id.get(pid), observed_at, "consume_exact")
            matched.add(idx)
            already_stored += 1
        # Pass 2: remaining provider ids.  A timed id may consume an untimed
        # stored copy only when the store wrote that copy at or after the
        # incoming occurrence; an untimed id keeps the count match.  An
        # assistant turn matches only when every id it carries is accounted for.
        for idx, role, tool_call_id, call_ids, observed_at in provider_rows:
            if idx in matched or idx in rejected_provider_rows:
                continue
            ids = (tool_call_id,) if role == "tool" else call_ids
            copies_by_id = stored_tool_id_copies if role == "tool" else stored_call_id_copies
            classifications = [
                self._classify_provider_id(copies_by_id.get(pid), observed_at, strict=strict)
                for pid in ids
            ]
            if any(classification == "new" for classification in classifications):
                continue
            if role == "tool":
                content = normalize_content_value(messages[idx].get("content")) or ""
                if (
                    _is_hermes_persisted_output_marker(content)
                    and not self._has_durable_persisted_output_replay_identity(messages[idx])
                ):
                    # The marker is unproved (or its live file changed): keep it
                    # instead of suppressing it by id alone.  A cleaned-up file
                    # is handled by the exact-time content guard above.
                    continue
            for pid, classification in zip(ids, classifications):
                self._consume_provider_id(copies_by_id.get(pid), observed_at, classification)
            matched.add(idx)
            already_stored += 1
        provider_new_indices = [
            idx
            for idx, _role, _tool_call_id, _call_ids, _observed_at in provider_rows
            if idx not in matched
        ]

        text_matched: set[int] = set()
        # Text pass 1: timed incoming rows claim their exact timed stored
        # occurrence before any untimed row can consume it.
        timed_pending: list[tuple[int, tuple[str, str], float]] = []
        for idx, key, observed_at in text_rows:
            if observed_at is None:
                continue
            if self._consume_timed_copy(stored_timed_counts, key, observed_at):
                text_matched.add(idx)
            else:
                timed_pending.append((idx, key, observed_at))
        untimed_rows = (
            []
            if strict
            else [(idx, key) for idx, key, observed_at in text_rows if observed_at is None]
        )
        if strict:
            timed_pending = []
        # Pass 2: untimed incoming rows consume untimed stored copies by count.
        for idx, key in untimed_rows:
            ingested_times = stored_untimed_ingested.get(key)
            if not ingested_times:
                continue
            cursor = untimed_cursor.get(key, 0)
            if cursor >= len(ingested_times):
                continue
            untimed_cursor[key] = cursor + 1
            text_matched.add(idx)
        # Pass 3: remaining untimed incoming rows consume a remaining timed
        # stored copy by count (untimed replays of timed rows are common).
        for idx, key in untimed_rows:
            if idx in text_matched:
                continue
            timed = stored_timed_counts.get(key)
            if not timed:
                continue
            # A depleted timestamp is deleted, so this is O(1) per row.
            stored_at = next(iter(timed))
            self._consume_timed_copy(stored_timed_counts, key, stored_at)
            text_matched.add(idx)
        # Pass 4: a timed incoming row may consume an untimed stored copy only
        # when the store wrote that copy at or after the incoming occurrence
        # (minus one second of clock slack).  Older legacy rows cannot be it.
        # Descending host time lets the latest occurrence claim the copy first;
        # an older missed message is stored instead of stealing it.
        timed_pending.sort(key=lambda row: row[2], reverse=True)
        for idx, key, observed_at in timed_pending:
            ingested_times = stored_untimed_ingested.get(key)
            if not ingested_times:
                continue
            cursor = untimed_cursor.get(key, 0)
            position = bisect.bisect_left(ingested_times, observed_at - 1.0, cursor)
            if position >= len(ingested_times):
                continue
            ingested_times.pop(position)
            if not ingested_times:
                del stored_untimed_ingested[key]
                untimed_cursor.pop(key, None)
            text_matched.add(idx)

        already_stored += len(text_matched)
        new_indices = provider_new_indices + [
            idx for idx, _key, _observed_at in text_rows if idx not in text_matched
        ]
        new_indices.sort()
        return new_indices, stored_rows, already_stored

    @staticmethod
    def _consume_timed_copy(
        stored_timed_counts: dict[tuple[str, str], dict[float, int]],
        key: tuple[str, str],
        stored_at: float,
    ) -> bool:
        """Consume one stored copy at exactly ``stored_at``.

        A depleted timestamp is deleted from the per-key mapping (and the key
        itself when empty), so a later fallback lookup never walks past zeroed
        entries: the fallback stays O(1) per row.  Returns False when no such
        copy exists.
        """
        timed = stored_timed_counts.get(key)
        if not timed:
            return False
        count = timed.get(stored_at, 0)
        if count <= 0:
            return False
        if count == 1:
            del timed[stored_at]
            if not timed:
                del stored_timed_counts[key]
        else:
            timed[stored_at] = count - 1
        return True

    @staticmethod
    def _tool_content_evidence(content: str) -> tuple[str, str | None, bool]:
        """Compact replay evidence for one tool row's content.

        The stripped-content digest proves a byte-equal replay; the marker
        identity digest and the externalized-payload flag prove the occurrence
        for a ``<persisted-output>`` marker whose Hermes spillover file has since
        been cleaned up (the stored row then holds the same marker, possibly with
        LCM's inline identity metadata, or an LCM payload reference).  Nothing
        here retains the message body.
        """
        stripped = (content or "").strip()
        # Cheap substring gates keep the two marker/payload scans off ordinary
        # tool content: this runs once per stored row on a whole-session scan.
        marker_digest = (
            _persisted_output_marker_identity_digest(content)
            if "<persisted-output>" in stripped
            else None
        )
        externalized = (
            extract_externalized_ref(content) is not None
            if "externalized" in stripped.lower()
            else False
        )
        return (
            hashlib.sha256(stripped.encode("utf-8", "surrogatepass")).hexdigest(),
            marker_digest,
            externalized,
        )

    def _tool_exact_content_proves_same_occurrence(
        self,
        stored_evidence: Sequence[tuple[str, str | None, bool]],
        incoming_content: str,
        msg: Dict[str, Any],
    ) -> bool:
        """True when an exact ``(tool_call_id, host time)`` match is the stored row.

        An exact provider id and host time alone are not proof: a retry can run
        in the same second with a different result.  Suppress only when

        * the stored row's stripped content equals the incoming stripped content;
        * the incoming ``<persisted-output>`` marker is durably recoverable
          (``_has_durable_persisted_output_replay_identity``); or
        * the incoming marker's live spillover file is gone and the stored row
          holds that same marker (its inline identity digest matches) or an LCM
          externalized payload for this call id.

        Otherwise the row is a new attempt and must be stored.
        """
        incoming_digest, incoming_marker_digest, _incoming_externalized = (
            self._tool_content_evidence(incoming_content)
        )
        marker = _is_hermes_persisted_output_marker(incoming_content)
        durable_marker: bool | None = None
        live_file_gone: bool | None = None
        for stored_digest, stored_marker_digest, stored_externalized in stored_evidence:
            if stored_digest == incoming_digest:
                return True
            if not marker:
                continue
            if durable_marker is None:
                durable_marker = self._has_durable_persisted_output_replay_identity(msg)
            if durable_marker:
                return True
            if live_file_gone is None:
                live_file_gone = (
                    recover_hermes_persisted_output_with_file_stat(incoming_content) is None
                )
            if not live_file_gone:
                continue
            if (
                incoming_marker_digest is not None
                and stored_marker_digest == incoming_marker_digest
            ) or stored_externalized:
                return True
        return False

    @staticmethod
    def _classify_provider_id(
        copies: _ProviderIdCopies | None,
        observed_at: float | None,
        *,
        strict: bool = False,
    ) -> str:
        """Classify one provider id against the stored occurrences.

        ``consume_exact`` consumes the stored occurrence with this host time;
        ``consume_untimed`` consumes an untimed stored copy (ambiguous, kept as
        a replay match); ``new`` means this is a new occurrence and must be
        stored.

        A timed incoming row whose every known copy is also timed and has a
        different host time is a new occurrence.  An untimed stored copy can
        only be the incoming occurrence when the store wrote it at or after the
        incoming host time minus one second (the same bound as text pass 4); a
        legacy copy written long before cannot be it.  An untimed incoming row
        keeps the count-based match: nothing distinguishes the occurrences then.
        In ``strict`` short-batch mode only an exact host-time match counts;
        untimed rows and untimed copies are always new.
        """
        if (
            copies is not None
            and observed_at is not None
            and copies.timed.get(observed_at, 0) > 0
        ):
            return "consume_exact"
        if strict or copies is None:
            return "new"
        if not copies.timed and not copies.untimed_at:
            return "new"
        if observed_at is None:
            return "consume_untimed"
        position = bisect.bisect_left(copies.untimed_at, observed_at - 1.0)
        if position < len(copies.untimed_at):
            return "consume_untimed"
        return "new"

    @staticmethod
    def _consume_provider_id(
        copies: _ProviderIdCopies | None,
        observed_at: float | None,
        classification: str,
    ) -> None:
        """Consume the stored occurrence a provider-id classification matched."""
        if copies is None or classification not in ("consume_exact", "consume_untimed"):
            return
        if classification == "consume_exact":
            if observed_at is None:
                return
            count = copies.timed.get(observed_at, 0)
            if count > 1:
                copies.timed[observed_at] = count - 1
            elif count == 1:
                del copies.timed[observed_at]
            return
        if observed_at is None:
            # Untimed incoming row: an untimed stored copy first, then a timed
            # copy by count.
            if copies.untimed_at:
                copies.untimed_at.pop(0)
                return
            if copies.timed:
                stored_at = next(iter(copies.timed))
                count = copies.timed[stored_at]
                if count > 1:
                    copies.timed[stored_at] = count - 1
                else:
                    del copies.timed[stored_at]
            return
        # Timed incoming row: the bounded untimed copy found by classification.
        position = bisect.bisect_left(copies.untimed_at, observed_at - 1.0)
        if position < len(copies.untimed_at):
            copies.untimed_at.pop(position)

    def _incoming_has_host_occurrence(self, messages: List[Dict[str, Any]]) -> bool:
        """True when any effective incoming row carries a host occurrence time.

        Used by the short-batch path: an all-untimed batch keeps the legacy
        wholesale persist because nothing can prove a replay, while a batch
        with host times may dedup the rows those times prove.
        """
        for msg in messages:
            role = str(msg.get("role") or "unknown")
            if (
                role != "tool"
                and self._is_replayed_context_scaffold_message(msg)
            ) or self._matches_ignore_message_patterns(msg):
                continue
            if _host_occurrence_time(msg) is not None:
                return True
        return False

    def _reconcile_ingest_cursor_from_store(
        self,
        messages: List[Dict[str, Any]],
        *,
        closed_compaction_reopen: bool | None = None,
    ) -> int:
        """Infer the in-memory cursor for an existing session after process restart.

        Thin compatibility wrapper around ``_reconcile_ingest`` for callers that
        only need the cursor.  Ingest itself uses the internal helper, which also
        returns the multiset persist indices as a local value: no reconciliation
        output is ever parked on ``self``, so an exception after reconciliation
        cannot leak a stale index list into the next ingest.
        """
        cursor, _persist_indices, _already_stored = self._reconcile_ingest(
            messages,
            closed_compaction_reopen=closed_compaction_reopen,
        )
        return cursor

    def _reconcile_ingest(
        self,
        messages: List[Dict[str, Any]],
        *,
        closed_compaction_reopen: bool | None = None,
    ) -> tuple[int, list[int] | None, int]:
        """Reconcile the ingest cursor and return ``(cursor, persist_indices, omitted)``.

        ``persist_indices`` is non-None only when the multiset difference chose a
        non-prefix subset of the batch to persist.  ``omitted`` counts the
        non-ignored incoming rows the multiset difference matched to an already
        durable copy, so a close observer can require the omitted prefix to be
        verified instead of treating it as committed by this batch.
        """
        if not self._session_id or not messages:
            return 0, None, 0
        if closed_compaction_reopen is None:
            closed_compaction_reopen = self._closed_compaction_reopen(messages)

        try:
            session_count = self._store.get_session_count(self._session_id)
        except Exception as exc:  # pragma: no cover - defensive only
            logger.debug("LCM ingest cursor reconciliation count failed: %s", exc)
            return 0, None, 0
        if session_count <= 0:
            placeholder_budget = self._load_generated_ignored_placeholder_hash_counts()
            placeholder_ordinals = self._load_generated_ignored_placeholder_hash_ordinals()
            if placeholder_budget and placeholder_ordinals:
                consumed: dict[str, int] = {}
                cursor = 0
                for msg in messages:
                    text = text_content_for_pattern_matching(msg.get("content")) or ""
                    digest = self._active_replay_placeholder_digest(text)
                    if not digest:
                        break
                    consumed[digest] = consumed.get(digest, 0) + 1
                    ordinal = consumed[digest]
                    remaining = int(placeholder_budget.get(digest, 0) or 0)
                    if remaining <= 0 or ordinal not in placeholder_ordinals.get(digest, set()):
                        break
                    cursor += 1
                if cursor > 0:
                    self._record_ingest_reconciliation(
                        action="advanced cursor",
                        reason="replayed generated placeholders in empty session",
                        cursor=cursor,
                        incoming=len(messages),
                        session_count=session_count,
                        stored_tail_count=0,
                        effective_incoming=cursor,
                    )
                    return cursor, None, 0
            return 0, None, 0

        tail_limit = min(max(len(messages) * 4, 64), session_count)
        stored_rows = self._store.get_session_tail(self._session_id, limit=tail_limit)
        if not stored_rows:
            return 0, None, 0
        stored_tail_rows = [
            row
            for row in stored_rows
            if not self._matches_ignore_message_patterns(row, stored_row=True)
        ]
        stored_tail = [
            self._message_replay_identity(row, stored_row=True)
            for row in stored_tail_rows
        ]
        cursor = self._find_reconciled_cursor_for_store_tail(
            messages,
            stored_tail,
            stored_tail_rows=stored_tail_rows,
            allow_empty_prefix=True,
            session_count=len(stored_tail),
            raw_session_count=session_count,
        )
        # A compacted chat that was closed and reopened replays a saved view that
        # starts with a context scaffold.  That situation belongs to the close
        # receipt contract (``closed_compaction_view_v1:<chat>``): only a VALID
        # receipt may skip the replayed prefix, and without one the unproven
        # tail is stored again rather than dropped.  The multiset fallback is for
        # plain rebinds (a process restart with no close receipt in play), so it
        # must not override that policy.
        multiset_allowed = not closed_compaction_reopen
        if cursor is not None and cursor > 0:
            scaffold_only_prefix = not self._effective_replay_identities(messages[:cursor])
            reason = (
                "skipped scaffold-only prefix"
                if scaffold_only_prefix
                else "replayed durable tail"
            )
            if scaffold_only_prefix and multiset_allowed:
                # A scaffold-only prefix (e.g. a "[Recent Summary ...]" block
                # from a compacted session) proves nothing about the rest of
                # the batch: after a rebind the remainder is usually the whole
                # durable fresh tail again.  When the remainder is replay-sized,
                # filter it with the same multiset difference as the ambiguous
                # path instead of persisting it wholesale.  The prefix holds no
                # effective identities, so counting over the full list is the
                # full-replay case.  A remainder too short to be replay-sized on
                # its own is still filtered when a host occurrence signal (the
                # stored ``observed_at`` time or a provider tool-call id) proves
                # that it repeats durable rows.
                remainder_effective = len(self._effective_replay_identities(messages[cursor:]))
                remainder_replay_sized = remainder_effective >= _MULTISET_REPLAY_MIN_MESSAGES or (
                    remainder_effective >= _MULTISET_REPLAY_SHORT_MIN_MESSAGES
                    and not self._incoming_has_duplicate_provider_ids(messages[cursor:])
                )
                if (
                    not remainder_replay_sized
                    and remainder_effective > 1
                    and self._scaffold_remainder_proves_replay(
                        messages[cursor:], stored_tail, stored_tail_rows
                    )
                ):
                    remainder_replay_sized = True
                if (
                    not remainder_replay_sized
                    and remainder_effective == 1
                    and self._incoming_has_host_occurrence(messages[cursor:])
                ):
                    # A one-message remainder is normally too short to prove a
                    # replay.  Dedup it only when its stripped identity and host
                    # time exactly match a stored occurrence (or a provider id
                    # matches at the same host time); otherwise keep the legacy
                    # wholesale persist.
                    strict_indices, _scanned, strict_stored = self._multiset_persisted_indices(
                        messages, strict=True
                    )
                    strict_indices = [idx for idx in strict_indices if idx >= cursor]
                    if strict_stored > 0:
                        effective_incoming = len(self._effective_replay_identities(messages))
                        if not strict_indices:
                            self._record_ingest_reconciliation(
                                action="advanced cursor",
                                reason=(
                                    "skipped scaffold-only prefix; "
                                    "skipped proved short replay"
                                ),
                                cursor=len(messages),
                                incoming=len(messages),
                                session_count=session_count,
                                stored_tail_count=len(stored_tail),
                                effective_incoming=effective_incoming,
                                already_stored=strict_stored,
                                persisted=0,
                            )
                            return len(messages), None, strict_stored
                        self._record_ingest_reconciliation(
                            action="persisted delta",
                            reason=(
                                "skipped scaffold-only prefix; "
                                "persisted proved short delta"
                            ),
                            cursor=0,
                            incoming=len(messages),
                            session_count=session_count,
                            stored_tail_count=len(stored_tail),
                            effective_incoming=effective_incoming,
                            already_stored=strict_stored,
                            persisted=len(strict_indices),
                        )
                        return 0, strict_indices, strict_stored
                if remainder_replay_sized:
                    new_indices, _scanned, already_stored = self._multiset_persisted_indices(messages)
                    new_indices = [idx for idx in new_indices if idx >= cursor]
                    # Nothing stored means the multiset difference proved nothing
                    # about the scaffold prefix: fall through to the legacy result
                    # below (cursor after the scaffold, wholesale persist).  A
                    # non-zero prior count then makes the close observer verify
                    # that prefix instead of reporting the whole batch committed.
                    if already_stored > 0:
                        effective_incoming = len(self._effective_replay_identities(messages))
                        if not new_indices:
                            self._record_ingest_reconciliation(
                                action="advanced cursor",
                                reason="skipped scaffold-only prefix; persisted multiset delta",
                                cursor=len(messages),
                                incoming=len(messages),
                                session_count=session_count,
                                stored_tail_count=len(stored_tail),
                                effective_incoming=effective_incoming,
                                already_stored=already_stored,
                                persisted=0,
                            )
                            return len(messages), None, already_stored
                        self._record_ingest_reconciliation(
                            action="persisted delta",
                            reason="skipped scaffold-only prefix; persisted multiset delta",
                            cursor=0,
                            incoming=len(messages),
                            session_count=session_count,
                            stored_tail_count=len(stored_tail),
                            effective_incoming=effective_incoming,
                            already_stored=already_stored,
                            persisted=len(new_indices),
                        )
                        return 0, new_indices, already_stored
            self._record_ingest_reconciliation(
                action="advanced cursor",
                reason=reason,
                cursor=cursor,
                incoming=len(messages),
                session_count=session_count,
                stored_tail_count=len(stored_tail),
                effective_incoming=len(self._effective_replay_identities(messages)),
            )
            logger.debug(
                "LCM reconciled ingest cursor after existing-session bind: session=%s cursor=%d incoming=%d stored_tail=%d session_count=%d reason=%s",
                self._session_id,
                cursor,
                len(messages),
                len(stored_tail),
                session_count,
                reason,
            )
            return cursor, None, 0

        incoming_identities = self._effective_replay_identities(messages)
        stored_head_rows = self._store.get_session_messages(
            self._session_id,
            limit=tail_limit,
        )
        stored_head = [self._message_replay_identity(row, stored_row=True) for row in stored_head_rows]
        # Stale-snapshot proof uses the raw durable prefix.  Ignore-message
        # filters may suppress noisy rows for tail reconciliation, but filtered
        # history alone must not create replay evidence for skipping a batch.
        incoming_has_unproofed_raw_persisted_marker = any(
            str(msg.get("role") or "") == "tool"
            and _is_hermes_persisted_output_marker(normalize_content_value(msg.get("content")) or "")
            and recover_hermes_persisted_output_with_file_stat(
                normalize_content_value(msg.get("content")) or ""
            )
            is None
            for msg in messages
        )
        if (
            not incoming_has_unproofed_raw_persisted_marker
            and self._is_suspicious_stale_no_overlap_snapshot(
                incoming_identities,
                stored_tail,
                stored_head,
            )
        ):
            self._record_ingest_reconciliation(
                action="skipped batch",
                reason="skipped stale no-overlap snapshot",
                cursor=len(messages),
                incoming=len(messages),
                session_count=session_count,
                stored_tail_count=len(stored_tail),
                effective_incoming=len(incoming_identities),
            )
            logger.warning(
                "LCM skipped stale no-overlap snapshot after existing-session bind: session=%s incoming=%d effective_incoming=%d stored_tail=%d session_count=%d",
                self._session_id,
                len(messages),
                len(incoming_identities),
                len(stored_tail),
                session_count,
            )
            return len(messages), None, 0

        effective_incoming = len(incoming_identities)
        replay_sized = effective_incoming >= _MULTISET_REPLAY_MIN_MESSAGES or (
            effective_incoming >= _MULTISET_REPLAY_SHORT_MIN_MESSAGES
            and not self._incoming_has_duplicate_provider_ids(messages)
        )
        if (
            multiset_allowed
            and not replay_sized
            and 0 < effective_incoming < _MULTISET_REPLAY_SHORT_MIN_MESSAGES
            and self._incoming_has_host_occurrence(messages)
        ):
            # A short plain rebind is normally indistinguishable from a genuine
            # delta.  Dedup only rows proved by an exact host-time match on the
            # stripped identity, or a provider id at the same host time; an
            # all-untimed short batch keeps the legacy wholesale persist.
            strict_indices, _scanned, strict_stored = self._multiset_persisted_indices(
                messages, strict=True
            )
            if strict_stored > 0:
                if not strict_indices:
                    self._record_ingest_reconciliation(
                        action="advanced cursor",
                        reason="skipped proved short replay",
                        cursor=len(messages),
                        incoming=len(messages),
                        session_count=session_count,
                        stored_tail_count=len(stored_tail),
                        effective_incoming=effective_incoming,
                        already_stored=strict_stored,
                        persisted=0,
                    )
                    return len(messages), None, strict_stored
                self._record_ingest_reconciliation(
                    action="persisted delta",
                    reason="persisted proved short delta",
                    cursor=0,
                    incoming=len(messages),
                    session_count=session_count,
                    stored_tail_count=len(stored_tail),
                    effective_incoming=effective_incoming,
                    already_stored=strict_stored,
                    persisted=len(strict_indices),
                )
                return 0, strict_indices, strict_stored
        if multiset_allowed and replay_sized:
            new_indices, stored_rows_scanned, already_stored = self._multiset_persisted_indices(
                messages
            )
            persisted = len(new_indices)
            logger.debug(
                "LCM multiset ingest reconciliation: session=%s incoming=%d effective_incoming=%d stored_rows_scanned=%d already_stored=%d persisted=%d",
                self._session_id,
                len(messages),
                effective_incoming,
                stored_rows_scanned,
                already_stored,
                persisted,
            )
            if not new_indices:
                # Everything in the replay is already durable.  Return the full
                # length so the engine cursor lands exactly where the successful
                # full-replay path leaves it (no prefix bookkeeping involved).
                self._record_ingest_reconciliation(
                    action="advanced cursor",
                    reason="persisted multiset delta",
                    cursor=len(messages),
                    incoming=len(messages),
                    session_count=session_count,
                    stored_tail_count=len(stored_tail),
                    effective_incoming=effective_incoming,
                    already_stored=already_stored,
                    persisted=0,
                )
                return len(messages), None, already_stored

            # Only the indexes selected by the multiset difference are persisted;
            # _ingest_messages applies them in incoming order and still finishes
            # with its in-memory cursor at len(messages).
            self._record_ingest_reconciliation(
                action="persisted delta",
                reason="persisted multiset delta",
                cursor=0,
                incoming=len(messages),
                session_count=session_count,
                stored_tail_count=len(stored_tail),
                effective_incoming=effective_incoming,
                already_stored=already_stored,
                persisted=persisted,
            )
            return 0, new_indices, already_stored

        self._record_ingest_reconciliation(
            action="persisted batch",
            reason="persisted ambiguous delta",
            cursor=0,
            incoming=len(messages),
            session_count=session_count,
            stored_tail_count=len(stored_tail),
            effective_incoming=effective_incoming,
        )
        return 0, None, 0

    def _raw_externalized_placeholder_replay_identity(self, msg: Dict[str, Any]) -> tuple[str, str, str, str]:
        return (
            str(msg.get("role") or "unknown"),
            normalize_content_value(msg.get("content")) or "",
            self._stable_tool_calls_identity(msg.get("tool_calls")),
            str(msg.get("tool_call_id") or "").strip(),
        )

    def _get_store_id_map_for_messages(self, messages: List[Dict[str, Any]]) -> dict[int, int]:
        """Map current raw message objects back to store_ids in stable order.

        Matching starts strictly after ``_last_compacted_store_id`` so repeated
        content from older already-compacted history cannot hijack the mapping.
        Synthetic summary messages simply fail to match and are skipped.  When
        active context has more occurrences of an identical replay identity than
        the store has, the surplus earliest active occurrences are treated as
        synthetic/carry-over and left unmapped so they cannot steal later stored
        literal copies with the same content.
        """
        candidates: list[Dict[str, Any]] = []
        next_candidate_after = self._last_compacted_store_id
        while True:
            page = self._store.get_session_messages_after(
                self._session_id,
                after_store_id=next_candidate_after,
            )
            if not page:
                break
            candidates.extend(page)
            next_candidate_after = page[-1]["store_id"]
        active_identity_counts: dict[tuple[Any, ...], int] = {}
        for msg in messages:
            identity = self._message_replay_identity(msg)
            active_identity_counts[identity] = active_identity_counts.get(identity, 0) + 1
        stored_identity_counts: dict[tuple[Any, ...], int] = {}
        stored_cleanup_identity_counts: dict[tuple[Any, ...], int] = {}
        # Capture each candidate's identity (and its cleanup variant) here - both
        # are already computed for the counts below, so this adds no work. The
        # match-probe loops reuse them instead of recomputing
        # _message_replay_identity(stored_row=True) for every (message, probe)
        # pair. That call is expensive when a stored row carries an externalized
        # payload (JSON canonicalization + a payload-file read), so eliminating
        # the O(candidates^2) recomputes removes repeated disk reads on
        # tool-output-heavy histories. Raw-placeholder identities stay lazy (see
        # the memo below) since most rows never need them.
        stored_identities: list[tuple[Any, ...]] = []
        stored_cleanup_identities: list[Optional[tuple[Any, ...]]] = []
        for stored in candidates:
            identity = self._message_replay_identity(stored, stored_row=True)
            stored_identities.append(identity)
            cleanup_identity = self._active_cleanup_replay_identity(identity)
            stored_cleanup_identities.append(cleanup_identity)
            stored_identity_counts[identity] = stored_identity_counts.get(identity, 0) + 1
            if cleanup_identity is not None:
                stored_cleanup_identity_counts[cleanup_identity] = (
                    stored_cleanup_identity_counts.get(cleanup_identity, 0) + 1
                )

        # Lazily memoize raw-placeholder identities: only the placeholder-ref
        # paths need them, and most histories have few (or none), so computing
        # them on demand keeps the common case free.
        _raw_placeholder_identity_cache: dict[int, tuple[str, str, str, str]] = {}

        def stored_raw_placeholder_identity(probe_idx: int) -> tuple[str, str, str, str]:
            cached = _raw_placeholder_identity_cache.get(probe_idx)
            if cached is None:
                cached = self._raw_externalized_placeholder_replay_identity(candidates[probe_idx])
                _raw_placeholder_identity_cache[probe_idx] = cached
            return cached
        active_surplus_skips: dict[tuple[Any, ...], int] = {}
        generated_surplus_skip_message_ids: set[int] = set()
        generated_placeholder_message_ids = getattr(
            self,
            "_generated_ignored_active_replay_placeholder_message_ids",
            set(),
        )
        for identity, active_count in active_identity_counts.items():
            wanted_cleanup_identity = self._active_cleanup_replay_identity(identity)
            stored_exact = stored_identity_counts.get(identity, 0)
            stored_cleanup = 0
            if wanted_cleanup_identity is not None:
                stored_cleanup = stored_cleanup_identity_counts.get(wanted_cleanup_identity, 0)
            stored_available = max(stored_exact, stored_cleanup)
            if active_count > stored_available:
                surplus_count = active_count - stored_available
                for msg in messages:
                    if surplus_count <= 0:
                        break
                    if id(msg) not in generated_placeholder_message_ids:
                        continue
                    if self._message_replay_identity(msg) != identity:
                        continue
                    generated_surplus_skip_message_ids.add(id(msg))
                    surplus_count -= 1
                if surplus_count > 0:
                    active_surplus_skips[identity] = surplus_count

        placeholder_identity_counts: dict[tuple[str, str, str, str], int] = {}
        for msg in messages:
            msg_content = normalize_content_value(msg.get("content")) or ""
            if msg.get("store_id") is None and self._content_has_externalized_placeholder_ref(msg_content):
                raw_identity = self._raw_externalized_placeholder_replay_identity(msg)
                placeholder_identity_counts[raw_identity] = placeholder_identity_counts.get(raw_identity, 0) + 1
        self._current_compress_placeholder_identity_counts = placeholder_identity_counts

        def find_raw_placeholder_match_index(
            raw_identity: tuple[str, str, str, str],
            start_idx: int,
        ) -> int | None:
            probe_idx = start_idx
            while probe_idx < len(candidates):
                if stored_raw_placeholder_identity(probe_idx) == raw_identity:
                    return probe_idx
                probe_idx += 1
            return None

        def find_message_match_index(msg: Dict[str, Any], start_idx: int) -> int | None:
            msg_content = normalize_content_value(msg.get("content")) or ""
            if msg.get("store_id") is None and self._content_has_externalized_placeholder_ref(msg_content):
                raw_identity = self._raw_externalized_placeholder_replay_identity(msg)
                raw_match_idx = find_raw_placeholder_match_index(raw_identity, start_idx)
                if raw_match_idx is not None:
                    return raw_match_idx

            message_identity = self._message_replay_identity(msg)
            wanted_cleanup_identity = self._active_cleanup_replay_identity(message_identity)
            probe_idx = start_idx
            while probe_idx < len(candidates):
                stored_identity = stored_identities[probe_idx]
                if stored_identity == message_identity:
                    return probe_idx
                if (
                    wanted_cleanup_identity is not None
                    and stored_cleanup_identities[probe_idx] == wanted_cleanup_identity
                ):
                    return probe_idx
                probe_idx += 1
            return None

        def matched_remaining_message_ids(
            message_start_idx: int,
            start_store_idx: int,
            surplus_skips: dict[tuple[Any, ...], int],
        ) -> set[int]:
            matched_message_ids: set[int] = set()
            local_surplus_skips = dict(surplus_skips)
            probe_idx = start_store_idx
            for remaining_msg in messages[message_start_idx:]:
                msg_content = normalize_content_value(remaining_msg.get("content")) or ""
                if (
                    remaining_msg.get("store_id") is None
                    and self._content_has_externalized_placeholder_ref(msg_content)
                ):
                    raw_identity = self._raw_externalized_placeholder_replay_identity(remaining_msg)
                    raw_match_idx = find_raw_placeholder_match_index(raw_identity, probe_idx)
                    if raw_match_idx is not None:
                        matched_message_ids.add(id(remaining_msg))
                        probe_idx = raw_match_idx + 1
                        continue
                message_identity = self._message_replay_identity(remaining_msg)
                if id(remaining_msg) in generated_surplus_skip_message_ids:
                    continue
                surplus = local_surplus_skips.get(message_identity, 0)
                if surplus > 0:
                    local_surplus_skips[message_identity] = surplus - 1
                    continue
                match_idx = find_message_match_index(remaining_msg, probe_idx)
                if match_idx is None:
                    continue
                matched_message_ids.add(id(remaining_msg))
                probe_idx = match_idx + 1
            return matched_message_ids

        ids_by_message_id: dict[int, int] = {}
        store_idx = 0
        for msg_idx, msg in enumerate(messages):
            msg_content = normalize_content_value(msg.get("content")) or ""
            if msg.get("store_id") is None and self._content_has_externalized_placeholder_ref(msg_content):
                raw_identity = self._raw_externalized_placeholder_replay_identity(msg)
                if placeholder_identity_counts.get(raw_identity, 0) > 1:
                    match_idx = find_raw_placeholder_match_index(raw_identity, store_idx)
                    if match_idx is not None:
                        ids_by_message_id[id(msg)] = candidates[match_idx]["store_id"]
                        store_idx = match_idx + 1
                else:
                    # Prefer a later duplicate only when it does not orphan
                    # later active messages that still need monotonic mapping.
                    first_match_idx = find_raw_placeholder_match_index(raw_identity, store_idx)
                    if first_match_idx is not None:
                        baseline_suffix_ids = matched_remaining_message_ids(
                            msg_idx + 1,
                            first_match_idx + 1,
                            active_surplus_skips,
                        )
                    else:
                        baseline_suffix_ids = set()
                    probe_idx = len(candidates) - 1
                    while first_match_idx is not None and probe_idx >= first_match_idx:
                        stored = candidates[probe_idx]
                        if stored_raw_placeholder_identity(probe_idx) == raw_identity:
                            candidate_suffix_ids = matched_remaining_message_ids(
                                msg_idx + 1,
                                probe_idx + 1,
                                active_surplus_skips,
                            )
                            if not baseline_suffix_ids.issubset(candidate_suffix_ids):
                                probe_idx -= 1
                                continue
                            ids_by_message_id[id(msg)] = stored["store_id"]
                            store_idx = probe_idx + 1
                            break
                        probe_idx -= 1
                if id(msg) in ids_by_message_id:
                    continue
            message_identity = self._message_replay_identity(msg)
            if id(msg) in generated_surplus_skip_message_ids:
                continue
            surplus = active_surplus_skips.get(message_identity, 0)
            if surplus > 0:
                active_surplus_skips[message_identity] = surplus - 1
                continue
            match_idx = find_message_match_index(msg, store_idx)
            if match_idx is not None:
                ids_by_message_id[id(msg)] = candidates[match_idx]["store_id"]
                store_idx = match_idx + 1

        return ids_by_message_id
