"""Bounded save evidence for a manually compacted chat with a single generated summary."""
from contextlib import contextmanager
from dataclasses import dataclass, replace
import hashlib
import json
import logging
import sqlite3
from uuid import uuid4

from .sqlite_util import _temporary_sqlite_busy_timeout


logger = logging.getLogger(__name__)
_LIMIT = 512
_PREFIX = "manual_close_base_v1:"


def _digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=True).encode("ascii")).hexdigest()


@dataclass(frozen=True)
class ManualBase:
    store: object
    session: str
    chat: str
    count: int
    uid: str
    body: str
    image: str
    boundaries: tuple
    adopted: bool = False


@contextmanager
def _snapshot(store):
    # This observer must neither wait for a writer nor adopt its uncommitted rows.
    if not store._write_lock.acquire(blocking=False):
        yield None
        return
    try:
        conn = store.connection
        if conn is None or conn.in_transaction:
            yield None
            return
        with _temporary_sqlite_busy_timeout([conn], 0), conn:
            conn.execute("BEGIN")
            yield conn
    finally:
        store._write_lock.release()


def _source_image(conn, session, chat, count, tail_count, node_id=None):
    """Compare the whole physical inventory, including the exact leaf source IDs, in this snapshot."""
    if not 0 < count <= _LIMIT or not 0 <= tail_count <= _LIMIT:
        return None
    ids = [r[0] for r in conn.execute(
        "SELECT store_id FROM messages WHERE session_id=? ORDER BY store_id LIMIT ?",
        (session, count + tail_count + 1))]
    if len(ids) != count + tail_count:
        return None
    leaves = conn.execute("""
        SELECT node_id, depth, source_type,
               CASE WHEN length(CAST(summary AS BLOB)) <= 65536 THEN summary END,
               CASE WHEN length(CAST(source_ids AS BLOB)) <= 16384 THEN source_ids END,
               CASE WHEN length(CAST(expand_hint AS BLOB)) <= 65536 THEN expand_hint END
        FROM summary_nodes WHERE session_id=? ORDER BY node_id LIMIT 2
    """, (session,)).fetchall()
    if len(leaves) != 1:
        return None
    leaf = tuple(leaves[0])
    if (leaf[1:3] != (0, "messages") or any(not isinstance(field, str) for field in leaf[3:])
            or (node_id is not None and leaf[0] != node_id)):
        return None
    sources = json.loads(leaf[4])
    if not isinstance(sources, list) or any(type(source) is not int for source in sources) or sources != ids[:count]:
        return None
    hashes = []
    for row in conn.execute("""
        SELECT store_id, source, role, content, tool_call_id, tool_calls, tool_name, timestamp, observed_at, observed_at_source
        FROM messages WHERE session_id=? AND conversation_id=? AND store_id<=?
        AND length(CAST(COALESCE(source,'') AS BLOB)) <= 256
        AND length(CAST(COALESCE(role,'') AS BLOB)) <= 64
        AND length(CAST(COALESCE(tool_call_id,'') AS BLOB)) <= 1024
        AND length(CAST(COALESCE(tool_name,'') AS BLOB)) <= 1024
        AND length(CAST(COALESCE(observed_at_source,'') AS BLOB)) <= 256
        AND length(CAST(COALESCE(content,'') AS BLOB)) <= 65536
        AND length(CAST(COALESCE(tool_calls,'') AS BLOB)) <= 65536 ORDER BY store_id
    """, (session, chat, ids[count - 1])):
        hashes.append(_digest(tuple(row)))
    return _digest((session, chat, leaf, hashes)) if len(hashes) == count else None


def issue(store, session, chat, node, compressed):
    """Only the single summary actually returned for this newly written leaf receives this ID."""
    if (not chat or len(compressed) != 1 or not 0 < len(node.source_ids) <= _LIMIT
            or node.session_id != session or node.depth != 0 or node.source_type != "messages"):
        return None
    carrier = compressed[0]
    if (carrier.get("role") != "user" or carrier.get("_compressed_summary") is not True
            or set(carrier) != {"role", "content", "_compressed_summary"}):
        return None
    block = f"[Recent Summary (d0, node {node.node_id})]\n{node.summary}\n[Expand for details: {node.expand_hint}]"
    content = carrier["content"]
    if (not isinstance(content, str) or len(content) > 16384
            or not (content == block or content.endswith("\n\n---\n\n" + block))):
        return None
    try:
        with _snapshot(store) as conn:
            if not conn:
                return None
            state = conn.execute("""
                SELECT current_session_id, last_reset_at, last_rollover_at
                FROM lcm_lifecycle_state WHERE conversation_id=?
            """, (chat,)).fetchone()
            if not state or state[0] != session:
                return None
            image = _source_image(conn, session, chat, len(node.source_ids), 0, node.node_id)
        if image:
            uid = uuid4().hex
            carrier["message_uid"] = uid
            return ManualBase(store, session, chat, len(node.source_ids), uid, _digest(content), image, tuple(state[1:]))
    except (sqlite3.Error, ValueError, TypeError):
        logger.debug("LCM could not witness the manual compaction", exc_info=True)
    return None


def adopted(pending, session, chat, previous, boundary):
    if (pending and (pending.session, pending.chat) == (session, chat)
            and session == previous == boundary.get("old_session_id")
            and boundary.get("boundary_reason") == "compression"
            and boundary.get("in_place") is not False):
        return replace(pending, adopted=True)
    return None


def _still_finalized(conn, finalized):
    row = conn.execute("""
        SELECT current_session_id, last_finalized_session_id, last_finalized_at,
               last_reset_at, last_rollover_at FROM lcm_lifecycle_state WHERE conversation_id=?
    """, (finalized.conversation_id,)).fetchone()
    return row is not None and tuple(row) == (
        None, finalized.last_finalized_session_id, finalized.last_finalized_at,
        finalized.last_reset_at, finalized.last_rollover_at,
    )


def seal(store, base, session, chat, messages, finalized):
    if (not base or not base.adopted or base.store is not store
            or (base.session, base.chat) != (session, chat) or len(messages) != base.count
            or base.boundaries != (finalized.last_reset_at, finalized.last_rollover_at)):
        return
    try:
        with _snapshot(store) as conn:
            if conn and _still_finalized(conn, finalized) and _source_image(conn, session, chat, base.count, 0) == base.image:
                record = [session, base.count, base.uid, base.body, base.image, finalized.last_finalized_at]
                conn.execute("INSERT OR REPLACE INTO metadata(key,value) VALUES (?,?)", (_PREFIX + chat, json.dumps(record)))
    except (sqlite3.Error, TypeError, ValueError):
        logger.debug("LCM could not retain the closed manual compaction", exc_info=True)


def _addresses(view):
    """Retain only optional physical and admission identities. Cold Hermes can omit them."""
    result = []
    seen = set()
    for msg in view:
        address = msg.get("_row_id")
        if address is not None:
            if type(address) is not int or address <= 0 or address in seen:
                return None
            seen.add(address)
        meta = msg.get("display_metadata")
        if meta is not None and not isinstance(meta, dict):
            return None
        meta = meta or {}
        platform = msg.get("platform_message_id")
        alternate = msg.get("message_id")
        if platform is not None and alternate is not None and platform != alternate:
            return None
        values = (platform if platform is not None else alternate,
                  meta.get("gateway_input_owner"), meta.get("submission_id"))
        if any(val is not None and (not isinstance(val, str) or not 0 < len(val) <= 512) for val in values):
            return None
        result.append([address, *(_digest(val) if val is not None else None for val in values)])
    return result


def _agrees(saved, projected):
    return (isinstance(saved, list) and len(saved) == len(projected)
            and all(isinstance(slot, list) and len(slot) == len(current)
                    and all(value is None or expected == value for expected, value in zip(slot, current))
                    for slot, current in zip(saved, projected)))


def _stored_times(conn, sid, size):
    return [row[0] for row in conn.execute("""
        SELECT timestamp FROM messages WHERE session_id=? ORDER BY store_id DESC LIMIT ?
    """, (sid, size))][::-1]


def appended(store, session, chat, view, prefix, slots):
    """Called only by the transaction inserting these specific compacted follow-up rows."""
    base = store.read_metadata_json(_PREFIX + chat)
    if (not isinstance(base, list) or len(base) != 6 or base[0] != session
            or base[2] != view[0].get("message_uid")):
        return
    addresses = _addresses(view)
    if addresses is None:
        return
    times = _stored_times(store.connection, session, len(view) - 1)
    key = "manual_close_tail_v1:" + chat
    if prefix > 1:
        previous = store.read_metadata_json(key)
        if (not isinstance(previous, list) or len(previous) != 3
                or previous[0] != store._compacted_tail_receipt(slots[:prefix])
                or previous[1] != times[:prefix - 1]
                or not _agrees(previous[2], addresses[:prefix])):
            return
        addresses[:prefix] = previous[2]
    # A cold projection may omit the old addresses. Restoring the recorded
    # prefix must not let a later occurrence reuse one of those hidden IDs.
    physical = [row[0] for row in addresses if row[0] is not None]
    admitted = [(row[2], row[3]) for row in addresses if row[2] is not None and row[3] is not None]
    if len(physical) != len(set(physical)) or len(admitted) != len(set(admitted)):
        return
    record = [store._compacted_tail_receipt(slots), times, addresses]
    store.connection.execute("INSERT OR REPLACE INTO metadata(key,value) VALUES (?,?)", (key, json.dumps(record)))


def matches(store, session, chat, view, finalized):
    if (not chat or not 3 <= len(view) <= _LIMIT or type(view[0]) is not dict
            or view[0].get("_compressed_summary") is not True or not view[0].get("message_uid")
            or not isinstance(view[0].get("content"), str) or len(view[0]["content"]) > 16384
            or len(view) % 2 != 1
            or any(not isinstance(msg, dict) or msg.get("role") != ("user" if idx % 2 else "assistant")
                   for idx, msg in enumerate(view[1:], 1))):
        return False
    try:
        with _snapshot(store) as conn:
            if not conn or not _still_finalized(conn, finalized):
                return False
            record = store.read_metadata_json(_PREFIX + chat)
            if not isinstance(record, list) or len(record) != 6:
                return False
            sid, count, uid, body, image, when = record
            if (sid != session or type(count) is not int or uid != view[0].get("message_uid")
                    or body != _digest(view[0].get("content")) or type(when) not in (int, float)
                    or when > finalized.last_finalized_at
                    or any(stamp is not None and stamp >= when for stamp in (finalized.last_reset_at, finalized.last_rollover_at))):
                return False
            witness = store._compacted_tail_witness(session, chat, view)
            if not witness:
                return False
            stamp = store._compacted_tail_receipt(witness[1])
            addresses = _addresses(view)
            tail = store.read_metadata_json("manual_close_tail_v1:" + chat)
            return (addresses is not None and isinstance(tail, list) and len(tail) == 3
                    and tail[0] == stamp and tail[1] == _stored_times(conn, session, len(view) - 1)
                    and _agrees(tail[2], addresses)
                    and _source_image(conn, session, chat, count, len(view) - 1) == image)
    except (sqlite3.Error, KeyError, ValueError, TypeError):
        logger.debug("LCM could not verify the manual save", exc_info=True)
        return False
