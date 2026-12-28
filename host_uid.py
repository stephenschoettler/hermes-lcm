"""Which of the host's messages are already stored, by the host's ``message_uid``.

The host mints ``message_uid`` when it first saves a message and keeps it on every copy of that message, also over a
restart. When it folds one message into another, the result keeps the first one's id and lists the others in
``_absorbed_message_uids``. The store writes both next to the row; this module reads them back.

A lookup covers one session and the sessions it was compacted from: when a compaction opens a new session, the raw
rows stay with the old one while the new session's context starts with that one's last messages.
"""

from __future__ import annotations

import json
import sqlite3
from collections import Counter
from typing import Any, Dict, Hashable, Iterable, List, Mapping, Optional, Sequence

from .db_bootstrap import add_column_if_missing

_BATCH = 500  # ids per query, under SQLite's oldest variable limit (999)
_MAX_ANCESTORS = 8  # a message kept over more compactions than this is stored again, never lost


def ensure_columns(conn: sqlite3.Connection) -> None:
    """Add the two id columns and their indexes. Rows from before them stay NULL until ``bind``."""
    columns = {row[1] for row in conn.execute("PRAGMA table_info(messages)").fetchall()}
    for column in ("host_uid", "host_absorbed_uids"):
        add_column_if_missing(conn, columns, column, f"ALTER TABLE messages ADD COLUMN {column} TEXT")
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_msg_host_uid ON messages(session_id, host_uid) WHERE host_uid IS NOT NULL"
    )
    conn.execute(
        "CREATE INDEX IF NOT EXISTS idx_msg_host_absorbed ON messages(session_id) WHERE host_absorbed_uids IS NOT NULL"
    )


def uids_of(msg: Mapping[str, Any]) -> tuple[str, ...]:
    """The message's own id, then the ids folded into it. ``()`` without an own id: the folded ids alone say
    nothing about the rest of the text."""
    own, absorbed = msg.get("message_uid"), msg.get("_absorbed_message_uids")
    if not (isinstance(own, str) and own):
        return ()
    others = absorbed if isinstance(absorbed, list) else []
    return tuple(dict.fromkeys([own, *(uid for uid in others if isinstance(uid, str) and uid)]))


def column_values(msg: Mapping[str, Any]) -> tuple[Optional[str], Optional[str]]:
    """``(host_uid, host_absorbed_uids)`` for one row; NULL when the host sent none."""
    own, *absorbed = uids_of(msg) or (None,)
    return own, json.dumps(absorbed) if absorbed else None


def _marks(values: Sequence[Any]) -> str:
    return ", ".join("?" * len(values))


def _chain_key(session_id: str) -> str:
    return f"host_uid_chain:{session_id}"


def _chain(store: Any, session_id: str) -> List[str]:
    return [session_id, *(store.read_metadata_json(_chain_key(session_id)) or [])]


def extend_chain(store: Any, parent: str, child: str) -> None:
    """Record that a compaction of ``parent`` opened ``child``. The lifecycle row cannot say this: a branch in the
    same conversation sets it too, and a branch keeps its own copy of the rows."""
    ancestors = [sid for sid in _chain(store, parent) if sid != child][:_MAX_ANCESTORS]
    store.write_metadata_json([_chain_key(child)], json.dumps(ancestors), skip_unchanged=True)


def known(store: Any, session_id: str, uids: Iterable[str]) -> Dict[str, int]:
    """The newest stored row of each id. A missing key means not stored; ``sqlite3.Error`` passes to the caller, so a
    failed read is never an empty answer."""
    conn, sessions = store.connection, _chain(store, session_id)
    wanted = list(dict.fromkeys(uids))
    found: Dict[str, int] = {}
    for start in range(0, len(wanted), _BATCH):
        batch = wanted[start:start + _BATCH]
        found.update(conn.execute(
            f"SELECT host_uid, MAX(store_id) FROM messages WHERE session_id IN ({_marks(sessions)}) "
            f"AND host_uid IN ({_marks(batch)}) GROUP BY host_uid", (*sessions, *batch)).fetchall())
    missing = set(wanted) - found.keys()
    if missing:
        for store_id, raw in conn.execute(
                f"SELECT store_id, host_absorbed_uids FROM messages WHERE session_id IN ({_marks(sessions)}) "
                "AND host_absorbed_uids IS NOT NULL ORDER BY store_id", sessions).fetchall():
            for uid in missing.intersection(json.loads(raw)):
                found[uid] = store_id
    return found


def unbound_rows(store: Any, session_id: str, frontier: int) -> List[int]:
    """The rows without an id that a live message can be, oldest first: those after the compaction ``frontier``, and the
    system prompt, which stays live. Asked as a difference so that both halves are answered from an index:
    ``host_uid IS NULL`` would read every row, past its whole content."""
    sessions = _chain(store, session_id)
    rows = f"SELECT store_id FROM messages WHERE session_id IN ({_marks(sessions)})"
    return [row[0] for row in store.connection.execute(
        f"{rows} AND (store_id > ? OR role = 'system') EXCEPT {rows} AND host_uid > '' ORDER BY store_id",
        (*sessions, frontier, *sessions)).fetchall()]


def rows_after(store: Any, session_id: str, uids: Iterable[str], frontier: int) -> Dict[str, List[int]]:
    """The session's rows of each id after the compaction ``frontier``, oldest first."""
    found: Dict[str, List[int]] = {}
    wanted = list(dict.fromkeys(uids))
    for start in range(0, len(wanted), _BATCH):
        batch = wanted[start:start + _BATCH]
        for uid, store_id in store.connection.execute(
                f"SELECT host_uid, store_id FROM messages WHERE session_id = ? AND host_uid IN ({_marks(batch)}) "
                "AND store_id > ? ORDER BY store_id", (session_id, *batch, frontier)).fetchall():
            found.setdefault(uid, []).append(store_id)
    return found


def bind(store: Any, pairs: Mapping[int, str]) -> None:
    """Give stored rows without an id theirs, as ``{store_id: uid}``. Fills NULL only."""
    with store._write_lock, store.connection as conn:
        conn.executemany("UPDATE messages SET host_uid = ? WHERE store_id = ? AND host_uid IS NULL",
                         [(uid, store_id) for store_id, uid in pairs.items()])


def only_match(messages: Mapping[int, Hashable], rows: Mapping[int, Hashable]) -> Dict[int, int]:
    """Pairs of keys whose text occurs once on each side. None at all when they are in another order there: then
    place proves nothing, and a row out of order would hide the messages after it."""
    count, stored = Counter(messages.values()), Counter(rows.values())
    place = {text: store_id for store_id, text in rows.items()}
    pairs = {idx: place[text] for idx, text in sorted(messages.items()) if count[text] == 1 == stored[text]}
    return pairs if list(pairs.values()) == sorted(pairs.values()) else {}
