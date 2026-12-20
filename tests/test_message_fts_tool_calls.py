"""messages_fts indexes tool-call names and arguments, not only ``content``.

Assistant tool calls (file writes, patches, shell commands) usually carry empty
``content``; their text lives only in the ``tool_calls`` JSON column.
"""

import json
import sqlite3
import sys
import types
from pathlib import Path


if "hermes_lcm" not in sys.modules:
    package = types.ModuleType("hermes_lcm")
    package.__path__ = [str(Path(__file__).resolve().parents[1])]
    package.__package__ = "hermes_lcm"
    sys.modules["hermes_lcm"] = package

from hermes_lcm import db_bootstrap
from hermes_lcm.store import MessageStore, build_message_fts_spec


def _tool_call(name, arguments):
    return [{
        "id": "toolu_idtokenxyz",
        "type": "function",
        "function": {"name": name, "arguments": json.dumps(arguments)},
    }]


def _match(conn, term):
    return [row[0] for row in conn.execute(
        "SELECT rowid FROM messages_fts WHERE messages_fts MATCH ? ORDER BY rowid", (term,)
    )]


def _integrity(conn):
    return db_bootstrap.check_external_content_fts_integrity(conn, build_message_fts_spec())["status"]


def test_tool_call_arguments_are_searchable(tmp_path):
    store = MessageStore(tmp_path / "lcm.db")
    sid = store.append("s1", {
        "role": "assistant",
        "content": "",
        "tool_calls": _tool_call("write_file", {
            "path": "/tmp/scene.py",
            "content": "def star():\n    h = obj(p, 'pilgrim star')\n",
        }),
    })
    conn = store.connection

    assert _match(conn, "pilgrim") == [sid]
    assert _match(conn, "write_file") == [sid]
    # JSON escapes are decoded: "\n    h" must not index as "nh".
    assert _match(conn, "nh") == []
    # Call ids are not indexed.
    assert _match(conn, "toolu_idtokenxyz") == []
    results = store.search("pilgrim")
    assert [r["store_id"] for r in results] == [sid]
    assert "pilgrim" in results[0]["snippet"]
    assert _integrity(conn) == "pass"


def test_tool_call_index_follows_update_and_delete(tmp_path):
    store = MessageStore(tmp_path / "lcm.db")
    plain = store.append("s1", {"role": "user", "content": "plain words only"})
    sid = store.append("s1", {
        "role": "assistant",
        "content": "running it",
        "tool_calls": _tool_call("terminal", {"command": "echo zebraquux"}),
    })
    conn = store.connection
    assert _match(conn, "zebraquux") == [sid]

    conn.execute(
        "UPDATE messages SET tool_calls = ? WHERE store_id = ?",
        (json.dumps(_tool_call("terminal", {"command": "echo okapiword"})), sid),
    )
    assert _match(conn, "zebraquux") == []
    assert _match(conn, "okapiword") == [sid]
    assert _match(conn, "running") == [sid]

    conn.execute("UPDATE messages SET content = 'renamed note' WHERE store_id = ?", (sid,))
    assert _match(conn, "okapiword") == [sid]
    assert _match(conn, "running") == []

    conn.execute("DELETE FROM messages WHERE store_id = ?", (sid,))
    assert _match(conn, "okapiword") == []
    assert conn.execute("SELECT COUNT(*) FROM message_tool_search").fetchone()[0] == 0
    assert _match(conn, "plain") == [plain]
    assert _integrity(conn) == "pass"


def test_content_only_index_migrates_and_backfills_tool_text(tmp_path):
    db_path = tmp_path / "lcm.db"
    store = MessageStore(db_path)
    sid = store.append("s1", {
        "role": "assistant",
        "content": "",
        "tool_calls": _tool_call("patch", {"old_string": "a", "new_string": "lanternfish"}),
    })
    conn = store.connection
    # Recreate the legacy layout: content-only index over ``messages``.
    conn.executescript(
        """
        DROP TRIGGER msg_fts_insert; DROP TRIGGER msg_fts_delete; DROP TRIGGER msg_fts_update;
        DROP TABLE messages_fts; DROP VIEW messages_search; DROP TABLE message_tool_search;
        CREATE VIRTUAL TABLE messages_fts USING fts5(content, content="messages", content_rowid="store_id");
        INSERT INTO messages_fts(messages_fts) VALUES('rebuild');
        CREATE TRIGGER msg_fts_insert AFTER INSERT ON messages BEGIN
            INSERT INTO messages_fts(rowid, content) VALUES (new.store_id, new.content);
        END;
        """
    )
    conn.commit()
    assert _match(conn, "lanternfish") == []
    store.close()

    reopened = MessageStore(db_path)
    conn = reopened.connection
    assert _match(conn, "lanternfish") == [sid]
    sql = conn.execute("SELECT sql FROM sqlite_master WHERE name = 'msg_fts_insert'").fetchone()[0]
    assert "message_tool_search" in sql
    assert _integrity(conn) == "pass"
    reopened.close()


def test_tool_search_sidecar_is_a_recognised_core_table(tmp_path):
    assert "message_tool_search" in db_bootstrap._V5_CORE_DERIVED_SIDECARS
