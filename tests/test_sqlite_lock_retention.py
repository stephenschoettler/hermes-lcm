"""A live SQLite connection must keep its POSIX locks across permission tightening.

POSIX record locks are per-process and are dropped when the process closes ANY
descriptor to the file, so the check has to come from a second process.
"""

from __future__ import annotations

import os
from pathlib import Path
import sqlite3
import subprocess
import sys

import pytest

import hermes_lcm.sqlite_util as sqlite_util_module

pytestmark = pytest.mark.skipif(os.name != "posix", reason="requires POSIX locks")

_PROBE = """
import sqlite3, sys
conn = sqlite3.connect(sys.argv[1], timeout=0, isolation_level=None)
try:
    conn.execute("BEGIN IMMEDIATE")
except sqlite3.OperationalError as exc:
    print("LOCKED" if "locked" in str(exc).lower() else f"OTHER:{exc}")
else:
    conn.execute("ROLLBACK")
    print("ACQUIRED")
"""


def _artifacts(db_path: Path) -> list[Path]:
    return [db_path, *(db_path.with_name(db_path.name + s) for s in ("-wal", "-shm"))]


def _mode(path: Path) -> int:
    return path.stat().st_mode & 0o777


def _assert_write_lock_held_elsewhere(db_path: Path) -> None:
    result = subprocess.run(
        [sys.executable, "-c", _PROBE, str(db_path)],
        capture_output=True,
        text=True,
        timeout=30,
    )
    assert result.stdout.strip() == "LOCKED", (result.stdout, result.stderr)


@pytest.fixture
def live_writer(tmp_path):
    """A WAL database whose connection holds an open write transaction."""
    db_dir = tmp_path / "db"
    db_dir.mkdir(mode=0o700)
    db_path = db_dir / "lcm.db"
    conn = sqlite3.connect(db_path, isolation_level=None)
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("CREATE TABLE t (v TEXT)")
    for artifact in _artifacts(db_path):
        assert artifact.exists()
    conn.execute("BEGIN IMMEDIATE")
    conn.execute("INSERT INTO t VALUES ('kept')")
    _assert_write_lock_held_elsewhere(db_path)
    try:
        yield db_path, conn
    finally:
        conn.close()


def _commit_and_check(db_path: Path, conn: sqlite3.Connection) -> None:
    conn.execute("COMMIT")
    assert conn.execute("SELECT v FROM t").fetchall() == [("kept",)]
    assert conn.execute("PRAGMA integrity_check").fetchone()[0] == "ok"


def _without_lock_safe_chmod(monkeypatch) -> None:
    monkeypatch.delattr(os, "O_PATH", raising=False)


def test_tightening_keeps_locks_when_lock_safe_path_available(live_writer):
    if not hasattr(os, "O_PATH") or not os.path.isdir("/proc/self/fd"):
        pytest.skip("needs O_PATH and /proc/self/fd")
    db_path, conn = live_writer
    for artifact in _artifacts(db_path):
        artifact.chmod(0o644)

    sqlite_util_module._restrict_existing_sqlite_artifacts(db_path)

    assert [_mode(a) for a in _artifacts(db_path)] == [0o600] * 3
    _assert_write_lock_held_elsewhere(db_path)
    _commit_and_check(db_path, conn)


def test_already_private_artifact_is_never_opened(live_writer, monkeypatch):
    db_path, conn = live_writer
    for artifact in _artifacts(db_path):
        artifact.chmod(0o600)
    _without_lock_safe_chmod(monkeypatch)
    opened: list[str] = []
    real_open = os.open

    def recording_open(path, *args, **kwargs):
        opened.append(os.fspath(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(sqlite_util_module.os, "open", recording_open)

    sqlite_util_module._restrict_existing_sqlite_artifacts(db_path)

    names = {a.name for a in _artifacts(db_path)}
    assert not [p for p in opened if os.path.basename(p) in names], opened
    assert [_mode(a) for a in _artifacts(db_path)] == [0o600] * 3
    _assert_write_lock_held_elsewhere(db_path)
    _commit_and_check(db_path, conn)


def test_refusal_without_lock_safe_path_leaves_mode_and_locks(live_writer, monkeypatch):
    db_path, conn = live_writer
    for artifact in _artifacts(db_path):
        artifact.chmod(0o644)
    _without_lock_safe_chmod(monkeypatch)
    opened: list[str] = []
    real_open = os.open

    def recording_open(path, *args, **kwargs):
        opened.append(os.fspath(path))
        return real_open(path, *args, **kwargs)

    monkeypatch.setattr(sqlite_util_module.os, "open", recording_open)

    with pytest.raises(OSError) as excinfo:
        sqlite_util_module._restrict_existing_sqlite_artifacts(db_path)

    message = str(excinfo.value)
    assert "0644" in message
    assert "chmod 600" in message
    names = {a.name for a in _artifacts(db_path)}
    assert not [p for p in opened if os.path.basename(p) in names], opened
    assert [_mode(a) for a in _artifacts(db_path)] == [0o644] * 3
    _assert_write_lock_held_elsewhere(db_path)
    _commit_and_check(db_path, conn)


@pytest.mark.parametrize("loose", [False, True], ids=["private", "tighten"])
def test_second_store_keeps_wal_generation_across_sibling_close(tmp_path, loose):
    from hermes_lcm.store import MessageStore

    if loose and (not hasattr(os, "O_PATH") or not os.path.isdir("/proc/self/fd")):
        pytest.skip("tightening an existing artifact needs O_PATH and /proc/self/fd")

    db_path = tmp_path / "shared.db"
    first = MessageStore(db_path)
    try:
        first.append("session", {"role": "user", "content": "before"})
        artifacts = _artifacts(db_path)
        if loose:
            for artifact in artifacts:
                artifact.chmod(0o644)
        sidecars = artifacts[1:]
        identities = [(info.st_dev, info.st_ino) for info in map(Path.stat, sidecars)]

        second = MessageStore(db_path)
        try:
            assert [_mode(artifact) for artifact in artifacts] == [0o600] * 3
            subprocess.run(
                [sys.executable, "-c", """
import sqlite3, sys
conn = sqlite3.connect(sys.argv[1], timeout=0)
try:
    assert conn.execute('SELECT content FROM messages').fetchall() == [('before',)]
finally:
    conn.close()
""", str(db_path)],
                check=True,
                timeout=30,
            )
            assert [(info.st_dev, info.st_ino) for info in map(Path.stat, sidecars)] == identities
            first.append("session", {"role": "assistant", "content": "after"})
            assert [row["content"] for row in second.get_range("session")] == ["before", "after"]
            assert first.connection.execute("PRAGMA integrity_check").fetchone()[0] == "ok"
        finally:
            second.close()
    finally:
        first.close()
