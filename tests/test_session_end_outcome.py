"""Normal bound-writer outcomes and independently visible SQLite state."""

from contextlib import closing, contextmanager
import sqlite3
import threading
import time

import pytest

from hermes_lcm import tokens
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine


SESSION = "physical-save-test"
CONVERSATION = "logical-save-test"
CONTENT = "Preserve this original user input, including trailing spaces.  "
OBSERVED_AT = 1700000000.25
ORIGINAL = (SESSION, CONVERSATION, "user", CONTENT, OBSERVED_AT)
OPEN = [(CONVERSATION, SESSION, None, None)]


def _snapshot(db_path):
    # A distinct read-only connection cannot see either writer's pending changes.
    with closing(sqlite3.connect(f"{db_path.as_uri()}?mode=ro", uri=True)) as reader:
        reader.execute("BEGIN")
        rows = reader.execute(
            "SELECT store_id, session_id, conversation_id, role, content, observed_at "
            "FROM messages ORDER BY store_id"
        ).fetchall()
        lifecycle = reader.execute(
            "SELECT conversation_id, current_session_id, last_finalized_session_id, "
            "last_finalized_at FROM lcm_lifecycle_state ORDER BY conversation_id"
        ).fetchall()
    return rows, lifecycle


@contextmanager
def _hold_write_lock(db_path):
    with closing(sqlite3.connect(db_path, timeout=1, isolation_level=None)) as locker:
        locker.execute("BEGIN IMMEDIATE")
        try:
            yield
        finally:
            locker.rollback()


@pytest.fixture
def bound_writer(tmp_path, monkeypatch):
    monkeypatch.setattr(tokens, "_get_encoder", lambda: None)
    db_path = tmp_path / "lcm.db"
    config = LCMConfig(database_path=str(db_path), empty_lifecycle_gc_enabled=False)
    engine = LCMEngine(config=config, hermes_home=str(tmp_path))
    try:
        engine.on_session_start(SESSION, conversation_id=CONVERSATION, platform="fixture")
        assert _snapshot(db_path) == ([], OPEN)
        yield engine, db_path
    finally:
        engine.shutdown()


def _save(engine):
    return engine.on_session_end(
        SESSION, [{"role": "user", "content": CONTENT, "timestamp": OBSERVED_AT}]
    )


def _assert_outcome(result, ok, stage, reason):
    assert result is not None, f"expected an explicit {stage} save outcome, got None"
    assert (result.ok, result.stage, result.reason) == (ok, stage, reason)
    assert result.ok is ok
    assert bool(result) is ok


def test_session_end_reports_complete_after_saving_original_and_finalizing(bound_writer):
    engine, db_path = bound_writer

    result = _save(engine)

    rows, lifecycle = _snapshot(db_path)
    assert [row[1:] for row in rows] == [ORIGINAL]
    [(conversation, current, finalized, finalized_at)] = lifecycle
    assert (conversation, current, finalized) == (CONVERSATION, None, SESSION)
    assert finalized_at is not None
    _assert_outcome(result, True, "complete", "committed")


def test_session_end_rejects_caller_owned_store_transaction(bound_writer):
    engine, db_path = bound_writer
    store = engine._store
    conn = store.connection
    cursor_before = (engine._ingest_cursor, engine._ingest_cursor_needs_reconcile)
    conn.execute("BEGIN IMMEDIATE")
    try:
        store.append(SESSION, {"role": "user", "content": "caller pending"}, conversation_id=CONVERSATION)
        result = _save(engine)

        _assert_outcome(result, False, "raw", "caller_transaction")
        assert (engine._ingest_cursor, engine._ingest_cursor_needs_reconcile) == cursor_before
        assert conn.in_transaction
        assert [row[0] for row in conn.execute("SELECT content FROM messages")] == ["caller pending"]
        assert _snapshot(db_path) == ([], OPEN)
    finally:
        conn.rollback()

    _assert_outcome(_save(engine), True, "complete", "committed")
    assert [row[1:] for row in _snapshot(db_path)[0]] == [ORIGINAL]


def test_session_end_preserves_caller_owned_lifecycle_transaction(bound_writer):
    engine, db_path = bound_writer
    conn = engine._lifecycle.connection
    # A deferred transaction allows the separate raw writer to commit first.
    conn.execute("BEGIN")
    try:
        result = _save(engine)

        _assert_outcome(result, False, "finalize", "not_finalized")
        assert conn.in_transaction
        rows, lifecycle = _snapshot(db_path)
        assert [row[1:] for row in rows] == [ORIGINAL]
        assert lifecycle == OPEN
    finally:
        conn.rollback()


def test_session_end_reports_raw_lock_without_saving_or_finalizing(bound_writer, monkeypatch):
    engine, db_path = bound_writer
    append = engine._store._append_protected_batch
    errors = []

    def record_append_error(*args, **kwargs):
        try:
            return append(*args, **kwargs)
        except sqlite3.OperationalError as error:
            errors.append(error.sqlite_errorcode)
            raise

    monkeypatch.setattr(engine._store, "_append_protected_batch", record_append_error)
    with _hold_write_lock(db_path):
        started = time.monotonic()
        result = _save(engine)
        elapsed = time.monotonic() - started
        assert _snapshot(db_path) == ([], OPEN)

    assert elapsed < 0.3  # The 50 ms lock budget plus scheduling tolerance.
    assert errors == [sqlite3.SQLITE_BUSY]
    _assert_outcome(result, False, "raw", "sqlite_locked")


def test_session_end_reports_finalize_lock_after_original_is_committed(bound_writer, monkeypatch):
    engine, db_path = bound_writer
    finalize = engine._lifecycle.finalize_session
    committed_before_lock = []
    errors = []

    def finalize_under_lock(*args, **kwargs):
        rows, lifecycle = _snapshot(db_path)
        assert [row[1:] for row in rows] == [ORIGINAL]
        assert lifecycle == OPEN
        committed_before_lock.append(rows)
        with _hold_write_lock(db_path):
            try:
                return finalize(*args, **kwargs)
            except sqlite3.OperationalError as error:
                errors.append(error.sqlite_errorcode)
                raise

    monkeypatch.setattr(engine._lifecycle, "finalize_session", finalize_under_lock)
    result = _save(engine)

    rows, lifecycle = _snapshot(db_path)
    assert [row[1:] for row in rows] == [ORIGINAL]
    assert committed_before_lock == [rows]
    assert lifecycle == OPEN
    assert errors == [sqlite3.SQLITE_BUSY]
    _assert_outcome(result, False, "finalize", "sqlite_locked")


@pytest.mark.parametrize("owner", ["store", "lifecycle"])
def test_session_end_reports_busy_connection_owner_without_saving(bound_writer, owner):
    engine, db_path = bound_writer
    lock = engine._store._write_lock if owner == "store" else engine._lifecycle._lock
    acquired = threading.Event()
    release = threading.Event()

    def hold_owner():
        with lock:
            acquired.set()
            release.wait(timeout=1.0)  # Let a save with an unbounded wait eventually return.

    holder = threading.Thread(target=hold_owner)
    holder.start()
    try:
        assert acquired.wait(timeout=5.0)
        started = time.monotonic()
        result = _save(engine)
        elapsed = time.monotonic() - started

        assert elapsed < 0.3  # The 50 ms lock budget plus scheduling tolerance.
        _assert_outcome(result, False, "flush", "sqlite_locked")
        assert _snapshot(db_path) == ([], OPEN)
    finally:
        release.set()
        holder.join()

    _assert_outcome(_save(engine), True, "complete", "committed")
