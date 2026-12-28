"""Regression coverage for bounded session-end and initialization cleanup."""
import sqlite3
import threading

import pytest

from hermes_lcm import engine as engine_module
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine


@pytest.fixture
def late_close(tmp_path):
    engine = LCMEngine(config=LCMConfig(
        database_path=str(tmp_path / "late.db"), ignore_session_patterns=["cron"],
    ))
    opener = {"role": "user", "content": "normal opener"}
    try:
        engine.on_session_start("reused", platform="cron")
        engine.ingest([{"role": "user", "content": "ignored opener"}])
        engine.on_session_start("reused", platform="cli")
        engine.ingest([opener])
        engine.on_session_start("foreground", platform="cli")
        yield engine, [opener, {"role": "assistant", "content": "final suffix"}]
    finally:
        engine.shutdown()


def test_late_close_bounds_wait_before_prefix_read(late_close):
    engine, history = late_close
    conn = engine._store.connection
    entered, release, finished = threading.Event(), threading.Event(), threading.Event()
    results = []

    def block():
        entered.set()
        release.wait(5)
        return 1

    def hold():
        with engine._store._write_lock:
            conn.execute("SELECT fixture_block()").fetchone()

    def close():
        try:
            results.append(engine.on_session_end("reused", history))
        finally:
            finished.set()

    conn.create_function("fixture_block", 0, block)
    holder = threading.Thread(target=hold)
    closer = threading.Thread(target=close)
    holder.start()
    try:
        assert entered.wait(5)
        closer.start()
        assert finished.wait(0.5), "session end blocked on the prefix read past its 50 ms budget"
        assert results and results[0].reason == "sqlite_locked"
    finally:
        release.set()
        holder.join()
        if closer.ident is not None:
            closer.join()
    assert engine._store.get_session_count("reused") == 1


def test_closed_connection_releases_owner_lock(tmp_path):
    from hermes_lcm.sqlite_util import bounded_sqlite_owners

    engine = LCMEngine(config=LCMConfig(database_path=str(tmp_path / "owner.db")))
    store = engine._store
    owners = [(store.connection, store._write_lock)]
    engine.shutdown()
    with pytest.raises(sqlite3.ProgrammingError, match="closed"):
        with bounded_sqlite_owners(owners, 50):
            pytest.fail("entered scope with a closed connection")

    acquired = []

    def try_owner():
        acquired.append(store._write_lock.acquire(timeout=0.1))
        if acquired[-1]:
            store._write_lock.release()

    peer = threading.Thread(target=try_owner)
    peer.start()
    peer.join()
    assert acquired == [True]


def test_late_close_keeps_outcome_when_finalization_fails(late_close):
    engine, history = late_close
    engine._lifecycle.connection.execute("""
        CREATE TRIGGER fixture_deny_finalize BEFORE UPDATE ON lcm_lifecycle_state
        BEGIN SELECT RAISE(ABORT, 'fixture finalization failure'); END;
    """)
    outcome = engine.on_session_end("reused", history)
    assert (outcome.ok, outcome.stage, outcome.reason) == (False, "binding", "not_current")
    with sqlite3.connect(engine._store.db_path) as peer:
        assert peer.execute(
            "SELECT content FROM messages WHERE session_id='reused' ORDER BY store_id"
        ).fetchall() == [("normal opener",), ("final suffix",)]


def test_interrupt_during_engine_setup_leaves_no_open_storage(tmp_path, monkeypatch):
    engine = LCMEngine.__new__(LCMEngine)

    def interrupt(_patterns):
        raise KeyboardInterrupt("fixture during engine setup")

    monkeypatch.setattr(engine_module, "compile_session_patterns", interrupt)
    try:
        with pytest.raises(KeyboardInterrupt, match="fixture during engine setup"):
            engine.__init__(config=LCMConfig(database_path=str(tmp_path / "init.db")))
        for name in ("_store", "_dag", "_lifecycle"):
            assert getattr(getattr(engine, name, None), "_conn", None) is None
    finally:
        engine._close_storage()
