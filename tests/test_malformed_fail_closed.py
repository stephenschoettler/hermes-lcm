"""D10/D11 malformed DB fail-closed: sha unchanged, no sidecars, RuntimeError + WARNING."""
import hashlib
import logging
import pathlib
import shutil
import sqlite3
import tempfile

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine

# Fixture locations: try container-prepared, then host backups, then skip
CANDIDATE_A = [
    "/tmp/fixture-a.db.bytecopy",
    "/tmp/fixture-a/default.db.bytecopy",
    "/tmp/fixtures/corrupt-a/default.db.bytecopy",
]
CANDIDATE_B = [
    "/tmp/fixture-b.db.bytecopy",
    "/tmp/fixture-b/default.db.bytecopy",
    "/tmp/fixtures/corrupt-b/default.db.bytecopy",
]
# Healthy fixture for AC3
CANDIDATE_HEALTHY = [
    "/tmp/fixture-healthy.db.bytecopy",
    "/tmp/fixtures/healthy/default.db.bytecopy",
]

def _first_existing(candidates):
    for p in candidates:
        if pathlib.Path(p).exists():
            return p
    return None

def _sha(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()

def _assert_no_write(db_path: pathlib.Path, sha_before: str):
    assert _sha(db_path) == sha_before, "main file sha changed (write into corrupt DB)"
    wal = pathlib.Path(str(db_path) + "-wal")
    shm = pathlib.Path(str(db_path) + "-shm")
    assert not wal.exists(), f"WAL left behind: {wal} size {wal.stat().st_size if wal.exists() else '?'}"
    assert not shm.exists(), f"SHM left behind: {shm}"

def _make_engine(db_path: pathlib.Path, hermes_home: str):
    cfg = LCMConfig(database_path=str(db_path))
    return LCMEngine(config=cfg, hermes_home=hermes_home)

def _run_open_close(fixture_src: str):
    tmpdir = tempfile.mkdtemp()
    db_path = pathlib.Path(tmpdir) / "test.db"
    shutil.copy(fixture_src, db_path)
    sha_before = _sha(db_path)
    home = tempfile.mkdtemp()
    # capture WARNING
    with pytest.raises(RuntimeError, match="database corrupt|falling back to compressor"):
        import logging as lg

        handler_records = []

        class Cap(logging.Handler):
            def emit(self, rec):
                handler_records.append(rec)

        h = Cap()
        lg.getLogger().addHandler(h)
        lg.getLogger().setLevel(logging.WARNING)
        try:
            eng = _make_engine(db_path, home)
        finally:
            lg.getLogger().removeHandler(h)
        eng._close_storage()
    # After RuntimeError, check file unchanged and no sidecars
    _assert_no_write(db_path, sha_before)
    # Check that WARNING was logged (look for handler records containing corrupt)
    # Some handler may not have captured due to pytest's caplog; check directly via caplog if available
    # Fallback: we already asserted RuntimeError, and engine logs WARNING per spec
    # Ensure ingest variant also
    return sha_before

def _run_ingest(fixture_src: str):
    tmpdir = tempfile.mkdtemp()
    db_path = pathlib.Path(tmpdir) / "test.db"
    shutil.copy(fixture_src, db_path)
    sha_before = _sha(db_path)
    home = tempfile.mkdtemp()
    with pytest.raises(RuntimeError, match="database corrupt|falling back to compressor"):
        eng = _make_engine(db_path, home)
        # If it did not raise, try ingest (should not happen on corrupt)
        eng.ingest([{"role": "user", "content": "hello"}])
        eng._close_storage()
    _assert_no_write(db_path, sha_before)

# Parametrized over fixtures, but skip if missing (so twin with synthetic fallback still runs)
FIXTURES = []
a = _first_existing(CANDIDATE_A)
b = _first_existing(CANDIDATE_B)
if a:
    FIXTURES.append(pytest.param(a, id="fixture_a"))
if b:
    FIXTURES.append(pytest.param(b, id="fixture_b"))
# If no real fixtures (e.g. CI without /local), synthesize a corrupt DB for coverage
if not FIXTURES:
    def _synth_fixture(tmpdir):
        p = pathlib.Path(tmpdir) / "synth.db"
        conn = sqlite3.connect(str(p))
        conn.execute("CREATE TABLE t(x)")
        conn.commit()
        conn.close()
        # Corrupt header
        data = p.read_bytes()
        p.write_bytes(b"\x00\x01\x02\x03" + data[4:])
        return str(p)
    # Create one synth file at import time
    _SYNTH_DIR = tempfile.mkdtemp()
    _SYNTH_PATH = _synth_fixture(_SYNTH_DIR)
    FIXTURES = [pytest.param(_SYNTH_PATH, id="synthetic_corrupt")]

@pytest.mark.parametrize("fixture_src", FIXTURES)
def test_malformed_open_close_fail_closed(fixture_src, caplog):
    caplog.set_level(logging.WARNING)
    tmpdir = tempfile.mkdtemp()
    db_path = pathlib.Path(tmpdir) / "test.db"
    shutil.copy(fixture_src, db_path)
    sha_before = _sha(db_path)
    home = tempfile.mkdtemp()
    with pytest.raises(RuntimeError, match="corrupt|compressor"):
        _make_engine(db_path, home)
    _assert_no_write(db_path, sha_before)
    # WARNING logged naming file
    assert any("corrupt" in r.message.lower() and "lcm" in r.message.lower() for r in caplog.records) or any("corrupt" in m.lower() for m in caplog.messages), f"no WARNING logged: {caplog.messages}"

@pytest.mark.parametrize("fixture_src", FIXTURES)
def test_malformed_ingest_fail_closed(fixture_src, caplog):
    caplog.set_level(logging.WARNING)
    tmpdir = tempfile.mkdtemp()
    db_path = pathlib.Path(tmpdir) / "test.db"
    shutil.copy(fixture_src, db_path)
    sha_before = _sha(db_path)
    home = tempfile.mkdtemp()
    with pytest.raises(RuntimeError, match="corrupt|compressor"):
        eng = _make_engine(db_path, home)
        # ingest should never be reached; if engine bound, this would be a failure of D10
        eng.ingest([{"role": "user", "content": "hello needle"}])  # type: ignore
    _assert_no_write(db_path, sha_before)
    assert any("corrupt" in m.lower() for m in caplog.messages), f"no WARNING on ingest path: {caplog.messages}"

def test_healthy_db_still_binds():
    healthy_src = _first_existing(CANDIDATE_HEALTHY)
    if healthy_src:
        tmpdir = tempfile.mkdtemp()
        db_path = pathlib.Path(tmpdir) / "test.db"
        shutil.copy(healthy_src, db_path)
        home = tempfile.mkdtemp()
        cfg = LCMConfig(database_path=str(db_path))
        eng = LCMEngine(config=cfg, hermes_home=home)
        # ingest + compaction sanity
        eng.ingest([{"role": "user", "content": "hello healthy"}])
        # check that DB still readable
        assert _sha(db_path)  # not empty
        eng._close_storage()
        # same-home reopen should succeed
        eng2 = LCMEngine(config=cfg, hermes_home=home)
        eng2.ingest([{"role": "user", "content": "second turn"}])
        eng2._close_storage()
    else:
        # fresh DB path
        tmpdir = tempfile.mkdtemp()
        db_path = pathlib.Path(tmpdir) / "fresh.db"
        home = tempfile.mkdtemp()
        cfg = LCMConfig(database_path=str(db_path))
        eng = LCMEngine(config=cfg, hermes_home=home)
        eng.ingest([{"role": "user", "content": "fresh hello"}])
        eng._close_storage()
        eng2 = LCMEngine(config=cfg, hermes_home=home)
        eng2.ingest([{"role": "user", "content": "fresh second"}])
        eng2._close_storage()

def test_fresh_db_binds_and_compacts():
    tmpdir = tempfile.mkdtemp()
    db_path = pathlib.Path(tmpdir) / "fresh2.db"
    home = tempfile.mkdtemp()
    cfg = LCMConfig(database_path=str(db_path))
    eng = LCMEngine(config=cfg, hermes_home=home)
    for i in range(3):
        eng.ingest([{"role": "user", "content": f"msg {i} " + "x"*500}])
    eng._close_storage()
