"""Registration must not open the database.

Short-lived host processes (cron external workers) call ``discover_plugins()``
and therefore ``register()`` purely for secret-source discovery. If register
binds the engine eagerly, these processes open ``lcm.db`` (and ``-wal``/``-shm``)
and never use the store; at interpreter exit the C-level close is the last
walOpen close, and SQLite performs its normal checkpoint + unlink of
``-wal``/``-shm`` under a live gateway's idle connections — the gateway is left
holding deleted WAL fds and the WAL generation churns on every discovery run.
Binding on first real use removes the recurring stray closer entirely.
"""

import importlib.util
import sqlite3
import sys
from pathlib import Path

import pytest


def _load_plugin_module(name: str):
    repo_root = Path(__file__).resolve().parent.parent
    spec = importlib.util.spec_from_file_location(
        name, str(repo_root / "__init__.py"), submodule_search_locations=[str(repo_root)]
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


class _RecordingCtx:
    def __init__(self):
        self.engine = None

    def register_context_engine(self, engine):
        self.engine = engine


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "home"))


def test_register_does_not_open_or_create_the_database(monkeypatch, tmp_path):
    """A discovery-only register() must not touch lcm.db at all."""
    module = _load_plugin_module("hermes_lcm_lazy_register")
    ctx = _RecordingCtx()

    opened = []
    real_connect = sqlite3.connect

    def spy_connect(database, *args, **kwargs):
        opened.append(str(database))
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", spy_connect)

    module.register(ctx)

    assert ctx.engine is not None
    assert not any(path.endswith("lcm.db") for path in opened)
    assert not (tmp_path / "home" / "lcm.db").exists()


def test_registration_time_reads_do_not_bind(monkeypatch, tmp_path):
    """isinstance and engine.name are what the host reads at registration."""
    from agent.context_engine import ContextEngine

    module = _load_plugin_module("hermes_lcm_lazy_reads")
    ctx = _RecordingCtx()

    opened = []
    real_connect = sqlite3.connect

    def spy_connect(database, *args, **kwargs):
        opened.append(str(database))
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", spy_connect)

    module.register(ctx)

    assert isinstance(ctx.engine, ContextEngine)
    assert ctx.engine.name == "lcm"

    assert not any(path.endswith("lcm.db") for path in opened)


def test_first_real_use_binds_and_opens(monkeypatch, tmp_path):
    """The engine becomes usable exactly once, on first real capability use."""
    module = _load_plugin_module("hermes_lcm_lazy_bind")
    ctx = _RecordingCtx()

    opened = []
    real_connect = sqlite3.connect

    def spy_connect(database, *args, **kwargs):
        opened.append(str(database))
        return real_connect(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, "connect", spy_connect)

    module.register(ctx)
    ctx.engine.bind()
    ctx.engine.bind()

    db_paths = [path for path in opened if path.endswith("lcm.db")]
    assert db_paths, "first use should open lcm.db"
    assert (tmp_path / "home" / "lcm.db").exists()
