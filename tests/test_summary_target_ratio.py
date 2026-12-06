"""LCMEngine exposes ``summary_target_ratio`` for Hermes core's idle-compaction gate.

Hermes ``agent.turn_context_compaction.idle_compaction_admission`` computes
``int(compressor.threshold_tokens * compressor.summary_target_ratio)`` with no
guard. Without the attribute, enabling ``compression.idle_compact_after_seconds``
on an LCM profile raised AttributeError at turn start (failing the user's turn)
and in the gateway's background idle job.
"""


import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine


def _engine(tmp_path, config=None):
    config = config or LCMConfig()
    config.database_path = str(tmp_path / "lcm_ratio.db")
    e = LCMEngine(config=config)
    e.context_length = 500_000
    e.threshold_tokens = int(500_000 * 0.85)
    return e


def _from_env(monkeypatch, tmp_path, yaml_text):
    home = tmp_path / "hermes"
    home.mkdir()
    (home / "config.yaml").write_text(yaml_text)
    monkeypatch.setenv("HERMES_HOME", str(home))
    return LCMConfig.from_env()


def test_engine_has_default_summary_target_ratio(tmp_path):
    e = _engine(tmp_path)
    assert e.summary_target_ratio == pytest.approx(0.20)
    assert int(e.threshold_tokens * e.summary_target_ratio) == 85_000


def test_from_env_reads_hermes_compression_target_ratio(monkeypatch, tmp_path):
    c = _from_env(monkeypatch, tmp_path, "compression:\n  target_ratio: 0.3\n")
    assert c.summary_target_ratio == pytest.approx(0.3)
    assert c.config_sources["summary_target_ratio"] == "config_yaml:compression.target_ratio"


@pytest.mark.parametrize(
    "raw, expected",
    [("0.05", 0.10), ("0.95", 0.80), ("nope", 0.20), ("true", 0.20)],
)
def test_from_env_clamps_or_ignores_bad_target_ratio(monkeypatch, tmp_path, raw, expected):
    c = _from_env(monkeypatch, tmp_path, f"compression:\n  target_ratio: {raw}\n")
    assert c.summary_target_ratio == pytest.approx(expected)


def test_from_env_without_target_ratio_uses_default(monkeypatch, tmp_path):
    c = _from_env(monkeypatch, tmp_path, "compression:\n  threshold: 0.5\n")
    assert c.summary_target_ratio == pytest.approx(0.20)
    assert c.config_sources["summary_target_ratio"] == "default"


def test_engine_rejects_non_numeric_config_ratio(tmp_path):
    config = LCMConfig()
    config.summary_target_ratio = "0.5"  # type: ignore[assignment]
    e = _engine(tmp_path, config)
    assert e.summary_target_ratio == pytest.approx(0.20)


_HOST_GATE_SCRIPT = r"""
import importlib.util, sys, time, types
from pathlib import Path
host_root, plugin_dir, db = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
sys.path[:] = [host_root] + [p for p in sys.path if p and Path(p).resolve() != plugin_dir.resolve()]
try:
    import agent.turn_context as tc
    import agent.turn_context_compaction as tcc
except Exception as exc:
    print("SKIP", type(exc).__name__, exc); sys.exit(0)
spec = importlib.util.spec_from_file_location(
    "hermes_lcm", plugin_dir / "__init__.py", submodule_search_locations=[str(plugin_dir)])
sys.modules["hermes_lcm"] = importlib.util.module_from_spec(spec)
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
e = LCMEngine(config=LCMConfig(database_path=db))
e.context_length = 500_000
e.threshold_tokens = int(500_000 * 0.85)
agent = types.SimpleNamespace(
    context_compressor=e, compression_enabled=True, compression_idle_compact_after_seconds=14_400,
    session_id="idle-probe", model="probe", _last_activity_ts=time.time() - 20_000)
msgs = [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "yo"}]
tc._preflight_request_tokens = lambda *_a, **_k: 1_000
assert tcc.idle_compaction_admission(agent, msgs, "", 20_000) is None
tc._preflight_request_tokens = lambda *_a, **_k: 200_000
adm = tcc.idle_compaction_admission(agent, msgs, "", 20_000)
assert adm is not None and adm.floor_tokens == 85_000, adm
print("OK")
"""


def test_idle_compaction_admission_accepts_lcm_engine(tmp_path):
    """Run Hermes core's real idle gate against an LCMEngine when the hermes-agent host is present.

    Runs in a subprocess with the host first on ``sys.path``: in-repo, this plugin's own
    top-level ``tools.py`` would otherwise shadow the host's ``tools`` package. Skips under
    CI's stubbed ``agent`` package (no ``turn_context_compaction``).
    """
    import importlib.util
    import os
    import subprocess
    import sys
    from pathlib import Path

    spec = importlib.util.find_spec("agent")
    if spec is None or not spec.submodule_search_locations:
        pytest.skip("needs the hermes-agent host")
    host_root = str(Path(list(spec.submodule_search_locations)[0]).parent)
    plugin_dir = str(Path(__file__).resolve().parent.parent)
    tmp_path.chmod(0o700)
    env = {k: v for k, v in os.environ.items() if k != "PYTHONSAFEPATH"}
    env["HERMES_HOME"] = str(tmp_path)
    result = subprocess.run(
        [sys.executable, "-c", _HOST_GATE_SCRIPT, host_root, plugin_dir, str(tmp_path / "gate.db")],
        cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=120,
    )
    out = result.stdout.strip().splitlines()
    if out and out[-1].startswith("SKIP"):
        pytest.skip(f"needs the hermes-agent host: {out[-1]}")
    assert result.returncode == 0 and out and out[-1] == "OK", result.stdout + result.stderr
