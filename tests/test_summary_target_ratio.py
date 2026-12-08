"""LCMEngine exposes ``summary_target_ratio`` for Hermes core's idle-compaction gate.

Hermes ``agent.turn_context_compaction.idle_compaction_admission`` computes
``int(compressor.threshold_tokens * compressor.summary_target_ratio)`` with no
guard. Without the attribute, enabling ``compression.idle_compact_after_seconds``
on an LCM profile raised AttributeError at turn start (failing the user's turn)
and in the gateway's background idle job.
"""

import importlib.util
import os
import subprocess
import sys
from pathlib import Path

import pytest

from hermes_lcm.config import LCMConfig, coerce_summary_target_ratio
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


@pytest.mark.parametrize("raw, expected", [("0.05", 0.10), ("0.95", 0.80), ("1", 0.80)])
def test_from_env_clamps_target_ratio(monkeypatch, tmp_path, raw, expected):
    c = _from_env(monkeypatch, tmp_path, f"compression:\n  target_ratio: {raw}\n")
    assert c.summary_target_ratio == pytest.approx(expected)
    assert c.config_sources["summary_target_ratio"] == "config_yaml:compression.target_ratio"


@pytest.mark.parametrize("raw", ["nope", "true", "false", "null", ".nan", ".inf", "-.inf", "'nan'", "'inf'"])
def test_from_env_ignores_unusable_target_ratio(monkeypatch, tmp_path, raw):
    c = _from_env(monkeypatch, tmp_path, f"compression:\n  target_ratio: {raw}\n")
    assert c.summary_target_ratio == pytest.approx(0.20)
    assert c.config_sources["summary_target_ratio"] == "default"


def test_from_env_without_target_ratio_uses_default(monkeypatch, tmp_path):
    c = _from_env(monkeypatch, tmp_path, "compression:\n  threshold: 0.5\n")
    assert c.summary_target_ratio == pytest.approx(0.20)
    assert c.config_sources["summary_target_ratio"] == "default"


@pytest.mark.parametrize(
    "value, expected",
    [
        (0.35, 0.35), (0.01, 0.10), (5, 0.80), ("0.5", 0.5),
        (True, None), (False, None), (None, None), ("x", None),
        (float("nan"), None), (float("inf"), None), (float("-inf"), None),
    ],
)
def test_coerce_summary_target_ratio(value, expected):
    got = coerce_summary_target_ratio(value)
    if expected is None:
        assert got is None
    else:
        assert got == pytest.approx(expected)


@pytest.mark.parametrize(
    "value, expected",
    [(0.01, 0.10), (0.95, 0.80), (True, 0.20), (False, 0.20), (float("nan"), 0.20), ([0.5], 0.20)],
)
def test_engine_clamps_or_defaults_config_ratio(tmp_path, value, expected):
    config = LCMConfig()
    config.summary_target_ratio = value  # type: ignore[assignment]
    e = _engine(tmp_path, config)
    assert e.summary_target_ratio == pytest.approx(expected)


def test_clone_keeps_live_applied_ratio(tmp_path):
    e = _engine(tmp_path)
    e.summary_target_ratio = 0.4  # what the host's live compression-config apply does
    clone = e.clone_for_agent()
    assert clone.summary_target_ratio == pytest.approx(0.4)


_HOST_GATE_SCRIPT = r"""
import importlib.util, sys, time, types
from pathlib import Path
host_root, plugin_dir, db = sys.argv[1], Path(sys.argv[2]), sys.argv[3]
# Host first: in-repo, this plugin's own top-level tools.py would shadow the host's tools package.
sys.path[:] = [host_root] + [p for p in sys.path if p and Path(p).resolve() != plugin_dir.resolve()]
import agent.turn_context as tc
import agent.turn_context_compaction as tcc
spec = importlib.util.spec_from_file_location(
    "hermes_lcm", plugin_dir / "__init__.py", submodule_search_locations=[str(plugin_dir)])
sys.modules["hermes_lcm"] = importlib.util.module_from_spec(spec)
from hermes_lcm.config import LCMConfig
from hermes_lcm.engine import LCMEngine
cfg = LCMConfig.from_env()  # reads $HERMES_HOME/config.yaml: compression.target_ratio 0.25
assert cfg.config_sources["summary_target_ratio"] == "config_yaml:compression.target_ratio", cfg.config_sources
cfg.database_path = db
e = LCMEngine(config=cfg)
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
assert adm is not None and adm.floor_tokens == 106_250, adm
print("OK")
"""


def _host_root():
    """The hermes-agent checkout providing ``agent``, or None under CI's stub (no host gate module)."""
    spec = importlib.util.find_spec("agent")
    if spec is None or not spec.submodule_search_locations:
        return None
    root = Path(list(spec.submodule_search_locations)[0])
    return root.parent if (root / "turn_context_compaction.py").is_file() else None


def test_idle_compaction_admission_accepts_lcm_engine(tmp_path):
    """Hermes core's real idle gate, fed an LCMEngine built from config.yaml via from_env().

    Runs in a subprocess so the host's ``tools`` package is not shadowed by this repo's
    ``tools.py``. Skips only when no host provides ``agent/turn_context_compaction.py``
    (CI stubs ``agent``); a real host import failure fails the test.
    """
    host_root = _host_root()
    if host_root is None:
        pytest.skip("needs the hermes-agent host (agent/turn_context_compaction.py)")
    plugin_dir = str(Path(__file__).resolve().parent.parent)
    tmp_path.chmod(0o700)
    (tmp_path / "config.yaml").write_text("compression:\n  target_ratio: 0.25\n")
    env = {k: v for k, v in os.environ.items() if not k.startswith("LCM_")}
    env["HERMES_HOME"] = str(tmp_path)
    result = subprocess.run(
        [sys.executable, "-c", _HOST_GATE_SCRIPT, str(host_root), plugin_dir, str(tmp_path / "gate.db")],
        cwd=str(tmp_path), env=env, capture_output=True, text=True, timeout=120,
    )
    out = result.stdout.strip().splitlines()
    assert result.returncode == 0 and out and out[-1] == "OK", result.stdout + result.stderr
