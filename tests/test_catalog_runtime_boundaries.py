"""Profile and authenticated HTTP policies required for catalog admission."""

import json
import sys
import urllib.request
from contextlib import ExitStack
from email.message import Message
from io import BytesIO
from urllib.response import addinfourl

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.embedding_provider import VoyageError, VoyageProvider
from hermes_lcm.engine import LCMEngine


class _MockHttpResponse(addinfourl):
    msg = "fixture"


def test_config_and_default_database_follow_active_profile(monkeypatch, tmp_path):
    host = pytest.importorskip("hermes_constants")
    launch = tmp_path / "launch"
    first = tmp_path / "first"
    second = tmp_path / "second"
    for home, threshold in ((launch, 0.61), (first, 0.71), (second, 0.81)):
        home.mkdir()
        (home / "config.yaml").write_text(f"lcm:\n  context_threshold: {threshold}\n")
    monkeypatch.setenv("HERMES_HOME", str(launch))
    monkeypatch.delenv("LCM_CONTEXT_THRESHOLD", raising=False)
    monkeypatch.delenv("LCM_DATABASE_PATH", raising=False)

    with ExitStack() as engines:
        for home, threshold in ((first, 0.71), (second, 0.81), (first, 0.71)):
            token = host.set_hermes_home_override(home)
            try:
                engine = LCMEngine()
                engines.callback(engine.shutdown)
                assert engine._config.context_threshold == threshold
                assert engine._store.db_path == home / "lcm.db"
                assert engine._dag.db_path == home / "lcm.db"
                assert (home / "lcm.db").is_file()
                if home == first:
                    first_engine = engine
                else:
                    clone = first_engine.clone_for_agent()
                    engines.callback(clone.shutdown)
                    assert clone._store.db_path == first / "lcm.db"
            finally:
                host.reset_hermes_home_override(token)
    assert LCMConfig.from_env().context_threshold == 0.61
    assert not (launch / "lcm.db").exists()


def test_explicit_config_and_database_overrides(monkeypatch, tmp_path):
    host = pytest.importorskip("hermes_constants")
    active = tmp_path / "active"
    active.mkdir()
    (active / "config.yaml").write_text("lcm:\n  context_threshold: 0.71\n")
    explicit_home = tmp_path / "explicit-home"
    explicit_home.mkdir()
    explicit_db = tmp_path / "operator.db"
    monkeypatch.setenv("LCM_CONTEXT_THRESHOLD", "0.91")
    monkeypatch.setenv("LCM_DATABASE_PATH", str(explicit_db))
    token = host.set_hermes_home_override(active)
    try:
        with ExitStack() as engines:
            configured = LCMEngine(hermes_home=str(explicit_home))
            engines.callback(configured.shutdown)
            assert configured._config.context_threshold == 0.91
            assert configured._store.db_path == explicit_db
            assert configured._store._hermes_home == str(explicit_home)

            # Explicit constructor config/home still beats environment and fallback.
            explicit = LCMEngine(LCMConfig(context_threshold=0.83), str(explicit_home))
            engines.callback(explicit.shutdown)
            assert explicit._config.context_threshold == 0.83
            assert explicit._store.db_path == explicit_home / "lcm.db"
    finally:
        host.reset_hermes_home_override(token)
    assert not (active / "lcm.db").exists()


def test_standalone_home_fallback(monkeypatch, tmp_path):
    monkeypatch.setitem(sys.modules, "hermes_constants", None)
    monkeypatch.setenv("HERMES_HOME", str(tmp_path))
    monkeypatch.delenv("LCM_CONTEXT_THRESHOLD", raising=False)
    monkeypatch.delenv("LCM_DATABASE_PATH", raising=False)
    (tmp_path / "config.yaml").write_text("lcm:\n  context_threshold: 0.73\n")
    engine = LCMEngine()
    try:
        assert engine._config.context_threshold == 0.73
        assert engine._store.db_path == tmp_path / "lcm.db"
    finally:
        engine.shutdown()


@pytest.mark.parametrize("endpoint", ["embeddings", "contextualizedembeddings", "rerank"])
@pytest.mark.parametrize("status", [200, 301, 302, 303, 304, 307, 308, 401])
def test_voyage_default_transport_requests_once_and_refuses_redirects(monkeypatch, endpoint, status):
    monkeypatch.setenv("VOYAGE_API_KEY", "dummy-test-value")
    calls = []
    success_row = {"index": 0, "embedding": [1.0]}
    if endpoint == "rerank":
        success_row = {"index": 0, "relevance_score": 0.9}
    elif endpoint == "contextualizedembeddings":
        success_row = {"index": 0, "data": [success_row]}

    def mock_https_open(self, request):
        assert not calls, "the transport attempted another request"
        calls.append(request)
        headers = Message()
        if 300 <= status < 400:
            headers["Location"] = "/unused"
        body = BytesIO(json.dumps({"data": [success_row]}).encode())
        return _MockHttpResponse(body, headers, request.full_url, status)

    monkeypatch.setattr(urllib.request.HTTPSHandler, "https_open", mock_https_open)
    provider = VoyageProvider("voyage-context-3" if endpoint == "contextualizedembeddings" else "voyage-3")

    def run():
        if endpoint == "rerank":
            return provider.rerank("query", ["document"], timeout=2)
        return provider.embed_query("query")

    if status == 200:
        assert run() == ([(0, 0.9)] if endpoint == "rerank" else [1.0])
    else:
        with pytest.raises(VoyageError) as error:
            run()
        assert error.value.status_code == status
    assert len(calls) == 1
    assert calls[0].full_url == f"https://api.voyageai.com/v1/{endpoint}"
    assert calls[0].get_method() == "POST"
    assert calls[0].get_header("Authorization") == "Bearer dummy-test-value"
