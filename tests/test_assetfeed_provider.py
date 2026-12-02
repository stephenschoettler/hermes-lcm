from __future__ import annotations

import json

import pytest

from hermes_lcm.config import LCMConfig
from hermes_lcm.embedding_provider import (
    AssetFeedProvider,
    EmbeddingProviderError,
    HttpResponse,
    resolve_provider,
)


def _ok(count: int, dim: int = 3) -> HttpResponse:
    # Rows are returned out of order to prove the provider sorts by index.
    rows = [{"index": i, "embedding": [float(i)] * dim} for i in range(count)]
    return HttpResponse(200, {}, json.dumps({"data": list(reversed(rows))}).encode())


class FakeTransport:
    def __init__(self, *responses):
        self.responses = list(responses)
        self.calls = []

    def __call__(self, **kwargs):
        self.calls.append(kwargs)
        return self.responses.pop(0)


def test_documents_are_batched_by_64_and_sent_as_documents(monkeypatch):
    monkeypatch.setenv("ASSETFEED_API_KEY", "test-key")
    transport = FakeTransport(_ok(64), _ok(64), _ok(22))
    provider = AssetFeedProvider("assetfeed/assetfeed-embed-v1", transport=transport)

    vectors = provider.embed_documents([f"t{i}" for i in range(150)])

    assert [len(c["payload"]["input"]) for c in transport.calls] == [64, 64, 22]
    assert {c["payload"]["input_type"] for c in transport.calls} == {"document"}
    assert transport.calls[0]["url"] == "https://api.assetfeed.com/api/v1/models/embeddings"
    assert transport.calls[0]["headers"]["Authorization"] == "Bearer test-key"
    assert len(vectors) == 150
    assert vectors[1] == [1.0, 1.0, 1.0]
    assert provider.dim == 3


def test_document_batches_keep_original_indexes(monkeypatch):
    monkeypatch.setenv("ASSETFEED_API_KEY", "test-key")
    provider = AssetFeedProvider("m", transport=FakeTransport(_ok(64), _ok(1)))
    dispatched = []

    batches = list(
        provider.embed_document_batches(
            ["x"] * 65, before_dispatch=lambda idx: dispatched.append(idx)
        )
    )

    assert [b.indexes[0] for b in batches] == [0, 64]
    assert [len(b.vectors) for b in batches] == [64, 1]
    assert [len(d) for d in dispatched] == [64, 1]


def test_query_uses_query_input_type(monkeypatch):
    monkeypatch.setenv("ASSETFEED_API_KEY", "test-key")
    transport = FakeTransport(_ok(1))
    AssetFeedProvider("m", transport=transport).embed_query("hello")
    assert transport.calls[0]["payload"]["input_type"] == "query"


def test_missing_key_and_http_error_raise(monkeypatch):
    monkeypatch.delenv("ASSETFEED_API_KEY", raising=False)
    with pytest.raises(EmbeddingProviderError, match="ASSETFEED_API_KEY"):
        AssetFeedProvider("m", transport=FakeTransport()).embed_query("q")

    monkeypatch.setenv("ASSETFEED_API_KEY", "test-key")
    failing = FakeTransport(HttpResponse(402, {}, b'{"error": "credits"}'))
    with pytest.raises(EmbeddingProviderError, match="402"):
        AssetFeedProvider("m", transport=failing).embed_query("q")


def test_resolve_provider_assetfeed():
    config = LCMConfig(
        embedding_provider="AssetFeed",
        embedding_model="assetfeed/assetfeed-embed-v1",
    )
    provider = resolve_provider(config)
    assert isinstance(provider, AssetFeedProvider)
    assert provider.base_url == "https://api.assetfeed.com/api/v1/models"
