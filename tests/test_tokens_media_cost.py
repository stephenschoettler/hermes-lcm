"""Media parts are priced per part, not by their base64 length.

A screenshot's data URI is 80-180K characters, so counting its serialized JSON
as text estimated 20-44K tokens per image while providers bill ~1-4K. A few
screenshots alone then tripped LCM's compaction trigger. The estimate must
also follow Hermes' ``api_content`` sidecar, which is what goes on the wire.
"""

import base64
import json
import os
import sys
import types

import pytest

from hermes_lcm import tokens as tokens_mod
from hermes_lcm.message_content import normalize_content_value
from hermes_lcm.tokens import (
    DEFAULT_MEDIA_PART_TOKENS,
    count_message_tokens,
    count_messages_tokens,
    count_tokens,
)


@pytest.fixture(autouse=True)
def _no_host_cost(monkeypatch):
    # Tests run without hermes-agent; pin the resolver so a stub agent package
    # elsewhere in the suite cannot leak a host price in.
    monkeypatch.setattr(tokens_mod, "_host_image_cost_fn", None)
    monkeypatch.setattr(tokens_mod, "_host_image_cost_resolved", True)


def _screenshot_data_uri(n_bytes: int = 120_000) -> str:
    # Random bytes base64-encode like a real PNG (no compressible runs).
    raw = os.urandom(n_bytes)
    return "data:image/png;base64," + base64.b64encode(raw).decode("ascii")


def _image_turn(text: str, uri: str) -> dict:
    return {
        "role": "user",
        "content": [
            {"type": "text", "text": text},
            {"type": "image_url", "image_url": {"url": uri}},
        ],
    }


def test_image_part_costs_flat_price_not_base64_length():
    uri = _screenshot_data_uri()
    msg = _image_turn("what is on this screen?", uri)
    legacy = 4 + count_tokens(normalize_content_value(msg["content"]))
    est = count_message_tokens(msg)
    assert legacy > 20_000  # the bug: base64 counted as text
    assert DEFAULT_MEDIA_PART_TOKENS <= est < DEFAULT_MEDIA_PART_TOKENS + 100


def test_three_screenshot_session_within_2x_of_real_cost():
    # Provider-calibrated real cost on GamingPC: 640-3,600 tokens per
    # screenshot (agent.log "Image token cost calibrated"). Use 2,400/image
    # as the reference real cost plus the text tokens.
    messages = [{"role": "system", "content": "You are a helpful assistant."}]
    for i in range(3):
        messages.append(_image_turn(f"screenshot {i}: what failed here?", _screenshot_data_uri()))
        messages.append({"role": "assistant", "content": f"Screenshot {i} shows a failed login."})
    text_only = sum(
        4 + count_tokens(m["content"] if isinstance(m["content"], str) else m["content"][0]["text"])
        for m in messages
    )
    real = text_only + 3 * 2_400
    est = count_messages_tokens(messages)
    assert real / 2 <= est <= real * 2, (est, real)
    legacy = sum(4 + count_tokens(normalize_content_value(m["content"])) for m in messages)
    assert legacy > real * 10  # what the old count reported


def test_stored_canonical_json_row_is_priced_the_same():
    # Rows read back from lcm.db carry structured content as canonical JSON text.
    msg = _image_turn("look", _screenshot_data_uri())
    stored = {"role": "user", "content": normalize_content_value(msg["content"])}
    assert isinstance(stored["content"], str)
    assert count_message_tokens(stored) == count_message_tokens(msg)


def test_externalized_image_placeholder_row_counts_flat():
    # After ingest protection the base64 is replaced by a placeholder string;
    # the part is still an image and is billed as one when rehydrated.
    content = [
        {"type": "text", "text": "Image loaded into your context."},
        {
            "type": "image_url",
            "image_url": {"url": "[Externalized LCM ingest payload: kind=ingest_payload; chars=36287; ref=x]"},
        },
    ]
    stored = {"role": "tool", "tool_call_id": "c1", "content": normalize_content_value(content)}
    est = count_message_tokens(stored)
    assert DEFAULT_MEDIA_PART_TOKENS <= est < DEFAULT_MEDIA_PART_TOKENS + 50


@pytest.mark.parametrize(
    "part",
    [
        {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
        {"type": "image", "source": {"type": "base64", "data": "QUFB" * 20_000}},
        {"type": "file", "file": {"file_data": "data:application/pdf;base64," + "QUFB" * 20_000}},
        {"type": "input_file", "file_data": "QUFB" * 20_000},
    ],
)
def test_other_media_part_shapes_count_flat(part):
    msg = {"role": "user", "content": [{"type": "text", "text": "hi"}, part]}
    est = count_message_tokens(msg)
    assert DEFAULT_MEDIA_PART_TOKENS <= est < DEFAULT_MEDIA_PART_TOKENS + 50


def test_text_only_content_unchanged():
    plain = {"role": "user", "content": "hello world " * 200}
    parts = {"role": "user", "content": [{"type": "text", "text": "hello world " * 200}]}
    assert count_message_tokens(plain) == 4 + count_tokens(plain["content"])
    assert count_message_tokens(parts) == 4 + count_tokens(normalize_content_value(parts["content"]))


def test_json_text_that_mentions_images_is_not_decoded():
    # A tool result that is JSON text mentioning a media key but is not a
    # parts list stays text; it must not be discounted.
    payload = json.dumps({"image_url": "x" * 4000, "note": "y"}, sort_keys=True)
    msg = {"role": "tool", "tool_call_id": "c", "content": payload}
    assert count_message_tokens(msg) == 4 + count_tokens(payload)


def test_api_content_sidecar_replaces_content_for_user_rows():
    hook = "\n\n<turn_texture>" + ("x " * 8_000) + "</turn_texture>"
    msg = {"role": "user", "content": "short ask", "api_content": "short ask" + hook}
    assert count_message_tokens(msg) == 4 + count_tokens("short ask" + hook)
    assert count_message_tokens(msg) > count_message_tokens({"role": "user", "content": "short ask"}) + 3_000


def test_api_content_ignored_for_tool_rows_and_non_strings():
    base = {"role": "tool", "tool_call_id": "c", "content": "ok"}
    assert count_message_tokens({**base, "api_content": "y" * 4000}) == count_message_tokens(base)
    user = {"role": "user", "content": "ok"}
    assert count_message_tokens({**user, "api_content": ""}) == count_message_tokens(user)
    assert count_message_tokens({**user, "api_content": ["x"]}) == count_message_tokens(user)


def test_multimodal_tool_result_dict_counts_images_flat():
    content = {
        "_multimodal": True,
        "content": [
            {"type": "text", "text": "screenshot taken"},
            {"type": "image_url", "image_url": {"url": _screenshot_data_uri(60_000)}},
        ],
    }
    est = count_message_tokens({"role": "tool", "tool_call_id": "c", "content": content})
    assert DEFAULT_MEDIA_PART_TOKENS <= est < DEFAULT_MEDIA_PART_TOKENS + 100


def test_uses_hermes_calibrated_cost_when_bound(monkeypatch):
    monkeypatch.setattr(tokens_mod, "_host_image_cost_resolved", False)
    agent_pkg = types.ModuleType("agent")
    agent_pkg.__path__ = []
    cost_mod = types.ModuleType("agent.image_token_cost")
    cost_mod.current_image_token_cost = lambda: 890
    monkeypatch.setitem(sys.modules, "agent.image_token_cost", cost_mod)
    if "agent" not in sys.modules:
        monkeypatch.setitem(sys.modules, "agent", agent_pkg)
    assert tokens_mod.media_part_token_cost() == 890
    msg = _image_turn("hi", _screenshot_data_uri(30_000))
    assert 890 <= count_message_tokens(msg) < 890 + 50


def test_implausible_host_cost_falls_back(monkeypatch):
    monkeypatch.setattr(tokens_mod, "_host_image_cost_fn", lambda: 0)
    assert tokens_mod.media_part_token_cost() == DEFAULT_MEDIA_PART_TOKENS
    monkeypatch.setattr(tokens_mod, "_host_image_cost_fn", lambda: 10_000_000)
    assert tokens_mod.media_part_token_cost() == DEFAULT_MEDIA_PART_TOKENS

    def boom():
        raise RuntimeError("no bound context")

    monkeypatch.setattr(tokens_mod, "_host_image_cost_fn", boom)
    assert tokens_mod.media_part_token_cost() == DEFAULT_MEDIA_PART_TOKENS
