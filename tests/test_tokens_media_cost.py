"""Media parts are priced per part, not by their base64 length.

A screenshot's data URI is 80-180K characters, so counting its serialized JSON
as text estimated 20-44K tokens per image while providers bill ~1-4K. A few
screenshots alone then tripped LCM's compaction trigger. The estimate must
also follow Hermes' ``api_content`` sidecar, which is what goes on the wire.
"""

import base64
import json
import random
import sys
import threading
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
    monkeypatch.delitem(sys.modules, "agent.image_token_cost", raising=False)
    monkeypatch.setattr(tokens_mod, "_host_image_cost_import_attempted", True)
    tokens_mod._content_tokens_cached.cache_clear()
    yield
    tokens_mod._content_tokens_cached.cache_clear()


def _screenshot_data_uri(n_bytes: int = 120_000) -> str:
    # Random bytes base64-encode like a real PNG (no compressible runs).
    raw = random.Random(n_bytes).randbytes(n_bytes)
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
    # Provider-calibrated real cost observed in practice: 640-3,600 tokens per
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
    assert count_message_tokens(stored, stored=True) == count_message_tokens(msg)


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
    est = count_message_tokens(stored, stored=True)
    assert DEFAULT_MEDIA_PART_TOKENS <= est < DEFAULT_MEDIA_PART_TOKENS + 50


@pytest.mark.parametrize(
    "part",
    [
        {"type": "input_image", "image_url": "data:image/png;base64,AAAA"},
        {"type": "image", "source": {"type": "base64", "data": "QUFB" * 20_000}},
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


def _install_host_cost(monkeypatch, fn):
    cost_mod = types.ModuleType("agent.image_token_cost")
    cost_mod.current_image_token_cost = fn
    monkeypatch.setitem(sys.modules, "agent.image_token_cost", cost_mod)
    return cost_mod


def test_uses_hermes_calibrated_cost_when_bound(monkeypatch):
    _install_host_cost(monkeypatch, lambda: 890)
    assert tokens_mod.media_part_token_cost() == 890
    msg = _image_turn("hi", _screenshot_data_uri(30_000))
    assert 890 <= count_message_tokens(msg) < 890 + 50


def test_late_host_import_is_picked_up(monkeypatch):
    # LCM counts before Hermes has imported the module: default price ...
    assert tokens_mod.media_part_token_cost() == DEFAULT_MEDIA_PART_TOKENS
    msg = _image_turn("hi", _screenshot_data_uri(30_000))
    before = count_message_tokens(msg)
    # ... then Hermes imports and calibrates; no reset of private state.
    _install_host_cost(monkeypatch, lambda: 3_200)
    after = count_message_tokens(msg)
    assert after - before == 3_200 - DEFAULT_MEDIA_PART_TOKENS


def test_recalibration_reprices_cached_rows(monkeypatch):
    price = {"v": 900}
    _install_host_cost(monkeypatch, lambda: price["v"])
    stored = {"role": "user", "content": normalize_content_value(
        _image_turn("x", _screenshot_data_uri(20_000))["content"])}
    first = count_message_tokens(stored, stored=True)
    price["v"] = 2_000
    assert count_message_tokens(stored, stored=True) - first == 1_100


def test_concurrent_first_resolution_imports_once(monkeypatch):
    import importlib.abc
    import importlib.util
    import time

    calls = []

    class SlowLoader(importlib.abc.Loader):
        def create_module(self, spec):
            return None

        def exec_module(self, module):
            calls.append(1)
            time.sleep(0.05)
            module.current_image_token_cost = lambda: 777

    class Finder(importlib.abc.MetaPathFinder):
        def find_spec(self, name, path=None, target=None):
            if name == "agent.image_token_cost":
                return importlib.util.spec_from_loader(name, SlowLoader())
            return None

    agent_pkg = types.ModuleType("agent")
    agent_pkg.__path__ = []  # a package, whatever another test left in sys.modules
    monkeypatch.setitem(sys.modules, "agent", agent_pkg)
    monkeypatch.delitem(sys.modules, "agent.image_token_cost", raising=False)
    monkeypatch.setattr(sys, "meta_path", [Finder(), *sys.meta_path])
    monkeypatch.setattr(tokens_mod, "_host_image_cost_import_attempted", False)
    barrier = threading.Barrier(16)
    results = []

    def worker():
        barrier.wait()
        results.append(tokens_mod.media_part_token_cost())

    threads = [threading.Thread(target=worker) for _ in range(16)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    try:
        assert results == [777] * 16
        assert tokens_mod._host_image_cost_import_attempted is True
        assert len(calls) == 1  # the module body ran once despite 16 racing callers
    finally:
        sys.modules.pop("agent.image_token_cost", None)


def test_implausible_host_cost_falls_back(monkeypatch):
    for bad in (lambda: 0, lambda: 10_000_000, lambda: None):
        _install_host_cost(monkeypatch, bad)
        assert tokens_mod.media_part_token_cost() == DEFAULT_MEDIA_PART_TOKENS

    def boom():
        raise RuntimeError("no bound context")

    _install_host_cost(monkeypatch, boom)
    assert tokens_mod.media_part_token_cost() == DEFAULT_MEDIA_PART_TOKENS


# --- Ordinary JSON must keep its text count (Neon review finding 1/2/7) ---

_BIG = "def f():\n    return 1\n" * 4_000


@pytest.mark.parametrize(
    "value",
    [
        [{"file": "app.py", "body": _BIG}],
        [{"id": 1, "image_url": "https://x/y.png", "description": _BIG}],
        [{"type": "file", "name": "f.py", "path": "src/f.py", "body": _BIG}],
        {"content": [{"type": "image_url", "image_url": {"url": "https://x"}}], "body": _BIG},
        [{"name": f"f{i}.py", "path": f"src/f{i}.py", "type": "file"} for i in range(50)],
        [{"id": i, "image_url": f"https://cdn/{i}.png"} for i in range(50)],
    ],
)
def test_ordinary_json_tool_output_is_counted_as_text(value):
    text = json.dumps(value, ensure_ascii=False, sort_keys=True)
    assert text == normalize_content_value(value)
    msg = {"role": "tool", "tool_call_id": "c", "content": text}
    assert count_message_tokens(msg) == 4 + count_tokens(text)


def test_canonical_json_in_api_content_is_text():
    parts = [{"type": "text", "text": _BIG}, {"type": "image_url", "image_url": {"url": "data:image/png;base64,AA"}}]
    sidecar = normalize_content_value(parts)
    msg = {"role": "user", "content": "x", "api_content": sidecar}
    assert count_message_tokens(msg) == 4 + count_tokens(sidecar)


def test_api_content_on_assistant_rows():
    msg = {"role": "assistant", "content": "a", "api_content": "a" + " pad" * 2_000}
    assert count_message_tokens(msg) == 4 + count_tokens(msg["api_content"])


# --- More media shapes (finding 6) ---

_B64 = "QUFB" * 30_000


@pytest.mark.parametrize(
    "part",
    [
        {"type": "image_file", "image_file": {"file_id": "file-1"}},
    ],
)
def test_more_media_shapes_flat_live_and_stored(part):
    live = {"role": "user", "content": [{"type": "text", "text": "hi"}, part]}
    stored = {"role": "user", "content": normalize_content_value(live["content"])}
    est = count_message_tokens(live)
    assert DEFAULT_MEDIA_PART_TOKENS <= est < DEFAULT_MEDIA_PART_TOKENS + 50
    assert count_message_tokens(stored, stored=True) == est


@pytest.mark.parametrize(
    "part",
    [
        {"type": "input_audio", "input_audio": {"data": _B64, "format": "wav"}},
        {"type": "audio_url", "audio_url": {"url": "data:audio/wav;base64," + _B64}},
        {"type": "video_url", "video_url": {"url": "data:video/mp4;base64," + _B64}},
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": _B64}},
    ],
)
def test_non_image_media_sized_live_and_stored(part):
    # Documents, audio and video are billed by size, not at the image price.
    live = {"role": "user", "content": [{"type": "text", "text": "hi"}, part]}
    stored = {"role": "user", "content": normalize_content_value(live["content"])}
    est = count_message_tokens(live)
    assert est >= len(_B64) // 4
    assert count_message_tokens(stored, stored=True) == est


def test_text_sourced_document_is_text():
    part = {"type": "document", "source": {"type": "text", "media_type": "text/plain", "data": _BIG}}
    msg = {"role": "user", "content": [part]}
    assert count_message_tokens(msg) > 5_000


def test_media_only_content_list():
    msg = {"role": "user", "content": [{"type": "image_url", "image_url": {"url": _screenshot_data_uri(40_000)}}]}
    assert count_message_tokens(msg) == 4 + DEFAULT_MEDIA_PART_TOKENS


def test_nested_anthropic_tool_result_image():
    block = {
        "type": "tool_result",
        "tool_use_id": "t1",
        "content": [
            {"type": "text", "text": "shot"},
            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _B64}},
        ],
    }
    msg = {"role": "user", "content": [block]}
    est = count_message_tokens(msg)
    assert DEFAULT_MEDIA_PART_TOKENS <= est < DEFAULT_MEDIA_PART_TOKENS + 80


def test_anthropic_content_blocks_images_counted():
    msg = {
        "role": "assistant",
        "content": "ok",
        "_anthropic_content_blocks": [{"type": "image", "source": {"type": "base64", "data": "AA"}}],
    }
    assert count_message_tokens(msg) == 4 + count_tokens("ok") + DEFAULT_MEDIA_PART_TOKENS


# --- Responses function_call_output (finding 3) ---


def test_function_call_output_string_counts_text():
    msg = {"type": "function_call_output", "call_id": "c1", "output": _BIG}
    assert count_message_tokens(msg) == 4 + count_tokens(_BIG)


def test_function_call_output_parts_count_text_and_images():
    msg = {
        "type": "function_call_output",
        "call_id": "c1",
        "output": [
            {"type": "input_text", "text": _BIG},
            {"type": "input_image", "image_url": "data:image/png;base64," + _B64},
        ],
    }
    est = count_message_tokens(msg)
    text_only = count_tokens(normalize_content_value([{"type": "input_text", "text": _BIG}]))
    assert est == 4 + text_only + DEFAULT_MEDIA_PART_TOKENS


def test_multimodal_text_summary_is_what_counts():
    content = {
        "_multimodal": True,
        "text_summary": "Screenshot of the login page.",
        "content": [
            {"type": "text", "text": "x " * 5_000},
            {"type": "image_url", "image_url": {"url": _screenshot_data_uri(20_000)}},
        ],
    }
    msg = {"role": "tool", "tool_call_id": "c", "content": content}
    assert count_message_tokens(msg) == 4 + count_tokens(content["text_summary"]) + DEFAULT_MEDIA_PART_TOKENS
    stored = {**msg, "content": normalize_content_value(content)}
    assert count_message_tokens(stored, stored=True) == count_message_tokens(msg)


# --- End to end: the preflight trigger (finding 9.5) ---


def _preflight_engine(tmp_path, threshold):
    from hermes_lcm.config import LCMConfig
    from hermes_lcm.engine import LCMEngine

    config = LCMConfig()
    config.fresh_tail_count = 4
    config.leaf_chunk_tokens = 100
    config.database_path = str(tmp_path / "lcm_media.db")
    engine = LCMEngine(config=config)
    engine._session_id = "media-session"
    engine.context_length = 200_000
    engine.threshold_tokens = threshold
    return engine


def _screenshot_session(n_images=3, chatter=12):
    messages = [{"role": "system", "content": "sys"}]
    for i in range(chatter):
        messages.append({"role": "user", "content": f"question {i} " + "word " * 40})
        messages.append({"role": "assistant", "content": f"answer {i} " + "word " * 40})
    for i in range(n_images):
        messages.append(_image_turn(f"screenshot {i}", _screenshot_data_uri()))
        messages.append({"role": "assistant", "content": f"seen {i}"})
    return messages


def test_preflight_screenshots_alone_do_not_trip_trigger(tmp_path):
    # Old count: three 120KB screenshots ~ 120K est, over a 50K trigger.
    engine = _preflight_engine(tmp_path, threshold=50_000)
    try:
        messages = _screenshot_session()
        assert count_messages_tokens(messages) < 50_000
        assert engine.should_compress_preflight(messages) is False
    finally:
        engine.shutdown()


def test_preflight_hook_text_in_api_content_can_trip_trigger(tmp_path):
    engine = _preflight_engine(tmp_path, threshold=20_000)
    try:
        messages = _screenshot_session(n_images=0)
        base = count_messages_tokens(messages)
        assert base < 20_000
        hook = "\n\n<turn_texture>" + "hook text " * 3_000 + "</turn_texture>"
        for m in messages:
            if m["role"] == "user":
                m["api_content"] = m["content"] + hook
        assert count_messages_tokens(messages) > 20_000
        assert engine.should_compress_preflight(messages) is True
    finally:
        engine.shutdown()


# --- Round 2: typed records that are not provider parts stay text ---


@pytest.mark.parametrize(
    "item",
    [
        {"type": "image", "url": "https://cms/x.png", "caption": _BIG},
        {"type": "file", "file": {"url": "https://notion/x"}, "body": _BIG},
        {"type": "document", "source": {"type": "file", "path": "docs/arch.md"}, "text": _BIG},
        {"type": "document", "source": {"type": "url", "url": "https://x"}, "content": _BIG},
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "AAAA"}, "context": _BIG},
        {"type": "image_url", "image_url": {"url": "https://x"}, "ocr_text": _BIG},
        {"type": "audio_url", "audio_url": {"url": "https://x"}, "transcript": _BIG},
        {"type": "video_url", "video_url": "https://x", "transcript": _BIG},
    ],
)
def test_typed_records_with_extra_fields_keep_their_text(item):
    for value in ([item], [item] + [dict(item, **{"type": item["type"]}) for _ in range(3)]):
        text = normalize_content_value(value)
        msg = {"role": "tool", "tool_call_id": "c", "content": text}
        assert count_message_tokens(msg) == 4 + count_tokens(text)


@pytest.mark.parametrize(
    "item",
    [
        {"type": "image", "url": "https://cms/x.png"},
        {"type": "file", "file": {"url": "https://notion/x"}, "name": "x"},
        {"type": "document", "source": {"type": "url", "url": "https://x", "title": "t"}},
    ],
)
def test_listings_of_small_typed_records_are_not_inflated(item):
    value = [dict(item) for _ in range(50)]
    text = normalize_content_value(value)
    msg = {"role": "tool", "tool_call_id": "c", "content": text}
    assert count_message_tokens(msg) == 4 + count_tokens(text)


@pytest.mark.parametrize("kind", ["audio", "video"])
def test_mcp_audio_and_video_parts_are_sized(kind):
    part = {"type": kind, "data": _B64, "mimeType": f"{kind}/mp4"}
    live = {"role": "tool", "tool_call_id": "c", "content": [{"type": "text", "text": "clip"}, part]}
    est = count_message_tokens(live)
    assert est >= len(_B64) // 4
    stored = {**live, "content": normalize_content_value(live["content"])}
    assert count_message_tokens(stored, stored=True) == est


def test_mixed_live_list_with_bare_strings_and_untyped_dicts():
    img = {"type": "image_url", "image_url": {"url": _screenshot_data_uri(60_000)}}
    for content in (["look at this:", img], [{"text": "look"}, img]):
        est = count_message_tokens({"role": "user", "content": content})
        assert DEFAULT_MEDIA_PART_TOKENS <= est < DEFAULT_MEDIA_PART_TOKENS + 50


@pytest.mark.parametrize("bad_type", [["x"], {"a": 1}, 3, None])
def test_unhashable_or_odd_part_types_do_not_crash(bad_type):
    parts = [{"type": bad_type, "text": "x"}, {"type": "image_url", "image_url": {"url": "data:,"}}]
    for msg in (
        {"role": "user", "content": parts},
        {"role": "tool", "tool_call_id": "c", "content": {"_multimodal": True, "content": parts}},
        {"role": "assistant", "content": "x", "_anthropic_content_blocks": parts},
        {"role": "user", "content": [{"type": "tool_result", "content": parts}]},
    ):
        assert count_message_tokens(msg) > 0


def test_preflight_uses_calibrated_host_cost(tmp_path, monkeypatch):
    engine = _preflight_engine(tmp_path, threshold=15_000)
    try:
        messages = _screenshot_session(n_images=3, chatter=2)
        _install_host_cost(monkeypatch, lambda: 900)
        assert count_messages_tokens(messages) < 15_000
        assert engine.should_compress_preflight(messages) is False
        _install_host_cost(monkeypatch, lambda: 6_000)  # e.g. a local mmproj model
        assert count_messages_tokens(messages) > 15_000
        assert engine.should_compress_preflight(messages) is True
    finally:
        engine.shutdown()


def test_sdk_dump_null_fields_still_count_as_media():
    image = {"type": "image", "data": _B64, "mimeType": "image/png", "annotations": None, "_meta": None}
    est = count_message_tokens({"role": "user", "content": [image]})
    assert DEFAULT_MEDIA_PART_TOKENS <= est < DEFAULT_MEDIA_PART_TOKENS + 20
    for part in (
        {"type": "audio", "data": _B64, "mimeType": "audio/wav", "meta": None},
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": _B64},
         "context": None, "title": None, "citations": None},
        {"type": "file", "file": {"file_data": "data:application/pdf;base64," + _B64, "format": "application/pdf"}},
    ):
        # Sized from the payload (~4 bytes/token), not the base64 tokenization.
        est = count_message_tokens({"role": "user", "content": [part]})
        assert len(_B64) // 4 <= est < len(_B64) // 4 + 60, part["type"]


def test_populated_meta_or_context_keeps_text():
    for part in (
        {"type": "image", "data": "QUFB", "mimeType": "image/png", "_meta": {"note": _BIG}},
        {"type": "document", "source": {"type": "base64", "media_type": "application/pdf", "data": "QUFB"},
         "context": "short context"},
    ):
        text = normalize_content_value([part])
        assert count_message_tokens({"role": "user", "content": [part]}) == 4 + count_tokens(text)


def test_text_attachment_is_sized_and_still_trips_preflight(tmp_path):
    # 240K characters of attached text is ~60K tokens, not one image.
    data = base64.b64encode(("word " * 48_000).encode()).decode("ascii")
    attachment = {"type": "input_file", "filename": "notes.txt", "file_data": "data:text/plain;base64," + data}
    messages = _screenshot_session(n_images=0)
    messages.append({"role": "user", "content": [{"type": "text", "text": "summarize"}, attachment]})
    assert count_message_tokens(messages[-1]) >= 60_000
    engine = _preflight_engine(tmp_path, threshold=20_000)
    try:
        assert engine.should_compress_preflight(messages) is True
    finally:
        engine.shutdown()


@pytest.mark.parametrize(
    "part",
    [
        {"type": "input_file", "file_id": "file-abc123"},
        {"type": "file", "file": {"file_id": "file-abc123"}},
        {"type": "document", "source": {"type": "url", "url": "https://example.com/report.pdf"}},
    ],
)
def test_file_by_reference_keeps_the_flat_floor(part):
    # The size is unknown, so the part must not be priced as its short id.
    est = count_message_tokens({"role": "user", "content": [part]})
    assert est == 4 + DEFAULT_MEDIA_PART_TOKENS


def test_externalized_file_placeholder_prices_original_length():
    placeholder = "[Externalized LCM ingest payload: kind=ingest_payload; chars=400028; ref=x.json]"
    msg = {"role": "user", "content": [{"type": "file", "file": {"file_data": placeholder}}]}
    assert count_message_tokens(msg) >= 400_028 // 4


def test_live_json_string_describing_media_is_text():
    pasted = normalize_content_value(_image_turn("x", _screenshot_data_uri())["content"])
    msg = {"role": "user", "content": pasted}
    assert count_message_tokens(msg) == 4 + count_tokens(pasted)
    assert count_message_tokens(msg) > 30_000


def test_anthropic_blocks_are_not_charged_twice():
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": _B64}}
    msg = {"role": "tool", "tool_call_id": "c", "content": [image], "_anthropic_content_blocks": [image]}
    assert count_message_tokens(msg) == 4 + DEFAULT_MEDIA_PART_TOKENS


def test_stored_fresh_tail_prices_images_flat(tmp_path):
    # Rows reloaded from lcm.db hold the parts as JSON text; the token-capped
    # tail must not treat a screenshot as 40K tokens of text.
    engine = _preflight_engine(tmp_path, threshold=50_000)
    try:
        engine._config.fresh_tail_max_tokens = 5_000
        messages = _screenshot_session(n_images=1, chatter=1)
        engine._store.append_batch("media-session", messages)
        tail, boundary = engine._get_session_fresh_tail("media-session")
        assert len(tail) == 4
        assert boundary.tokens < 5_000
    finally:
        engine.shutdown()
