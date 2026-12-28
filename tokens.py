"""Token counting utilities for LCM.

Uses tiktoken when available, falls back to char-based estimate.
"""

import json
import logging
import re
import sys
import threading
from functools import lru_cache
from typing import Any, Dict, List

from .message_content import normalize_content_value

logger = logging.getLogger(__name__)

_CHARS_PER_TOKEN = 4
_encoder = None
_encoder_ready = False
_encoder_lock = threading.Lock()
_encoder_thread = None
# Cache-key generation, bumped (under _encoder_lock) when the real encoder is
# adopted. The memoized count is keyed on (text, generation), so an estimator
# result computed before adoption can only ever be inserted under the old
# generation: a cache_clear() alone cannot stop an in-flight LRU miss from
# repopulating the cache with a stale estimate *after* the clear, but a stale
# insert under a dead key is unreachable by post-adoption lookups.
_encoder_generation = 0

# Bound on how long a count_tokens() caller will wait for the FIRST encoder
# load. tiktoken.get_encoding() downloads the BPE file over the network when
# it is not already cached on disk; on restricted-egress hosts that request
# can hang for minutes before failing (measured: ~127s per fresh process in a
# production deployment), and _get_encoder() sits on the host's post-turn
# hook path -- so the hang blocked reply delivery. Callers that hit the bound
# use the char-based estimate; the real encoder is adopted (and the count
# cache cleared) whenever the background load completes.
_ENCODER_FIRST_WAIT_S = 2.0


def _load_encoder():
    """The (possibly network-backed) tiktoken load. Patchable in tests."""
    import tiktoken
    return tiktoken.get_encoding("cl100k_base")


def _encoder_loader() -> None:
    global _encoder, _encoder_ready, _encoder_generation
    enc = None
    try:
        enc = _load_encoder()
    except Exception:
        logger.debug("tiktoken not available, using char-based estimates")
    with _encoder_lock:
        _encoder = enc
        _encoder_ready = True
        if enc is not None:
            # Counts for identical text change estimator -> encoder on
            # adoption; bumping the generation retires every pre-adoption
            # cache key, including ones an in-flight miss has yet to insert.
            _encoder_generation += 1
    if enc is not None:
        # Memory hygiene only (correctness comes from the generation key):
        # evict the now-unreachable old-generation entries.
        _count_tokens_cached.cache_clear()
        _content_tokens_cached.cache_clear()


def _get_encoder():
    """Return the tiktoken encoder, never blocking on unbounded network I/O.

    The load runs in a daemon thread. The first caller waits briefly
    (_ENCODER_FIRST_WAIT_S) so the common already-cached-on-disk case still
    gets exact counts immediately; after that, callers never wait -- they use
    the estimator until the loader finishes.
    """
    global _encoder_thread
    if _encoder_ready:
        return _encoder
    first = False
    with _encoder_lock:
        if _encoder_ready:
            return _encoder
        if _encoder_thread is None:
            _encoder_thread = threading.Thread(
                target=_encoder_loader, name="lcm-tiktoken-load", daemon=True
            )
            _encoder_thread.start()
            first = True
    if first:
        _encoder_thread.join(timeout=_ENCODER_FIRST_WAIT_S)
    return _encoder if _encoder_ready else None


def _fallback_token_estimate(text: str) -> int:
    # Latin text is ~4 chars/token, but CJK and other non-Latin scripts
    # tokenize far denser (~1-2 tokens/char). A flat len//4 undercounts them
    # ~3-4x, so preflight under-triggers and assembly can overflow the real
    # budget. ASCII-only text is overwhelmingly common and can use the cheap
    # legacy estimate without scanning every character.
    length = len(text)
    if length == 0:
        return 0
    if text.isascii():
        return length // _CHARS_PER_TOKEN + 1
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    ratio = non_ascii / length
    if ratio >= 0.5:
        divisor = 1.5
    elif ratio >= 0.2:
        divisor = 2.5
    else:
        divisor = _CHARS_PER_TOKEN
    return int(length / divisor) + 1


def _count_tokens_core(text) -> int:
    enc = _get_encoder()
    if enc is not None:
        try:
            return len(enc.encode(text))
        except Exception:
            pass
    if isinstance(text, str):
        return _fallback_token_estimate(text)
    return len(text) // _CHARS_PER_TOKEN + 1


@lru_cache(maxsize=2048)
def _count_tokens_cached(text: str, generation: int) -> int:
    # tiktoken encoding is the dominant per-turn cost: assembly and preflight
    # re-count the same content many times per turn. The counting function is
    # stable within one encoder generation (see _encoder_generation), so a
    # (content, generation) key is stable.
    return _count_tokens_core(text)


# Cap what the LRU may retain by reference. Very large strings are the ones
# least likely to recur identically, and caching them would still let the
# bounded LRU pin unnecessary memory; count those uncached (cost is
# proportional to size either way).
_MAX_CACHEABLE_TOKEN_TEXT_CHARS = 32_768


def count_tokens(text) -> int:
    """Count tokens in a string."""
    if not text:
        return 0
    # Only strings are memoized. Callers may pass non-string, unhashable values
    # (e.g. tool_call arguments as a dict); preserve the legacy tolerance by
    # counting those uncached rather than feeding them to the LRU.
    if isinstance(text, str) and len(text) <= _MAX_CACHEABLE_TOKEN_TEXT_CHARS:
        return _count_tokens_cached(text, _encoder_generation)
    return _count_tokens_core(text)


# ---------------------------------------------------------------------------
# Media parts
#
# Providers bill an image per part, not by the length of its base64 payload.
# Counting the serialized JSON as text estimated a single screenshot at 20-44K
# tokens against a real cost of ~0.6-3.6K, which tripped the compaction trigger
# by itself. Only well-formed provider *image* parts are priced flat; documents,
# files, audio and video are billed by their size, so they are priced from their
# payload length the way hermes-agent's estimator prices them (its wire shadow
# strips only image payloads; every other part is counted as text at ~4 bytes
# per token). Anything that is not a well-formed provider part (including
# ordinary JSON tool output that happens to mention "file" or "image_url") keeps
# its text count, because undercounting risks a provider context overflow.
# ---------------------------------------------------------------------------

def _nonempty_str(value: Any) -> bool:
    return isinstance(value, str) and bool(value)


def _has_any(obj: Any, keys: tuple) -> bool:
    return isinstance(obj, dict) and any(obj.get(k) for k in keys)


def _binary_source(source: Any) -> bool:
    """Anthropic-style ``source`` that carries a binary payload, not text."""
    if not isinstance(source, dict):
        return False
    kind = source.get("type")
    if kind == "base64":
        return _nonempty_str(source.get("data")) and source.keys() <= {"type", "data", "media_type"}
    if kind == "file":
        return _nonempty_str(source.get("file_id")) and source.keys() <= {"type", "file_id"}
    if kind == "url":
        return _nonempty_str(source.get("url")) and source.keys() <= {"type", "url"}
    return False


def _url_ref(value: Any) -> bool:
    """``"..."`` or ``{"url": "...", "detail"?, "format"?}``."""
    if _nonempty_str(value):
        return True
    return (isinstance(value, dict) and _nonempty_str(value.get("url"))
            and value.keys() <= {"url", "detail", "format", "mime_type", "media_type"})


# Fields any provider part may carry besides its payload.
_PART_COMMON_KEYS = frozenset({"type", "cache_control", "detail"})
# Fields allowed only while empty: SDK model_dump() emits them as None ("context"
# is billed as text, MCP "_meta"/"meta" is metadata), so a None/empty value is
# still a media part but a populated one keeps the part as text.
_EMPTY_ONLY_KEYS = frozenset({"context", "_meta", "meta"})

# type -> (allowed top-level keys, payload validator). A dict carrying any other
# key (caption, text, body, content, path, name, transcript, ...) is a record a
# tool returned, not a provider media part, so it keeps its full text count.
_MEDIA_PART_SPECS = {
    # OpenAI chat / Hermes canonical
    "image_url": ({"image_url"}, lambda p: _url_ref(p.get("image_url"))),
    # OpenAI Responses
    "input_image": ({"image_url", "file_id"}, lambda p: _url_ref(p.get("image_url")) or _nonempty_str(p.get("file_id"))),
    "output_image": ({"image_url", "file_id", "result"},
                     lambda p: _url_ref(p.get("image_url")) or _has_any(p, ("file_id", "result"))),
    "image_file": ({"image_file"}, lambda p: _has_any(p.get("image_file"), ("file_id",))),
    # Anthropic image block; MCP ImageContent (data + mimeType)
    "image": ({"source", "data", "mimeType", "mime_type", "annotations"},
              lambda p: _binary_source(p.get("source"))
              or (_nonempty_str(p.get("data")) and _nonempty_str(p.get("mimeType") or p.get("mime_type")))),
    # MCP AudioContent / VideoContent-style parts
    "audio": ({"source", "data", "mimeType", "mime_type", "annotations"},
              lambda p: _binary_source(p.get("source"))
              or (_nonempty_str(p.get("data")) and _nonempty_str(p.get("mimeType") or p.get("mime_type")))),
    "video": ({"source", "data", "mimeType", "mime_type", "annotations"},
              lambda p: _binary_source(p.get("source"))
              or (_nonempty_str(p.get("data")) and _nonempty_str(p.get("mimeType") or p.get("mime_type")))),
    # Anthropic PDF / binary document. "context" is billed as text, so a
    # document carrying it is not priced flat (the whole part stays text).
    "document": ({"source", "title", "citations"}, lambda p: _binary_source(p.get("source"))),
    # OpenAI file parts
    "file": ({"file"}, lambda p: isinstance(p.get("file"), dict)
             and p["file"].keys() <= {"file_data", "file_id", "file_url", "filename", "mime_type", "media_type", "format"}
             and _has_any(p["file"], ("file_data", "file_id", "file_url"))),
    "input_file": ({"file_data", "file_id", "file_url", "filename"},
                   lambda p: _has_any(p, ("file_data", "file_id", "file_url"))),
    # Audio / video by reference
    "input_audio": ({"input_audio"}, lambda p: isinstance(p.get("input_audio"), dict)
                    and p["input_audio"].keys() <= {"data", "format"} and _nonempty_str(p["input_audio"].get("data"))),
    "audio_url": ({"audio_url"}, lambda p: _url_ref(p.get("audio_url"))),
    "video_url": ({"video_url"}, lambda p: _url_ref(p.get("video_url"))),
    "input_video": ({"video_url", "file_id"}, lambda p: _url_ref(p.get("video_url")) or _nonempty_str(p.get("file_id"))),
}
_MEDIA_PART_TYPES = frozenset(_MEDIA_PART_SPECS)
# Part types priced flat at the calibrated per-image cost. Every other media
# part type above is size-estimated from its payload (_sized_part_tokens).
_IMAGE_PART_TYPES = frozenset({"image", "image_url", "input_image", "output_image", "image_file"})

# Cheap pre-check before json-decoding a stored string: canonical JSON written
# by normalize_content_value always uses '"key": "value"' separators.
_STORED_MEDIA_MARKER_RE = re.compile(
    r'"type": "(?:%s)"' % "|".join(sorted(_MEDIA_PART_TYPES))
)

# Flat per-part price used when Hermes' calibrated cost is unavailable. Equal
# to hermes-agent ``agent.image_token_cost.DEFAULT_IMAGE_TOKEN_COST``.
DEFAULT_MEDIA_PART_TOKENS = 1500
# Same plausibility band as hermes-agent. A bound 0 only occurs inside Hermes'
# own text-only calibration measurement and is not a price, so it is rejected.
_MIN_MEDIA_PART_TOKENS, _MAX_MEDIA_PART_TOKENS = 64, 32_768
_HOST_IMAGE_COST_MODULE = "agent.image_token_cost"
_host_image_cost_lock = threading.Lock()
_host_image_cost_import_attempted = False


def _host_image_cost_fn_from(mod: Any):
    fn = getattr(mod, "current_image_token_cost", None)
    return fn if callable(fn) else None


def _resolve_host_image_cost_fn():
    """Return Hermes' ``current_image_token_cost`` or None.

    Fast path: a lock-free sys.modules lookup, which picks the module up
    whenever Hermes has imported it, even if LCM counted tokens first. Python
    publishes a module in sys.modules before its body runs, so a module that
    lacks the function may still be initializing; that case takes the locked
    path, where the import statement waits on Python's per-module import lock.
    A failed import is not retried unless the module later appears.
    """
    global _host_image_cost_import_attempted
    mod = sys.modules.get(_HOST_IMAGE_COST_MODULE)
    if mod is not None:
        fn = _host_image_cost_fn_from(mod)
        if fn is not None:
            return fn
    elif _host_image_cost_import_attempted:
        return None
    with _host_image_cost_lock:
        if sys.modules.get(_HOST_IMAGE_COST_MODULE) is None and _host_image_cost_import_attempted:
            return None
        try:
            from agent.image_token_cost import current_image_token_cost
        except Exception:
            current_image_token_cost = None
        finally:
            _host_image_cost_import_attempted = True
        return current_image_token_cost if callable(current_image_token_cost) else None


def media_part_token_cost() -> int:
    """Per-image token price for the running turn.

    Hermes learns the real per-image price from provider usage and binds it to
    the turn (``agent.image_token_cost.current_image_token_cost``); every Hermes
    estimator prices images with it, so LCM's trigger and Hermes' agree. Outside
    a bound turn, or outside Hermes, this is Hermes' flat default.
    """
    fn = _resolve_host_image_cost_fn()
    if fn is not None:
        try:
            cost = int(fn())
        except Exception:
            cost = 0
        if _MIN_MEDIA_PART_TOKENS <= cost <= _MAX_MEDIA_PART_TOKENS:
            return cost
    return DEFAULT_MEDIA_PART_TOKENS


def _is_media_part(part: Any) -> bool:
    if not isinstance(part, dict):
        return False
    part_type = part.get("type")
    if not isinstance(part_type, str):
        return False
    spec = _MEDIA_PART_SPECS.get(part_type)
    if spec is None:
        return False
    allowed, validator = spec
    extra = part.keys() - allowed - _PART_COMMON_KEYS
    if extra and (not extra <= _EMPTY_ONLY_KEYS or any(part.get(k) for k in extra)):
        return False
    try:
        return bool(validator(part))
    except Exception:
        return False


_INGEST_PLACEHOLDER_CHARS_RE = re.compile(
    r"\[Externalized LCM ingest payload:[^\]]*?\bchars=(\d+)[^\]]*\]"
)


def _sized_part_tokens(part: dict) -> int:
    """Size estimate for a non-image media part (document, file, audio, video).

    Mirrors hermes-agent ``model_metadata``: only image payloads are stripped
    from its wire shadow, so any other part is priced as its serialized text at
    ceil(UTF-8 bytes / 4). An LCM ingest placeholder that replaced the payload
    records the original length (``chars=N``); the payload is restored before
    the request is sent, so the original length is what is priced.
    """
    text = normalize_content_value(part) or ""
    size = len(text.encode("utf-8", "replace"))
    for match in _INGEST_PLACEHOLDER_CHARS_RE.finditer(text):
        size += max(0, int(match.group(1)) - len(match.group(0)))
    return (size + 3) // _CHARS_PER_TOKEN


def _split_media_parts(parts: list) -> tuple[list, int, int]:
    """Return (parts with media removed, flat-priced part count, sized-media tokens).

    Image parts are counted for the flat per-image price; other media parts
    (documents, files, audio, video) are priced from their payload size here,
    never below the flat default.
    Anthropic ``tool_result`` blocks nest their own content list; media inside
    them is removed and counted the same way.
    """
    kept: list = []
    images = 0
    sized = 0
    for part in parts:
        if _is_media_part(part):
            tokens = 0 if part["type"] in _IMAGE_PART_TYPES else _sized_part_tokens(part)
            if tokens > DEFAULT_MEDIA_PART_TOKENS:
                sized += tokens
            else:
                # An image, a small file, or a file sent by id or URL, whose
                # size is unknown here: charge the flat per-part price.
                images += 1
            continue
        if (
            isinstance(part, dict)
            and part.get("type") == "tool_result"
            and isinstance(part.get("content"), list)
        ):
            inner, nested_images, nested_sized = _split_media_parts(part["content"])
            if nested_images or nested_sized:
                images += nested_images
                sized += nested_sized
                part = {**part, "content": inner}
        kept.append(part)
    return kept, images, sized


def _is_content_part_list(value: Any) -> bool:
    return (
        isinstance(value, list)
        and bool(value)
        and all(isinstance(p, dict) and isinstance(p.get("type"), str) for p in value)
    )


def _is_multimodal_tool_dict(value: Any) -> bool:
    return isinstance(value, dict) and bool(value.get("_multimodal")) and isinstance(value.get("content"), list)


def _decode_stored_parts(content: str) -> Any:
    """Decode canonical-JSON stored multipart content that carries media.

    LCM persists structured content as deterministic JSON text, so rows read
    back from the store arrive as strings. Only a list of typed content parts,
    or a Hermes ``_multimodal`` tool dict, is decoded; any other JSON (ordinary
    tool output) stays text.
    """
    head = content[:2]
    if head == "[{":
        pass
    elif head == '{"':
        if '"_multimodal": ' not in content:
            return content
    else:
        return content
    if not _STORED_MEDIA_MARKER_RE.search(content):
        return content
    try:
        decoded = json.loads(content)
    except (TypeError, ValueError):
        return content
    if not (_is_content_part_list(decoded) or _is_multimodal_tool_dict(decoded)):
        return content
    if normalize_content_value(decoded) != content:
        return content
    return decoded


def _content_tokens_uncached(content: Any, stored: bool = False) -> tuple[int, int]:
    """(text tokens, flat-priced part count) for a ``content`` value.

    A string is text unless ``stored`` is true: only rows read back from
    lcm.db carry structured content as canonical JSON text. A live string that
    happens to contain canonical part JSON (a pasted payload, a tool printing
    a request) is what the provider receives, so it is counted as text.
    """
    if isinstance(content, str):
        if stored:
            content = _decode_stored_parts(content)
        if isinstance(content, str):
            return count_tokens(content), 0
    images = 0
    sized = 0
    if isinstance(content, list):
        # Live lists may mix bare strings or untyped dicts with parts (Hermes
        # and message_content accept both); only typed media parts are split.
        content, images, sized = _split_media_parts(content)
        if not content:
            return sized, images
    elif _is_multimodal_tool_dict(content):
        inner, images, sized = _split_media_parts(content["content"])
        summary = content.get("text_summary")
        if isinstance(summary, str) and summary:
            # Hermes sends only the summary text plus the images.
            return count_tokens(summary) + sized, images
        content = {**content, "content": inner}
    text = normalize_content_value(content) or ""
    return count_tokens(text) + sized, images


@lru_cache(maxsize=2048)
def _content_tokens_cached(content: str, generation: int, stored: bool = False) -> tuple[int, int]:
    # The (text, image count) split is a pure function of the string within one
    # encoder generation; the per-image price is applied outside the cache so a
    # recalibration or a different bound turn never reads a stale price.
    return _content_tokens_uncached(content, stored)


def _content_tokens(content: Any, stored: bool = False) -> tuple[int, int]:
    if not content:
        return 0, 0
    if isinstance(content, str) and len(content) <= _MAX_CACHEABLE_TOKEN_TEXT_CHARS:
        return _content_tokens_cached(content, _encoder_generation, stored)
    return _content_tokens_uncached(content, stored)


def count_message_tokens(msg: Dict[str, Any], *, stored: bool = False) -> int:
    """Estimate tokens for a single OpenAI-format message.

    Mirrors what the provider receives (hermes-agent
    ``model_metadata._wire_message_shadow``): a non-empty string ``api_content``
    sidecar on a user/assistant row replaces ``content`` on the wire, image
    parts are priced per part rather than by their base64 length, and other
    media parts by their payload size.

    Pass ``stored=True`` for rows read back from lcm.db, whose structured
    content was persisted as canonical JSON text and is decoded here.
    """
    total = 4  # role + overhead
    images = 0
    content = msg.get("content")
    sidecar = msg.get("api_content")
    if isinstance(sidecar, str) and sidecar and msg.get("role") in ("user", "assistant"):
        # Sent verbatim as text; never decoded as stored parts.
        total += count_tokens(sidecar)
    else:
        text, images = _content_tokens(content, stored)
        total += text
    blocks = msg.get("_anthropic_content_blocks")
    if not images and isinstance(blocks, list):
        # Hermes' Anthropic converter sends the stashed blocks only when the
        # content itself carries no images, so they never both reach the wire.
        # Non-image media there (a base64 PDF document) is priced by size.
        _kept, block_images, block_sized = _split_media_parts(blocks)
        images += block_images
        total += block_sized
    output = msg.get("output")
    if output is not None and (content is None or msg.get("type") == "function_call_output"):
        # Responses function_call_output rows carry their payload in "output".
        text, out_images = _content_tokens(output, stored)
        total += text
        images += out_images
    for tc in msg.get("tool_calls") or []:
        if isinstance(tc, dict):
            fn = tc.get("function", {})
            total += count_tokens(fn.get("name", ""))
            total += count_tokens(fn.get("arguments", ""))
        total += 3  # per-call overhead
    if images:
        total += images * media_part_token_cost()
    return total


def count_messages_tokens(messages: List[Dict[str, Any]], *, stored: bool = False) -> int:
    """Estimate total tokens for a message list (``stored``: see count_message_tokens)."""
    return sum(count_message_tokens(m, stored=stored) for m in messages)
