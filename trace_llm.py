#!/usr/bin/env python3
"""
trace-llm.py — Multi-provider LLM tracing reverse proxy.

Pure Python async proxy using aiohttp. Routes requests to the correct
upstream provider based on URL path prefix, logging full request/response
JSON to stdout.

Providers are routed by path prefix:
    http://localhost:8080/anthropic/v1/messages
        -> https://api.anthropic.com/v1/messages

    http://localhost:8080/opencode/zen/v1/messages
        -> https://opencode.ai/zen/v1/messages

    http://localhost:8080/local/v1/chat/completions
        -> http://localhost:9999/v1/chat/completions

Usage:
    python trace-llm.py                    # start on port 8080
    python trace-llm.py --port 9090        # custom port
    python trace-llm.py --quiet            # disable stdout logging
    python trace-llm.py --max-log-size 50MB --keep-logs 20   # cap log size + retained files

Configure OpenCode (opencode.json):
    {
      "provider": {
        "anthropic": { "options": { "baseURL": "http://localhost:8080/anthropic/v1" } },
        "opencode":  { "options": { "baseURL": "http://localhost:8080/opencode/zen/v1" } },
        "local":     { "options": { "baseURL": "http://localhost:8080/local/v1" } }
      }
    }

Requires: aiohttp (pip install aiohttp)
"""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import re
import sys
import time
import tomllib
import traceback
from datetime import datetime, timezone
from pathlib import Path

from aiohttp import web, ClientSession, ClientTimeout

# ---------------------------------------------------------------------------
# Provider routing
# Path prefix -> upstream base URL. Loaded at startup from a TOML config.
# ---------------------------------------------------------------------------


def load_providers(path: str) -> dict[str, str]:
    with open(path, "rb") as f:
        data = tomllib.load(f)
    try:
        providers = data["providers"]
    except KeyError:
        raise SystemExit(f"Error: '{path}' missing [providers] table")
    if not isinstance(providers, dict) or not providers:
        raise SystemExit(f"Error: '{path}' [providers] table is empty or malformed")
    return {str(k): str(v) for k, v in providers.items()}


def route(path: str, providers: dict[str, str]) -> tuple[str, str, str] | None:
    """Match a request path against provider prefixes.

    Returns (prefix, upstream, remainder) or None if no provider matches.
    First match wins (dict iteration order), so longer prefixes must be
    listed before their shorter siblings.
    """
    stripped = path.lstrip("/")
    for prefix, base in providers.items():
        if stripped == prefix or stripped.startswith(prefix + "/"):
            return prefix, base, stripped[len(prefix):]
    return None

# Headers containing secrets — masked in stdout
SECRET_HEADERS = {"x-api-key", "authorization"}

# Hop-by-hop headers that should not be forwarded
HOP_BY_HOP = {
    "connection", "keep-alive", "proxy-authenticate", "proxy-authorization",
    "te", "trailers", "transfer-encoding", "upgrade",
}

# Upstream LLM calls can spend minutes in prompt prefill before the first SSE
# byte, and a long streamed generation can run longer still. Bound connection
# setup only; a total or read timeout here aborts work the client is still
# waiting for. Client cancellation propagates through aiohttp.
_UPSTREAM_TIMEOUT = ClientTimeout(total=None, sock_connect=30, sock_read=None)

# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------

def _separator(label: str, char: str = "-", width: int = 80) -> str:
    pad = width - len(label) - 4
    return f"{char * 2} {label} {char * max(pad, 2)}"


def _mask(value: str) -> str:
    if len(value) > 16:
        return value[:8] + "..." + value[-4:]
    return value


def _try_format_json(raw: bytes) -> str:
    try:
        return json.dumps(json.loads(raw), indent=2)
    except (json.JSONDecodeError, UnicodeDecodeError):
        return raw.decode("utf-8", errors="replace")


def _ts() -> str:
    return datetime.now(timezone.utc).strftime("%H:%M:%S.%f")[:-3]


def log_request(
    provider: str, method: str, url: str, headers: dict, body: bytes | None,
    detail_stream=None, delta_offset: int = 0, delta_items: list | None = None,
    parsed_body: dict | None = None, backtrack: dict | None = None,
) -> None:
    """Write detailed JSON request log. Goes to detail_stream if provided, else stdout.

    When delta info is available (delta_offset > 0 and delta_items is not None),
    writes a delta-trimmed body: only the new input[] items plus an elision
    marker, to avoid O(n²) log growth across a session.
    When backtrack info is available, includes it in the __delta__ marker.
    """
    out = detail_stream if detail_stream is not None else sys.stdout
    print(f"\n{_separator(f'REQUEST  [{provider}] {_ts()}')}", file=out)
    print(f"{method} {url}", file=out)
    for h in ("content-type", "x-api-key", "anthropic-version", "authorization"):
        val = headers.get(h)
        if val:
            print(f"  {h}: {_mask(val) if h in SECRET_HEADERS else val}", file=out)
    if body:
        trimmed = _trimmed_body(parsed_body, delta_offset, delta_items or [], backtrack)
        print(f"\n{_try_format_json(trimmed if trimmed is not None else body)}", file=out)
    out.flush()


def _trimmed_body(
    parsed_body: dict | None, delta_offset: int, delta_items: list,
    backtrack: dict | None = None,
) -> bytes | None:
    """Return a JSON body with input[] delta-trimmed, or None if not applicable.
    Also strips instructions and tools to short markers — they are identical
    across turns (changes are tracked via meta_changes) and just bloat the log."""
    if not parsed_body or delta_offset == 0:
        return None
    trimmed = dict(parsed_body)
    total = len(trimmed.get("input", []))
    trimmed["input"] = delta_items
    if "instructions" in trimmed:
        trimmed["instructions"] = f"<static, {len(trimmed['instructions'])} chars>"
    if "tools" in trimmed:
        tools_count = len(trimmed["tools"]) if isinstance(trimmed["tools"], list) else 0
        trimmed["tools"] = f"<static, {tools_count} tools>"
    marker: dict = {"elided": delta_offset, "total": total}
    if backtrack:
        marker["backtrack"] = backtrack
    trimmed["__delta__"] = marker
    return json.dumps(trimmed, ensure_ascii=False).encode("utf-8")


def _strip_response_echo(body: bytes) -> bytes:
    """Strip instructions/tools echoed back from the request in response bodies.

    For non-streaming JSON responses, replaces top-level instructions/tools.
    For SSE bodies, replaces instructions/tools in response.* event payloads.
    """
    try:
        parsed = json.loads(body)
        if isinstance(parsed, dict) and ("instructions" in parsed or "tools" in parsed):
            for key in ("instructions", "tools"):
                if key in parsed and parsed[key] is not None:
                    parsed[key] = f"<echoed from request, {len(json.dumps(parsed[key]))} chars>"
            return json.dumps(parsed, ensure_ascii=False).encode("utf-8")
        return body
    except (json.JSONDecodeError, UnicodeDecodeError):
        pass

    # SSE body: process line by line.
    lines = body.decode("utf-8", errors="replace").split("\n")
    out_lines = []
    for line in lines:
        if line.startswith("data: ") and '"instructions"' in line:
            payload = _parse_sse_json(line[6:])
            if payload and isinstance(payload.get("response"), dict):
                resp = payload["response"]
                if resp.get("instructions") is not None:
                    resp["instructions"] = f"<echoed, {len(resp['instructions'])} chars>"
                if resp.get("tools") is not None:
                    resp["tools"] = f"<echoed, {len(json.dumps(resp['tools']))} tools>"
                out_lines.append("data: " + json.dumps(payload, ensure_ascii=False))
                continue
        out_lines.append(line)
    return "\n".join(out_lines).encode("utf-8")


def _parse_sse_json(text: str) -> dict | None:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def log_response(provider: str, status: int, headers: dict, body: bytes | None, elapsed_ms: float, detail_stream=None) -> None:
    """Write detailed JSON response log. Goes to detail_stream if provided, else stdout."""
    out = detail_stream if detail_stream is not None else sys.stdout
    print(f"\n{_separator(f'RESPONSE {status} [{provider}] {_ts()} ({elapsed_ms:.0f}ms)')}", file=out)
    for h in ("content-type", "x-request-id", "request-id"):
        val = headers.get(h)
        if val:
            print(f"  {h}: {val}", file=out)
    if body:
        print(f"\n{_try_format_json(_strip_response_echo(body))}", file=out)
    out.flush()


# ---------------------------------------------------------------------------
# Request handler
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Human-oriented stdout, session state, SSE parsing
# ---------------------------------------------------------------------------

_ANSI_BOLD = "\033[1m"
_ANSI_ITALIC = "\033[3m"
_ANSI_RED = "\033[31m"
_ANSI_RESET = "\033[0m"

# Substrings that signal a model is leaking its raw function-call XML into a
# text payload (reasoning or output) instead of emitting a proper
# `response.function_call_arguments.done` event.
_INLINE_TOOL_CALL_MARKERS = (
    "]<]minimax" + "[>[<tool_call>",
    "<｜DSML｜tool_calls>",
)


def _real_stdout():
    """Return the unredirected stdout (bypasses _TeeWriter if installed)."""
    return getattr(sys, "__stdout__", None) or sys.stdout


def _is_human_tty() -> bool:
    """True only when the real stdout is attached to a terminal."""
    try:
        return _real_stdout().isatty()
    except (AttributeError, ValueError):
        return False


def _format_human(text: str, style: str) -> str:
    """Wrap text with ANSI codes if stdout is a TTY; otherwise plain.
    style ∈ {"bold", "italic", "bold_italic", "normal", "red"}.
    """
    if not _is_human_tty():
        return text
    if style == "bold":
        return f"{_ANSI_BOLD}{text}{_ANSI_RESET}"
    if style == "italic":
        return f"{_ANSI_ITALIC}{text}{_ANSI_RESET}"
    if style == "bold_italic":
        return f"{_ANSI_BOLD}{_ANSI_ITALIC}{text}{_ANSI_RESET}"
    if style == "red":
        return f"{_ANSI_RED}{text}{_ANSI_RESET}"
    return text


def _log_human(text: str, style: str = "normal", end: str = "\n") -> None:
    """Write human-oriented text to the real stdout (not the detailed log file).
    Pass end="" for continuous streaming output (e.g. SSE text deltas); the
    caller is responsible for emitting a final newline after the stream ends.
    """
    print(_format_human(text, style), file=_real_stdout(), end=end, flush=True)


def _hash_input_item(item) -> str:
    """Stable 16-char hash for an input[] item, used to detect context backtracks."""
    import hashlib
    canonical = json.dumps(item, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode()).hexdigest()[:16]

def _system_signature(parsed_body: dict | None) -> str:
    """Canonical JSON of the static system context (instructions + tools), used
    to detect mid-conversation changes (e.g. a system prompt tweak or a tool
    added by the client). Tools are sorted by name so a reorder by the client
    doesn't trigger a spurious "system changed" emission. Returns "" when the
    body isn't a dict."""
    if not isinstance(parsed_body, dict):
        return ""
    tools = parsed_body.get("tools", [])
    if isinstance(tools, list):
        sortable = [t for t in tools if isinstance(t, dict)]
        # Sort by name when present so tool order doesn't perturb the signature.
        tools = sorted(sortable, key=lambda t: t.get("name", ""))
    return json.dumps({
        "instructions": parsed_body.get("instructions", ""),
        "tools": tools,
    }, sort_keys=True, ensure_ascii=False)


def session_id_for(body, headers) -> str | None:
    """Extract the Codex session ID. Looks at body['client_metadata']['session_id']
    first, then falls back to the x-codex-turn-metadata header (stringified JSON)."""
    meta = body.get("client_metadata") if isinstance(body, dict) else None
    if isinstance(meta, dict):
        sid = meta.get("session_id")
        if sid:
            return sid
    hdr = headers.get("x-codex-turn-metadata") if isinstance(headers, dict) else None
    if hdr:
        try:
            inner = json.loads(hdr)
            sid = inner.get("session_id")
            if sid:
                return sid
        except (json.JSONDecodeError, TypeError):
            pass
    return None


def _state_id_for(body, headers) -> str | None:
    """Return the state key for a request's input context.

    A session can contain multiple concurrent contexts (for example, Codex
    pre-approval requests), so the context window is part of the key. Falling
    back to the session ID preserves state for requests that omit it.
    """
    sid = session_id_for(body, headers)
    if not sid:
        return None

    candidates = []
    meta = body.get("client_metadata") if isinstance(body, dict) else None
    if isinstance(meta, dict):
        candidates.append(meta.get("x-codex-turn-metadata"))
    hdr = headers.get("x-codex-turn-metadata") if isinstance(headers, dict) else None
    candidates.append(hdr)

    for candidate in candidates:
        try:
            metadata = json.loads(candidate) if isinstance(candidate, str) else None
        except json.JSONDecodeError:
            continue
        if not isinstance(metadata, dict):
            continue
        context_id = metadata.get("context_window_id")
        if isinstance(context_id, str) and context_id:
            return f"{sid}.{context_id}"
    return sid


def _session_state_path(log_dir: Path, state_id: str) -> Path:
    return log_dir / "sessions" / f"{state_id}.json"


def _load_session_state(log_dir, state_id: str) -> dict:
    """Load the last seen state for this session context. Missing file → empty state.

    Returns a dict that may contain `input_items` (list of previously seen
    input[] items, canonical JSON) and `system_signature` (str).
    Missing keys default to safe empty values; an unreadable or malformed
    file also defaults to empty state."""
    path = _session_state_path(log_dir, state_id)
    if not path.is_file():
        return {"input_items": [], "system_signature": ""}
    try:
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        if not isinstance(data, dict):
            return {"input_items": [], "system_signature": ""}
        items = data.get("input_items", [])
        sig = data.get("system_signature", "")
        return {
            "input_items": items if isinstance(items, list) else [],
            "system_signature": sig if isinstance(sig, str) else "",
        }
    except (OSError, json.JSONDecodeError):
        return {"input_items": [], "system_signature": ""}


def _save_session_state(log_dir, state_id: str, state: dict) -> None:
    """Atomically write session state. Errors are swallowed (state is best-effort)."""
    path = _session_state_path(log_dir, state_id)
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".json.tmp")
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(state, f, sort_keys=True)
        tmp.replace(path)
    except OSError:
        pass


def _item_canonical(item: dict) -> str:
    """Canonical JSON string for an input item, used for equality comparison."""
    return json.dumps(item, sort_keys=True, separators=(",", ":"))


def _hash_str(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def _compute_delta(prev_items: list[dict], new_items: list[dict]) -> tuple[list, int, int]:
    """Compare new_items to the prior full list of input items.

    Returns (delta_items, backtrack_index, backtrack_chars):
      - delta_items: items appended beyond the prior prefix
      - backtrack_index: index of the first divergent item, or -1 if no backtrack
      - backtrack_chars: absolute character delta at the divergence point
    Common case (clean extension): delta = tail, backtrack_index = -1.
    """
    prev_n = len(prev_items)
    new_n = len(new_items)
    if prev_n == 0:
        return list(new_items), -1, 0

    # Find first divergence.
    divergence = -1
    for i in range(min(prev_n, new_n)):
        if _item_canonical(new_items[i]) != _item_canonical(prev_items[i]):
            divergence = i
            break

    if divergence == -1:
        # Prefix matches. Pure append or truncation.
        if new_n >= prev_n:
            return list(new_items[prev_n:]), -1, 0
        # Truncation — treat as backtrack at the first dropped item.
        old = _item_canonical(prev_items[new_n]) if new_n < prev_n else ""
        backtrack_chars = sum(len(_item_canonical(prev_items[i])) for i in range(new_n, prev_n))
        return [], new_n, backtrack_chars

    # Real divergence at index `divergence`.
    old_text = _item_canonical(prev_items[divergence])
    new_text = _item_canonical(new_items[divergence])
    backtrack_chars = abs(len(old_text) - len(new_text)) if old_text != new_text else 0
    # Delta starts after the divergent item — but if the divergence is at
    # the last item and new has more items, include the divergent replacement
    # and everything after it.
    delta_start = divergence if divergence >= prev_n - 1 else divergence + 1
    return list(new_items[delta_start:]), divergence, backtrack_chars


def _extract_turn_items(item) -> list[tuple[str, str, str]]:
    """Best-effort extraction of human-visible (prefix, text, style) triples
    from an OpenAI Responses input item, suitable for emitting as separate
    lines on stdout. Returns [] for items we don't surface. Covers user
    text messages AND tool results (`function_call_output`) so a turn with
    only tool results still shows up. Tool results are styled bold_italic
    to distinguish them visually from user text (bold) and trimmed via
    `_trim_to_line` (same 200-char budget as the system prompt and tool
    args) since a `cat` of a big file would otherwise flood stdout."""
    if not isinstance(item, dict):
        return []
    item_type = item.get("type", "")
    if item_type == "function_call_output":
        output = item.get("output", "")
        if isinstance(output, str) and output:
            display, trimmed = _trim_to_line(output)
            suffix = f" (trimmed {trimmed} chars)" if trimmed else ""
            return [("client tool result:" + suffix, display, "bold_italic")]
        return []
    # Default: treat as a user message with a `content` field.
    content = item.get("content")
    if isinstance(content, str) and content:
        return [("client → agent:", content, "bold")]
    if isinstance(content, list):
        parts: list[str] = []
        for c in content:
            if isinstance(c, dict) and c.get("type") in ("input_text", "output_text", "text"):
                parts.append(str(c.get("text", "")))
        joined = "\n".join(parts)
        if joined:
            return [("client → agent:", joined, "bold")]
    return []

def _trim_to_line(text: str, max_chars: int = 200) -> tuple[str, int]:
    """Flatten whitespace and trim text to fit on a single line.

    Returns (display, trimmed_chars). `trimmed_chars` is the number of characters
    dropped from the flattened string beyond `max_chars`. When the input fits,
    `trimmed_chars` is 0.
    """
    flat = " ".join(text.split())
    if len(flat) <= max_chars:
        return flat, 0
    return flat[:max_chars].rstrip() + "...", len(flat) - max_chars


class _SseParserState:
    """State carried across `_parse_sse_chunk` calls when a chunk boundary
    falls mid-event. Holds the in-progress `event:` line and the accumulated
    `data:` content; the next chunk's first line is treated as a continuation
    if it doesn't start with `event:` or `data:`, so a `data:` line split
    across two TCP reads is reassembled into one event instead of being
    silently dropped. Without this, the abort check sees `(event_type, None)`
    on the first read and nothing on the second — the marker in the parsed
    payload is never scanned, and a large `response.completed` event split
    mid-string slips past the abort."""
    __slots__ = ("event_type", "data_str")

    def __init__(self, event_type: str | None = None, data_str: str | None = None) -> None:
        self.event_type = event_type
        self.data_str = data_str


def _finalize_sse_payload(data_str: str | None) -> dict | None:
    """Parse an SSE `data:` payload into a JSON dict, or None on `[DONE]`/empty/failure.

    Used in three places: the mid-stream blank-line terminator in `_parse_sse_chunk`,
    the mid-stream new-`event:` flush in `_parse_sse_chunk` (when the previous
    event's blank-line terminator was replaced by a new event without one), and
    the streaming loop's end-of-stream flush. All three sites treat `[DONE]`,
    empty payloads, and JSON parse failures identically — no payload to act on,
    the event_type is still surfaced so callers can match against it.
    """
    if not data_str or data_str == "[DONE]":
        return None
    try:
        return json.loads(data_str)
    except json.JSONDecodeError:
        return None


def _parse_sse_chunk(
    chunk: bytes,
    state: _SseParserState | None = None,
) -> tuple[list[tuple[str, dict | None]], _SseParserState]:
    """Parse SSE events from a chunk, threading partial-event state across
    calls so a chunk boundary splitting a `data:` line mid-string doesn't
    drop the event. Returns (events, new_state).

    `events` is the list of COMPLETE (event_type, data_dict) tuples found
    in this chunk (a `[DONE]` data payload yields `(event_type, None)`).
    Complete events — including every reasoning/output delta whose
    terminator fell inside the chunk — are yielded right away, so the
    human stream and the per-event marker scan both see them on the same
    iteration. Reasoning and output text is NOT held back; the caller
    can emit each delta to stdout as it arrives.

    `new_state` holds ONLY the single in-progress event whose blank-line
    terminator fell off the end of the chunk (a continuation, expected in
    the next chunk). The parser does NOT emit it as `(event_type, None)`
    on its own: doing so would surface a half-parsed event and hide the
    marker in its `data_str` from the abort check. When the next chunk
    arrives, its first line is treated as a continuation and concatenated
    with `state.data_str`; once the terminator is seen, the event yields
    through `events` like any other complete event.

    A buffered event is flushed in three places: (1) mid-stream, when its
    blank-line terminator arrives inside this chunk — yields through
    `events`; (2) mid-stream, when a new `event:` line arrives before the
    previous event's terminator (the upstream skipped the blank line and
    went straight to the next event) — the buffered payload is emitted
    as a complete event first, then state resets for the new event; (3)
    end-of-stream, when `iter_any()` returns and the caller explicitly
    flushes whatever is still in `new_state` — this is the only path that
    handles a final event whose terminator never arrived (the upstream
    closed mid-event or the final chunk lacked the blank line).
    """
    try:
        text = chunk.decode("utf-8", errors="replace")
    except Exception:
        return [], _SseParserState()
    events: list[tuple[str, dict | None]] = []
    event_type: str | None = state.event_type if state is not None else None
    data_str: str | None = state.data_str if state is not None else None
    for line in text.splitlines():
        if line.startswith("event: "):
            # If the previous event's `data:` line was split across chunks
            # and its blank-line terminator never arrived before this new
            # `event:` line, flush it as a complete event first. Without
            # this, the reassembled payload is silently dropped — losing
            # both the human-stream emission and the marker scan that
            # catches `_INLINE_TOOL_CALL_MARKERS` (a marker in a `response.
            # completed.response.output[*].content[*].text` split across
            # two TCP reads whose continuation chunk starts a new event
            # would otherwise slip past abort and reach the client).
            if data_str is not None:
                events.append(
                    (event_type or "message", _finalize_sse_payload(data_str))
                )
            event_type = line[len("event: "):].strip()
            data_str = None
        elif line.startswith("data: "):
            data_str = line[len("data: "):].strip()
        elif line == "" and event_type is not None:
            events.append((event_type, _finalize_sse_payload(data_str)))
            event_type = None
            data_str = None
        elif data_str is not None:
            # Continuation line — either the next `data:` line of a
            # multi-line data field, or the tail of a `data:` line that was
            # split across chunks. Concatenate without a separator.
            data_str = data_str + line
    # Chunk ended mid-event (no terminator yet). Buffer for the next chunk
    # rather than flushing here — flushing mid-stream would lose the
    # event's parsed payload and any marker it carries.
    if event_type is not None or data_str is not None:
        return events, _SseParserState(event_type=event_type, data_str=data_str)
    return events, _SseParserState()


def _data_contains_inline_tool_call(data: object) -> bool:
    """Return True if any string value anywhere in `data` contains one of
    `_INLINE_TOOL_CALL_MARKERS`. Used to scan nested payloads like
    `response.completed.response.output[*].content[*].text`, where the
    streaming-text fields (`delta` / `text`) don't surface the leak."""
    if isinstance(data, str):
        return any(m in data for m in _INLINE_TOOL_CALL_MARKERS)
    if isinstance(data, dict):
        return any(_data_contains_inline_tool_call(v) for v in data.values())
    if isinstance(data, list):
        return any(_data_contains_inline_tool_call(item) for item in data)
    return False


def _find_inline_tool_call(data: object) -> tuple[str, str] | None:
    """Walk `data` recursively and return (value, marker) for the first
    string value that contains an inline tool-call marker, or None. Used
    to report exactly what triggered an abort."""
    if isinstance(data, str):
        for m in _INLINE_TOOL_CALL_MARKERS:
            if m in data:
                return (data, m)
        return None
    if isinstance(data, dict):
        for v in data.values():
            r = _find_inline_tool_call(v)
            if r is not None:
                return r
        return None
    if isinstance(data, list):
        for item in data:
            r = _find_inline_tool_call(item)
            if r is not None:
                return r
        return None
    return None


def _log_abort_warning(trigger: tuple[str, str, str], detail_stream=None) -> None:
    """Emit the red abort-warning block: the headline plus `event:`,
    `marker:`, `matched value:`, and the (trimmed) value itself. Used by
    both the streaming abort path and the post-loop EOF-flush path.

    Writes to human stdout (via `_log_human`) AND, if `detail_stream` is
    not None, mirrors the same lines into the detailed log file so a
    future operator can `grep "⚠ abort:" log/*.log` to find past aborts.
    The detail-stream entry is wrapped in an `── ABORT ───` separator
    matching the `REQUEST`/`RESPONSE` section banners so it's visually
    distinct from raw upstream payload dumps."""
    et, value, marker = trigger
    display, trimmed = _trim_to_line(value)
    suffix = f" (trimmed {trimmed} chars)" if trimmed else ""
    lines = (
        "⚠ abort: upstream emitted inline tool-call markup; client will retry",
        f"  event: {et}",
        f"  marker: {marker!r}",
        f"  matched value:{suffix}",
        f"  {display}",
    )
    for line in lines:
        _log_human(line, "red")
    if detail_stream is not None:
        print(f"\n{_separator(f'ABORT  {_ts()}')}", file=detail_stream)
        for line in lines:
            print(line, file=detail_stream)
        detail_stream.flush()


def _log_proxy_error(exc: BaseException, request: web.Request) -> None:
    """Surface handler failures that aiohttp would otherwise log without a traceback.

    aiohttp handles handler timeouts by calling `handle_error()` without the
    exception, so it logs only "Error handling request" (the timeout detail is
    debug-level). Mirror the exception and traceback into the detail log so a
    later operator can see why a request failed.
    """
    detail_stream = request.app.get("detail_stream")
    quiet = request.app.get("quiet", False)
    lines = (
        f"⚠ proxy error: {type(exc).__name__}: {exc}",
        f"  route: {request.method} {request.path}",
    )
    if not quiet:
        for line in lines:
            _log_human(line, "red")
    if detail_stream is not None:
        print(f"\n{_separator(f'ERROR  {_ts()}')}", file=detail_stream)
        for line in lines:
            print(line, file=detail_stream)
        traceback.print_exception(type(exc), exc, exc.__traceback__, file=detail_stream)
        detail_stream.flush()


@web.middleware
async def _log_handler_errors(request: web.Request, handler):
    try:
        return await handler(request)
    except (asyncio.CancelledError, ConnectionResetError, web.HTTPException):
        # Client hangups and normal HTTP responses are not proxy failures. The
        # inline-tool-call abort logs its own warning before raising.
        raise
    except Exception as exc:
        _log_proxy_error(exc, request)
        raise


async def handle(request: web.Request) -> web.Response | web.StreamResponse:
    session: ClientSession = request.app["session"]
    quiet: bool = request.app["quiet"]
    providers: dict[str, str] = request.app["providers"]
    detail_stream = request.app.get("detail_stream")
    log_dir = request.app.get("log_dir")

    matched = route(request.path, providers)
    if matched is None:
        return web.json_response(
            {"error": "Unknown provider prefix", "path": request.path},
            status=404,
        )

    provider, upstream, remainder = matched
    upstream_url = f"{upstream}{remainder}"

    fwd_headers = {
        k: v for k, v in request.headers.items()
        if k.lower() not in HOP_BY_HOP and k.lower() != "host"
    }
    fwd_headers["Host"] = upstream.split("://", 1)[1].split("/")[0]

    req_body = await request.read()

    parsed_body: dict | None = None
    if req_body:
        try:
            parsed_body = json.loads(req_body)
        except (json.JSONDecodeError, UnicodeDecodeError):
            pass

    # Session delta computation: always run when we have log_dir, regardless
    # of quiet. The delta info is used both for the detailed log (to avoid
    # O(n²) body writes) and for human output.
    sid = session_id_for(parsed_body or {}, dict(request.headers))
    new_items = (parsed_body or {}).get("input", []) if isinstance(parsed_body, dict) else []
    delta_items: list = []
    backtrack_index = -1
    backtrack_chars = 0
    state_id: str | None = None
    state: dict = {"input_items": [], "system_signature": ""}
    if sid and isinstance(new_items, list):
        state_id = _state_id_for(parsed_body or {}, dict(request.headers))
        state = _load_session_state(log_dir, state_id) if log_dir and state_id else {"input_items": [], "system_signature": ""}
        prev_items = state.get("input_items", [])
        delta_items, backtrack_index, backtrack_chars = _compute_delta(prev_items, new_items)

    # Detailed JSON log (always written, even when human output is quiet).
    # When we have session delta info, write a delta-trimmed body to avoid
    # O(n²) log growth.
    backtrack_info = None
    meta_changes = []
    if parsed_body:
        prev_instr = state.get("instructions_hash", "")
        curr_instr = _hash_str(str(parsed_body.get("instructions", "")))
        if prev_instr and prev_instr != curr_instr:
            meta_changes.append("instructions_changed")
        prev_tools = state.get("tools_hash", "")
        curr_tools = _hash_str(json.dumps(
            sorted(
                t.get("name", "") for t in parsed_body.get("tools", [])
                if isinstance(t, dict)
            )
        ))
        if prev_tools and prev_tools != curr_tools:
            meta_changes.append("tools_changed")

    if backtrack_index >= 0:
        prev_items = state.get("input_items", [])
        backtrack_info = {
            "index": backtrack_index,
            "chars": backtrack_chars,
            "old": _item_canonical(prev_items[backtrack_index])[:500] if backtrack_index < len(prev_items) else "",
            "new": _item_canonical(new_items[backtrack_index])[:500] if backtrack_index < len(new_items) else "",
        }
    if meta_changes:
        if backtrack_info is None:
            backtrack_info = {"index": -1, "chars": 0, "old": "", "new": ""}
        backtrack_info["meta_changes"] = meta_changes
    log_request(
        provider, request.method, upstream_url, dict(request.headers), req_body,
        detail_stream,
        delta_offset=len(new_items) - len(delta_items) if delta_items else 0,
        delta_items=delta_items,
        parsed_body=parsed_body,
        backtrack=backtrack_info,
    )

    # Save session state for delta tracking (needed for both detail log
    # trimming and human output on subsequent turns).
    if sid and isinstance(new_items, list) and state_id and log_dir:
        new_sig = _system_signature(parsed_body)
        meta = (parsed_body or {}).get("client_metadata") if isinstance(parsed_body, dict) else None
        turn_id = meta.get("turn_id") if isinstance(meta, dict) else None
        _save_session_state(log_dir, state_id, {
            "input_items": new_items,
            "last_turn_id": turn_id,
            "system_signature": new_sig,
            "instructions_hash": _hash_str(str((parsed_body or {}).get("instructions", ""))),
            "tools_hash": _hash_str(json.dumps(
                sorted(
                    t.get("name", "") for t in (parsed_body or {}).get("tools", [])
                    if isinstance(t, dict)
                )
            )),
        })

    # Human-oriented output: session delta + backtrack warning.
    if not quiet:
        if sid and isinstance(new_items, list):
            if backtrack_chars:
                _log_human(f"⚠ backtrack: {backtrack_chars} chars changed in earlier context", "red")
            # Surface the static system context (`instructions` + `tools`).
            # Both live at the top level of the Responses request body, never
            # in `input`, so they'd otherwise never reach stdout. Emit whenever
            # the signature changes from the previous turn (so a mid-conversation
            # tweak to the system prompt or tool list is still surfaced).
            prev_sig = state.get("system_signature", "")
            new_sig = _system_signature(parsed_body)
            if new_sig != prev_sig:
                instructions = (parsed_body or {}).get("instructions") if isinstance(parsed_body, dict) else None
                if isinstance(instructions, str) and instructions.strip():
                    display, trimmed = _trim_to_line(instructions)
                    suffix = f" (trimmed {trimmed} chars)" if trimmed else ""
                    _log_human(f"system:{suffix}\n{display}", "italic")
                tools = (parsed_body or {}).get("tools") if isinstance(parsed_body, dict) else None
                if isinstance(tools, list) and tools:
                    names = [
                        t.get("name") for t in tools
                        if isinstance(t, dict) and isinstance(t.get("name"), str)
                    ]
                    joined = ", ".join(names) if names else f"{len(tools)} tool definitions"
                    # Tools list is small, only shown when the system context
                    # changes, and useful for debugging — never trim it.
                    _log_human(f"tools: ({len(tools)} tools)\n{joined}", "italic")
            # Surface every new input item in this turn — both user text
            # (`client → agent:`, bold) and tool results (`client tool
            # result:`, bold_italic), in chronological order. Showing only
            # the last item left turns that were purely tool-result returns
            # invisible.
            for item in delta_items:
                for prefix, txt, style in _extract_turn_items(item):
                    _log_human(f"{prefix}\n{txt}", style)

    t0 = time.monotonic()

    is_stream = False
    if parsed_body is not None:
        is_stream = parsed_body.get("stream", False)

    timeout = _UPSTREAM_TIMEOUT

    if is_stream:
        async with session.request(
            request.method, upstream_url,
            headers=fwd_headers, data=req_body,
            timeout=timeout,
        ) as upstream_resp:
            resp_headers = {
                k: v for k, v in upstream_resp.headers.items()
                if k.lower() not in HOP_BY_HOP
            }

            response = web.StreamResponse(
                status=upstream_resp.status,
                headers=resp_headers,
            )
            await response.prepare(request)

            chunks: list[bytes] = []
            prev_human_event: str | None = None
            # Buffer for in-flight function call arguments, keyed by the
            # upstream's item_id. `response.function_call_arguments.done` is the
            # event that carries the tool name; the deltas carry partial JSON
            # strings of the arguments. We accumulate deltas as a fallback in
            # case the `done` event omits `arguments`.
            pending_calls: dict[str, str] = {}
            # Set when upstream emits inline tool-call markup in any text
            # payload (reasoning or output, delta or done). Some models leak
            # their raw function-call XML into text when generation goes off
            # template, and vLLM doesn't parse it. Closing the upstream and
            # tearing down the client connection forces the client to retry.
            aborted = False
            # Captured at abort time so the warning can show exactly what
            # fired it — useful for telling deterministic leaks from flaky ones.
            trigger: tuple[str, str, str] | None = None  # (event_type, value, marker)
            # State carried across `_parse_sse_chunk` calls so a `data:` line
            # split across two TCP reads is reassembled into one event. The
            # final pending event is flushed after the loop ends.
            sse_state = _SseParserState()
            async for chunk in upstream_resp.content.iter_any():
                if aborted:
                    chunks.append(chunk)
                    continue
                # Parse before forwarding so a chunk containing the markup is
                # never written to the client. We scan every event's payload
                # for `_INLINE_TOOL_CALL_MARKERS`; the recursive walk catches
                # both flat fields (`delta` / `text`) and nested text inside
                # `response.completed.response.output[*].content[*].text`.
                events, sse_state = _parse_sse_chunk(chunk, sse_state)
                if not quiet:
                    # For each event: check for inline tool-call markup
                    # first; if the event is bad, abort BEFORE emitting its
                    # content so the bad markup never reaches stdout. Safe
                    # events preceding a bad event in the same chunk still
                    # surface — useful for seeing what the model produced
                    # before it went off template.
                    for et, data in events:
                        if isinstance(data, dict):
                            match = _find_inline_tool_call(data)
                            if match is not None:
                                value, marker = match
                                trigger = (et, value, marker)
                                aborted = True
                                break
                        human_event: str | None = None
                        style = "normal"
                        emit_delta = False
                        tool_call_args: tuple[str, str, str] | None = None
                        if et == "response.reasoning_text.delta":
                            human_event = "reasoning"
                            style = "italic"
                            emit_delta = True
                        elif et == "response.output_text.delta":
                            human_event = "output"
                            style = "normal"
                            emit_delta = True
                        elif et == "response.function_call_arguments.delta":
                            if isinstance(data, dict):
                                item_id = data.get("item_id", "")
                                delta_str = data.get("delta", "")
                                if item_id and isinstance(delta_str, str):
                                    pending_calls[item_id] = (
                                        pending_calls.get(item_id, "") + delta_str
                                    )
                        elif et == "response.function_call_arguments.done":
                            if isinstance(data, dict):
                                name = data.get("name", "?")
                                item_id = data.get("item_id", "")
                                args = (
                                    data.get("arguments")
                                    if isinstance(data.get("arguments"), str)
                                    else pending_calls.get(item_id, "")
                                )
                                display, trimmed = _trim_to_line(args)
                                suffix = f" (trimmed {trimmed} chars)" if trimmed else ""
                                tool_call_args = (name, suffix, display)
                                pending_calls.pop(item_id, None)
                                human_event = "tool_call"
                        # Emit the transition newline BEFORE the section content
                        # so it joins the previous section's tail to this
                        # section's head with exactly one newline.
                        if (
                            prev_human_event is not None
                            and human_event is not None
                            and human_event != prev_human_event
                        ):
                            _log_human("", end="\n")
                        if tool_call_args is not None:
                            name, suffix, display = tool_call_args
                            _log_human(
                                f"tool call ({name}):{suffix}\n{display}",
                                "italic",
                                end="",
                            )
                        elif emit_delta and isinstance(data, dict):
                            delta = data.get("delta", "")
                            if delta:
                                _log_human(delta, style, end="")
                        if human_event:
                            prev_human_event = human_event
                else:
                    for _et, data in events:
                        if isinstance(data, dict):
                            match = _find_inline_tool_call(data)
                            if match is not None:
                                value, marker = match
                                trigger = (_et, value, marker)
                                aborted = True
                                break
                if aborted:
                    chunks.append(chunk)
                    upstream_resp.close()
                    break
                chunks.append(chunk)
                try:
                    await response.write(chunk)
                except (ConnectionResetError, asyncio.CancelledError):
                    upstream_resp.close()
                    break

            # End-of-stream flush: the parser held this event in `sse_state`
            # because its blank-line terminator never arrived — either the
            # upstream's last event was flushed without the terminator, or
            # the final chunk ended mid-data-line and no more chunks came.
            # Without this flush, the event's payload would be silently
            # dropped and any marker in it would slip past the abort. We
            # also scan the raw `data_str` (not just the parsed JSON) so a
            # truly truncated final event whose JSON never completes can't
            # slip through either.
            if not aborted and (sse_state.event_type is not None or sse_state.data_str is not None):
                et = sse_state.event_type if sse_state.event_type is not None else "message"
                data_str = sse_state.data_str or ""
                payload = _finalize_sse_payload(data_str)
                if payload is not None and isinstance(payload, dict):
                    match = _find_inline_tool_call(payload)
                    if match is not None:
                        value, marker = match
                        trigger = (et, value, marker)
                        aborted = True
                elif payload is None and data_str:
                    for m in _INLINE_TOOL_CALL_MARKERS:
                        if m in data_str:
                            trigger = (et, data_str, m)
                            aborted = True
                            break

            if aborted:
                if not quiet and trigger is not None:
                    _log_abort_warning(trigger, detail_stream)
            else:
                # The client may have disconnected between the last chunk
                # write and here — aiohttp raises ClientConnectionResetError
                # (a ConnectionResetError subclass) from `_write` in that
                # case. That's a normal hangup, not a bug; swallow it so the
                # traceback doesn't clutter logs.
                try:
                    await response.write_eof()
                except ConnectionResetError:
                    pass
                if not quiet:
                    _log_human("", end="\n")

            full_body = b"".join(chunks)
            elapsed_ms = (time.monotonic() - t0) * 1000
            log_response(provider, upstream_resp.status, dict(upstream_resp.headers), full_body, elapsed_ms, detail_stream)

            if aborted:
                # Headers are already sent (response.prepare() ran), so we
                # can't change the status code. Raising after prepare causes
                # aiohttp to close the transport, which is the only signal
                # we can send to force the client to retry.
                raise ConnectionResetError("upstream emitted inline tool-call markup")

            return response
    else:
        async with session.request(
            request.method, upstream_url,
            headers=fwd_headers, data=req_body,
            timeout=timeout,
        ) as upstream_resp:
            resp_body = await upstream_resp.read()
            elapsed_ms = (time.monotonic() - t0) * 1000

            # Same marker check as the streaming path, but on the full
            # JSON body — models can leak their raw tool-call template
            # into the output text of a non-streaming response just as
            # easily as into a delta (the /tmp/x case after the SSE fix
            # landed was exactly this shape).
            if not quiet:
                try:
                    body_obj = json.loads(resp_body)
                except (json.JSONDecodeError, UnicodeDecodeError):
                    body_obj = None
                if body_obj is not None:
                    match = _find_inline_tool_call(body_obj)
                    if match is not None:
                        value, marker = match
                        _log_abort_warning(("response.body", value, marker), detail_stream)
                        log_response(
                            provider, upstream_resp.status,
                            dict(upstream_resp.headers), resp_body,
                            elapsed_ms, detail_stream,
                        )
                        raise ConnectionResetError(
                            "upstream emitted inline tool-call markup"
                        )

            log_response(provider, upstream_resp.status, dict(upstream_resp.headers), resp_body, elapsed_ms, detail_stream)

            resp_headers = {
                k: v for k, v in upstream_resp.headers.items()
                if k.lower() not in HOP_BY_HOP
            }

            return web.Response(
                status=upstream_resp.status,
                headers=resp_headers,
                body=resp_body,
            )


# ---------------------------------------------------------------------------
# App lifecycle
# ---------------------------------------------------------------------------

async def on_startup(app: web.Application) -> None:
    app["session"] = ClientSession()


async def on_cleanup(app: web.Application) -> None:
    await app["session"].close()


def make_app(providers: dict[str, str], quiet: bool, detail_stream=None, log_dir=None) -> web.Application:
    """Build the aiohttp Application. Used by main() and by tests.
    detail_stream: where the detailed JSON log goes (open file, or None for stdout).
    log_dir: parent directory for per-session state files (or None to disable).
    """
    app = web.Application(
        client_max_size=64 * 1024 * 1024,
        middlewares=[_log_handler_errors],
    )
    app["providers"] = providers
    app["quiet"] = quiet
    app["detail_stream"] = detail_stream
    app["log_dir"] = log_dir
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_route("*", "/{path_info:.*}", handle)
    return app


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Multi-provider LLM tracing proxy",
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    parser.add_argument("--port", type=int, default=8080, help="Listen port (default: 8080)")
    parser.add_argument("--quiet", action="store_true", help="Disable stdout logging")
    parser.add_argument("--providers", default=str(Path(__file__).parent / "providers.toml"), help="Providers TOML config (default: ./providers.toml)")
    parser.add_argument("--log-dir", default=str(Path(__file__).parent / "log"), help="Directory for per-run log files (default: ./log)")
    parser.add_argument("--no-log-dir", action="store_true", help="Disable file logging (stdout only)")
    parser.add_argument("--max-log-size", type=_parse_size, default=_LOG_MAX_SIZE_DEFAULT,
                        help="Rotate the active log file once it exceeds this size (e.g. 100MB; default: 100MB)")
    parser.add_argument("--keep-logs", type=int, default=_LOG_KEEP_DEFAULT,
                        help="Retain at most this many log files, pruning older ones (default: 5)")
    args = parser.parse_args()

    try:
        from aiohttp import web as _  # noqa: F401
    except ImportError:
        print("Error: aiohttp not found. Install with: pip install aiohttp", file=sys.stderr)
        sys.exit(1)

    log_file = None
    original_stdout = sys.stdout
    original_stderr = sys.stderr
    if not args.no_log_dir and args.log_dir:
        log_dir = Path(args.log_dir)
        if log_dir.exists() and not log_dir.is_dir():
            raise SystemExit(
                f"Error: --log-dir path '{log_dir}' exists but is not a directory. "
                f"Remove or rename it, or pass --no-log-dir to skip file logging."
            )
        try:
            log_dir.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            raise SystemExit(f"Error: could not create log directory '{log_dir}': {e}")
        log_file = _RotatingLog(log_dir, args.max_log_size, args.keep_logs)
        sys.stdout = _TeeWriter(original_stdout, log_file)
        sys.stderr = _TeeWriter(original_stderr, log_file)
        print(f"Logging to: {log_file.path} (rotate at {args.max_log_size} bytes, keep up to {args.keep_logs})")

    try:
        providers = load_providers(args.providers)
        print("=========================================")
        print(" LLM Trace Proxy")
        print("=========================================")
        print(f" Listen:   http://localhost:{args.port}")
        print(f" Stdout:   {not args.quiet}")
        print(f" Config:   {args.providers}")
        if log_file:
            print(f" Log dir:  {args.log_dir}")
        print()
        print(" Routes:")
        for prefix, upstream in providers.items():
            print(f"   /{prefix}/* -> {upstream}/*")
        print()
        print(" OpenCode baseURLs:")
        for prefix in providers:
            print(f'   "{prefix}": "http://localhost:{args.port}/{prefix}/v1"')
        print("=========================================")
        print()

        app = make_app(
            providers,
            args.quiet,
            detail_stream=log_file,
            log_dir=Path(args.log_dir) if log_file else None,
        )
        web.run_app(app, host="127.0.0.1", port=args.port, print=None)
    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        if log_file:
            log_file.close()


class _TeeWriter:
    """File-like wrapper that writes to multiple streams (stdout + log file)."""

    def __init__(self, *streams) -> None:
        self._streams = streams

    def write(self, data) -> int:
        for s in self._streams:
            try:
                s.write(data)
            except Exception:
                pass
        return len(data)

    def flush(self) -> None:
        for s in self._streams:
            try:
                s.flush()
            except Exception:
                pass


_LOG_NAME_RE = re.compile(r"\d{4}-\d{2}-\d{2}T\d{6}(?:-\d+)?\.log\Z")
_LOG_KEEP_DEFAULT = 20
_LOG_MAX_SIZE_DEFAULT = 100 * 1024 * 1024  # 100 MB


def _parse_size(value: str) -> int:
    """Parse a human size like '5MB', '1G', or '4096' into bytes."""
    s = value.strip().lower()
    num = ""
    suffix = ""
    for ch in s:
        if ch.isdigit() or ch == ".":
            num += ch
        else:
            suffix += ch
    if not num:
        raise argparse.ArgumentTypeError(f"invalid size: {value!r}")
    scale = {"": 1, "b": 1, "k": 1024, "kb": 1024, "m": 1024**2, "mb": 1024**2,
             "g": 1024**3, "gb": 1024**3}
    if suffix not in scale:
        raise argparse.ArgumentTypeError(f"invalid size suffix: {value!r}")
    return int(float(num) * scale[suffix])


class _RotatingLog:
    """File-like log sink that rotates to a fresh timestamped file once the
    active file exceeds max_size, and prunes old proxy log files so at most
    `keep` are retained. Keeps latest.log pointing at the active file.
    """

    def __init__(self, log_dir: Path, max_size: int, keep: int) -> None:
        self._log_dir = log_dir
        self._max_size = max_size
        self._keep = max(1, keep)
        self._bytes = 0
        self._path: Path | None = None
        self._base: str | None = None
        self._seq: int | None = None
        self._file = self._open()

    @property
    def path(self) -> Path:
        assert self._path is not None
        return self._path

    def _max_suffix(self, base: str) -> int:
        best = 0
        for p in self._log_dir.glob(f"{base}-*.log"):
            m = re.match(rf"{re.escape(base)}-(\d+)\.log\Z", p.name)
            if m:
                best = max(best, int(m.group(1)))
        return best

    def _next_path(self) -> Path:
        base = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%M%S")
        if base != self._base or self._seq is None:
            # Seed from the largest existing suffix so we never collide with
            # (or shadow) files from a prior run in the same second, then keep
            # incrementing so filenames stay strictly ordered by creation time.
            self._base = base
            self._seq = self._max_suffix(base) + 1
        path = self._log_dir / f"{base}-{self._seq}.log"
        self._seq += 1
        return path

    def _open(self) -> object:
        path = self._next_path()
        f = open(path, "w", buffering=1)
        self._path = path
        self._bytes = 0
        latest = self._log_dir / "latest.log"
        if latest.is_symlink() or latest.exists():
            latest.unlink()
        latest.symlink_to(path.name)
        self._prune()
        return f

    def write(self, data) -> int:
        self._file.write(data)
        self._bytes += len(data)
        if self._max_size and self._bytes >= self._max_size:
            self.rotate()
        return len(data)

    def flush(self) -> None:
        self._file.flush()

    def rotate(self) -> None:
        self._file.close()
        self._file = self._open()

    def _log_sort_key(self, path: Path) -> tuple[str, int]:
        name = path.name[:-4]  # strip ".log"
        if "-" in name:
            base, _, num = name.rpartition("-")
            try:
                return (base, int(num))
            except ValueError:
                return (name, -1)
        return (name, -1)

    def _prune(self) -> None:
        candidates = [
            p for p in self._log_dir.iterdir()
            if p.is_file() and _LOG_NAME_RE.match(p.name)
        ]
        candidates.sort(key=self._log_sort_key, reverse=True)
        for old in candidates[self._keep:]:
            try:
                old.unlink()
            except OSError:
                pass

    def close(self) -> None:
        self._file.close()


if __name__ == "__main__":
    main()
