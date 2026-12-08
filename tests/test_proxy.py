"""End-to-end tests: the real proxy + a fake upstream server."""

from __future__ import annotations

import io
import json
import sys
from typing import AsyncIterator, Callable

import pytest
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer

from trace_llm import make_app


# ---------- Fake upstream ----------


class _DiscardStream:
    """File-like sink for the detailed JSON log in tests where capsys is
    used to capture the human-oriented stdout only."""

    def write(self, _): pass
    def flush(self): pass


class FakeUpstream:
    """Records every request and returns canned (optionally streaming) responses."""

    def __init__(self, stream_chunks: list[bytes] | None = None) -> None:
        self.received: list[dict] = []
        self.stream_chunks = stream_chunks
        self.app = web.Application()
        self.app.router.add_route("*", "/{path:.*}", self._handle)

    async def _handle(self, request: web.Request) -> web.StreamResponse:
        body = await request.read()
        self.received.append(
            {
                "method": request.method,
                "path": request.path,
                "headers": dict(request.headers),
                "body": body,
            }
        )
        if self.stream_chunks:
            resp = web.StreamResponse(
                status=200, headers={"content-type": "text/event-stream"}
            )
            await resp.prepare(request)
            for chunk in self.stream_chunks:
                await resp.write(chunk)
            await resp.write_eof()
            return resp
        echo_body: object = json.loads(body) if body else None
        return web.json_response({"echo_path": request.path, "echo_body": echo_body})


# ---------- Fixture ----------


@pytest.fixture
async def running_proxy(tmp_path) -> AsyncIterator[Callable[..., tuple[str, FakeUpstream]]]:
    """Factory that starts a (proxy, upstream) pair and tears both down at the end.

    Optional kwargs:
      stream_chunks: list of bytes to stream from the fake upstream.
      log_dir: directory for per-session state files (defaults to a fresh tmp_path).
      detail_stream: file-like for the detailed JSON log (defaults to stdout).
    """
    started: list[tuple[TestServer, TestServer]] = []

    async def _start(
        stream_chunks: list[bytes] | None = None,
        log_dir=None,
        detail_stream=None,
    ) -> tuple[str, FakeUpstream]:
        upstream = FakeUpstream(stream_chunks=stream_chunks)
        up_srv = TestServer(upstream.app)
        await up_srv.start_server()
        proxy_app = make_app(
            {"echo": f"http://{up_srv.host}:{up_srv.port}"},
            quiet=False,
            log_dir=log_dir if log_dir is not None else tmp_path,
            detail_stream=detail_stream,
        )
        proxy_srv = TestServer(proxy_app)
        await proxy_srv.start_server()
        started.append((proxy_srv, up_srv))
        return f"http://{proxy_srv.host}:{proxy_srv.port}", upstream

    yield _start

    for proxy_srv, up_srv in reversed(started):
        await proxy_srv.close()
        await up_srv.close()


# ---------- Tests ----------


async def test_proxies_plain_request(running_proxy):
    proxy_url, upstream = await running_proxy()
    async with ClientSession() as c:
        r = await c.post(
            f"{proxy_url}/echo/v1/messages",
            json={"hello": "world"},
        )
    assert r.status == 200
    data = await r.json()
    # Provider prefix was stripped from the upstream path
    assert data["echo_path"] == "/v1/messages"
    assert data["echo_body"] == {"hello": "world"}
    assert upstream.received[0]["method"] == "POST"
    assert json.loads(upstream.received[0]["body"]) == {"hello": "world"}


async def test_secret_header_forwarded_but_masked_in_stdout(
    running_proxy, capsys
):
    proxy_url, upstream = await running_proxy()
    secret = "sk-test-key-1234567890abcdef"
    async with ClientSession() as c:
        await c.post(
            f"{proxy_url}/echo/v1/messages",
            headers={"x-api-key": secret},
            json={"hi": 1},
        )
    # Forwarded in full to upstream
    assert upstream.received[0]["headers"]["x-api-key"] == secret
    # Not present in stdout
    assert secret not in capsys.readouterr().out


async def test_unknown_prefix_returns_404(running_proxy):
    proxy_url, upstream = await running_proxy()
    async with ClientSession() as c:
        r = await c.post(f"{proxy_url}/unknown/v1/messages", json={})
    assert r.status == 404
    body = await r.json()
    assert body["error"] == "Unknown provider prefix"
    assert upstream.received == []


async def test_streaming_passthrough(running_proxy):
    chunks = [b"event: a\ndata: 1\n\n", b"event: b\ndata: 2\n\n"]
    proxy_url, upstream = await running_proxy(stream_chunks=chunks)
    async with ClientSession() as c:
        r = await c.post(
            f"{proxy_url}/echo/v1/chat/completions",
            json={"stream": True, "model": "x"},
        )
    assert r.status == 200
    body = await r.read()
    assert body == b"".join(chunks)
    # Upstream saw the streaming flag, so the proxy took the streaming code path
    assert json.loads(upstream.received[0]["body"])["stream"] is True


async def test_hop_by_hop_headers_not_forwarded(running_proxy):
    proxy_url, upstream = await running_proxy()
    async with ClientSession() as c:
        await c.post(
            f"{proxy_url}/echo/v1/messages",
            headers={"Connection": "keep-alive", "X-Custom": "kept"},
            json={},
        )
    fwd = {k.lower() for k in upstream.received[0]["headers"]}
    assert "connection" not in fwd
    assert "x-custom" in fwd


async def test_streaming_sse_deltas_concatenate_without_per_chunk_newlines(
    running_proxy, capsys, monkeypatch
):
    """SSE text deltas from the upstream should be concatenated on stdout,
    not broken onto a new line per chunk."""
    import trace_llm as t
    # _log_human writes to sys.__stdout__, which capsys doesn't capture.
    # Stub _real_stdout to return sys.stdout so the human output is captured.
    monkeypatch.setattr(t, "_real_stdout", lambda: sys.stdout)
    sse_chunks = [
        b'event: response.output_text.delta\ndata: {"delta":"Hello"}\n\n',
        b'event: response.output_text.delta\ndata: {"delta":", "}\n\n',
        b'event: response.output_text.delta\ndata: {"delta":"world"}\n\n',
        b'event: response.output_text.delta\ndata: {"delta":"!"}\n\n',
        b'event: response.completed\ndata: [DONE]\n\n',
    ]
    proxy_url, upstream = await running_proxy(stream_chunks=sse_chunks)
    async with ClientSession() as c:
        r = await c.post(
            f"{proxy_url}/echo/v1/chat/completions",
            json={"stream": True, "model": "x"},
        )
    assert r.status == 200
    body = await r.read()
    assert body == b"".join(sse_chunks)
    out = capsys.readouterr().out
    print(f"DEBUG captured out: {out!r}", file=sys.stderr)
    # The human output should contain "Hello, world!" as one continuous string
    # (not broken onto multiple lines by per-delta newlines).
    assert "Hello, world!" in out


async def test_function_call_arguments_done_shows_tool_call_line(
    running_proxy, capsys, monkeypatch
):
    import trace_llm as t
    monkeypatch.setattr(t, "_real_stdout", lambda: sys.stdout)
    sse_chunks = [
        b'event: response.function_call_arguments.delta\n'
        b'data: {"delta":"{\\"cmd\\":\\"ls -la\\"}","item_id":"abc"}\n\n',
        b'event: response.function_call_arguments.done\n'
        b'data: {"arguments":"{\\"cmd\\":\\"ls -la\\"}","item_id":"abc",'
        b'"name":"exec_command"}\n\n',
        b'event: response.completed\ndata: [DONE]\n\n',
    ]
    proxy_url, upstream = await running_proxy(stream_chunks=sse_chunks)
    async with ClientSession() as c:
        r = await c.post(
            f"{proxy_url}/echo/v1/chat/completions",
            json={"stream": True, "model": "x"},
        )
    assert r.status == 200
    await r.read()
    out = capsys.readouterr().out
    assert "tool call (exec_command):" in out
    assert '{"cmd":"ls -la"}' in out


async def test_function_call_done_without_deltas_uses_arguments_field(
    running_proxy, capsys, monkeypatch
):
    """If the upstream only emits `done` (no per-character deltas), the
    proxy should still display the call using the `arguments` field on `done`."""
    import trace_llm as t
    monkeypatch.setattr(t, "_real_stdout", lambda: sys.stdout)
    sse_chunks = [
        b'event: response.function_call_arguments.done\n'
        b'data: {"arguments":"{\\"path\\":\\"/tmp\\"}","item_id":"x",'
        b'"name":"view_image"}\n\n',
        b'event: response.completed\ndata: [DONE]\n\n',
    ]
    proxy_url, upstream = await running_proxy(stream_chunks=sse_chunks)
    async with ClientSession() as c:
        r = await c.post(
            f"{proxy_url}/echo/v1/chat/completions",
            json={"stream": True, "model": "x"},
        )
    await r.read()
    out = capsys.readouterr().out
    assert "tool call (view_image):" in out
    assert '{"path":"/tmp"}' in out


async def test_parallel_function_calls_each_get_their_own_line(
    running_proxy, capsys, monkeypatch
):
    import trace_llm as t
    monkeypatch.setattr(t, "_real_stdout", lambda: sys.stdout)
    sse_chunks = [
        b'event: response.function_call_arguments.done\n'
        b'data: {"arguments":"{\\"a\\":1}","item_id":"id1","name":"tool_a"}\n\n',
        b'event: response.function_call_arguments.done\n'
        b'data: {"arguments":"{\\"b\\":2}","item_id":"id2","name":"tool_b"}\n\n',
        b'event: response.completed\ndata: [DONE]\n\n',
    ]
    proxy_url, upstream = await running_proxy(stream_chunks=sse_chunks)
    async with ClientSession() as c:
        r = await c.post(
            f"{proxy_url}/echo/v1/chat/completions",
            json={"stream": True, "model": "x"},
        )
    await r.read()
    out = capsys.readouterr().out
    assert "tool call (tool_a):" in out
    assert "tool call (tool_b):" in out
    assert '{"a":1}' in out
    assert '{"b":2}' in out


async def test_function_call_after_text_gets_transition_newline(
    running_proxy, capsys, monkeypatch
):
    """A reasoning→output→tool_call sequence should produce three distinct
    lines on stdout, separated by newlines."""
    import trace_llm as t
    monkeypatch.setattr(t, "_real_stdout", lambda: sys.stdout)
    sse_chunks = [
        b'event: response.reasoning_text.delta\ndata: {"delta":"thinking"}\n\n',
        b'event: response.output_text.delta\ndata: {"delta":"answering"}\n\n',
        b'event: response.function_call_arguments.done\n'
        b'data: {"arguments":"{}","item_id":"z","name":"noop"}\n\n',
        b'event: response.completed\ndata: [DONE]\n\n',
    ]
    proxy_url, upstream = await running_proxy(stream_chunks=sse_chunks)
    async with ClientSession() as c:
        r = await c.post(
            f"{proxy_url}/echo/v1/chat/completions",
            json={"stream": True, "model": "x"},
        )
    await r.read()
    out = capsys.readouterr().out
    assert "thinking" in out
    assert "answering" in out
    assert "tool call (noop):" in out


async def test_long_tool_call_arguments_are_trimmed_with_count(
    running_proxy, capsys, monkeypatch
):
    import trace_llm as t
    monkeypatch.setattr(t, "_real_stdout", lambda: sys.stdout)
    long_args = "x" * 500
    sse_chunks = [
        b'event: response.function_call_arguments.done\n'
        + f'data: {{"arguments":"{long_args}","item_id":"long","name":"big"}}\n\n'.encode(),
        b'event: response.completed\ndata: [DONE]\n\n',
    ]
    proxy_url, upstream = await running_proxy(
        stream_chunks=sse_chunks, detail_stream=_DiscardStream()
    )
    async with ClientSession() as c:
        r = await c.post(
            f"{proxy_url}/echo/v1/chat/completions",
            json={"stream": True, "model": "x"},
        )
    await r.read()
    out = capsys.readouterr().out
    assert "tool call (big):" in out
    assert "trimmed" in out
    # The display shouldn't carry the full 500-char payload.
    assert long_args not in out


async def test_dense_output_one_newline_between_sections_no_blank_lines(
    running_proxy, capsys, monkeypatch
):
    """A reasoning → output → tool_call sequence should produce a single
    line per logical chunk, joined by exactly one newline (no blank lines)."""
    import trace_llm as t
    monkeypatch.setattr(t, "_real_stdout", lambda: sys.stdout)
    sse_chunks = [
        b'event: response.reasoning_text.delta\ndata: {"delta":"thinking"}\n\n',
        b'event: response.output_text.delta\ndata: {"delta":"answering"}\n\n',
        b'event: response.function_call_arguments.done\n'
        b'data: {"arguments":"{}","item_id":"z","name":"noop"}\n\n',
        b'event: response.completed\ndata: [DONE]\n\n',
    ]
    proxy_url, upstream = await running_proxy(
        stream_chunks=sse_chunks, detail_stream=_DiscardStream()
    )
    async with ClientSession() as c:
        r = await c.post(
            f"{proxy_url}/echo/v1/chat/completions",
            json={"stream": True, "model": "x"},
        )
    await r.read()
    out = capsys.readouterr().out
    assert out == "thinking\nanswering\ntool call (noop):\n{}\n"


async def test_first_section_has_no_leading_newline(
    running_proxy, capsys, monkeypatch
):
    """The very first human section in a stream should not have a leading
    newline (only the user-message block above it provides separation)."""
    import trace_llm as t
    monkeypatch.setattr(t, "_real_stdout", lambda: sys.stdout)
    sse_chunks = [
        b'event: response.output_text.delta\ndata: {"delta":"first!"}\n\n',
        b'event: response.completed\ndata: [DONE]\n\n',
    ]
    proxy_url, upstream = await running_proxy(
        stream_chunks=sse_chunks, detail_stream=_DiscardStream()
    )
    async with ClientSession() as c:
        r = await c.post(
            f"{proxy_url}/echo/v1/chat/completions",
            json={"stream": True, "model": "x"},
        )
    await r.read()
    out = capsys.readouterr().out
    assert out == "first!\n"


async def test_system_tools_shown_on_first_turn(
    running_proxy, capsys, monkeypatch
):
    import trace_llm as t
    monkeypatch.setattr(t, "_real_stdout", lambda: sys.stdout)
    proxy_url, upstream = await running_proxy(detail_stream=_DiscardStream())
    async with ClientSession() as c:
        await c.post(
            f"{proxy_url}/echo/v1/messages",
            json={
                "instructions": "You are a coding agent.",
                "tools": [
                    {"name": "exec_command"},
                    {"name": "view_image"},
                ],
                "input": [
                    {"type": "message", "role": "user", "content": [
                        {"type": "input_text", "text": "hi"}
                    ]},
                ],
                "client_metadata": {"session_id": "s1", "turn_id": "t1"},
            },
        )
    out = capsys.readouterr().out
    assert "system:" in out
    assert "You are a coding agent." in out
    assert "tools:" in out
    assert "exec_command" in out
    assert "view_image" in out


async def test_system_tools_omitted_when_unchanged(
    running_proxy, capsys, monkeypatch
):
    import trace_llm as t
    monkeypatch.setattr(t, "_real_stdout", lambda: sys.stdout)
    proxy_url, upstream = await running_proxy(detail_stream=_DiscardStream())
    body = {
        "instructions": "You are a coding agent.",
        "tools": [{"name": "exec_command"}],
        "input": [
            {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "turn 1"}
            ]},
        ],
        "client_metadata": {"session_id": "s2", "turn_id": "t1"},
    }
    async with ClientSession() as c:
        # Turn 1 — system/tools emitted.
        await c.post(f"{proxy_url}/echo/v1/messages", json=body)
        first_out = capsys.readouterr().out
        # Turn 2 — same instructions/tools. Only the user delta should appear.
        body2 = dict(body)
        body2["input"] = body["input"] + [
            {"type": "message", "role": "user", "content": [
                {"type": "input_text", "text": "turn 2"}
            ]},
        ]
        body2["client_metadata"] = {"session_id": "s2", "turn_id": "t2"}
        await c.post(f"{proxy_url}/echo/v1/messages", json=body2)
        second_out = capsys.readouterr().out

    assert "system:" in first_out
    assert "tools:" in first_out
    # Turn 2 must NOT re-emit system or tools (signature unchanged).
    assert "system:" not in second_out
    assert "tools:" not in second_out
    # But turn 2's user message should still show.
    assert "turn 2" in second_out


async def test_system_tools_reemitted_when_changed(
    running_proxy, capsys, monkeypatch
):
    import trace_llm as t
    monkeypatch.setattr(t, "_real_stdout", lambda: sys.stdout)
    proxy_url, upstream = await running_proxy(detail_stream=_DiscardStream())
    async with ClientSession() as c:
        # Turn 1 — initial system/tools.
        await c.post(
            f"{proxy_url}/echo/v1/messages",
            json={
                "instructions": "You are a coding agent.",
                "tools": [{"name": "exec_command"}],
                "input": [{"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": "first"}
                ]}],
                "client_metadata": {"session_id": "s3", "turn_id": "t1"},
            },
        )
        first_out = capsys.readouterr().out
        # Turn 2 — same conversation, but client swaps in a new tool.
        await c.post(
            f"{proxy_url}/echo/v1/messages",
            json={
                "instructions": "You are a coding agent.",
                "tools": [
                    {"name": "exec_command"},
                    {"name": "view_image"},
                ],
                "input": [{"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": "first"}
                ]}, {"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": "second"}
                ]}],
                "client_metadata": {"session_id": "s3", "turn_id": "t2"},
            },
        )
        second_out = capsys.readouterr().out

    assert "system:" in first_out
    # New tool shows up because the tools list changed.
    assert "view_image" in second_out
    assert "tools:" in second_out


async def test_long_system_prompt_is_trimmed_with_count(
    running_proxy, capsys, monkeypatch
):
    import trace_llm as t
    monkeypatch.setattr(t, "_real_stdout", lambda: sys.stdout)
    proxy_url, upstream = await running_proxy(detail_stream=_DiscardStream())
    long_prompt = "x" * 600
    async with ClientSession() as c:
        await c.post(
            f"{proxy_url}/echo/v1/messages",
            json={
                "instructions": long_prompt,
                "tools": [],
                "input": [{"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": "hi"}
                ]}],
                "client_metadata": {"session_id": "s4", "turn_id": "t1"},
            },
        )
    out = capsys.readouterr().out
    assert "system:" in out
    assert "trimmed" in out
    # The display string itself should not contain the full prompt.
    assert long_prompt not in out


async def test_tools_list_is_not_trimmed_even_when_long(
    running_proxy, capsys, monkeypatch
):
    """The tools list is small, only re-emitted when the system context
    changes, and useful for debugging — never trim it, even with many tools."""
    import trace_llm as t
    monkeypatch.setattr(t, "_real_stdout", lambda: sys.stdout)
    # Build a long list of tool names — well beyond the 200-char trim threshold.
    tool_names = [f"tool_{i:03d}_with_a_longer_name" for i in range(30)]
    proxy_url, upstream = await running_proxy(detail_stream=_DiscardStream())
    async with ClientSession() as c:
        await c.post(
            f"{proxy_url}/echo/v1/messages",
            json={
                "instructions": "hi",
                "tools": [{"name": n} for n in tool_names],
                "input": [{"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": "go"}
                ]}],
                "client_metadata": {"session_id": "s5", "turn_id": "t1"},
            },
        )
    out = capsys.readouterr().out
    assert "tools:" in out
    # Every tool name appears in the output — nothing was trimmed.
    for name in tool_names:
        assert name in out
    # And no "trimmed" annotation on the tools line.
    tools_line = [ln for ln in out.splitlines() if ln.startswith("tools:")][0]
    assert "trimmed" not in tools_line


async def test_abort_on_inline_tool_call_markup_in_output_text_delta(
    running_proxy, capsys, monkeypatch
):
    """Inline raw function-call markup in a streaming output_text delta
    means the model leaked its tool-call template and vLLM didn't parse it.
    The proxy closes the upstream, raises after `prepare()` so aiohttp
    resets the transport (forcing the client to retry), and warns on
    stdout. The chunk carrying the markup is never forwarded or
    human-emitted; chunks before it are."""
    import trace_llm as t
    monkeypatch.setattr(t, "_real_stdout", lambda: sys.stdout)
    marker = t._INLINE_TOOL_CALL_MARKERS[0]
    safe_prefix = (
        b'event: response.output_text.delta\n'
        b'data: {"delta":"safe prefix","item_id":"o1"}\n\n'
    )
    bad = (
        b'event: response.output_text.delta\n'
        b'data: {"delta":"' + marker.encode() + b'","item_id":"o1"}\n\n'
    )
    followup = (
        b'event: response.output_text.delta\n'
        b'data: {"delta":"after abort","item_id":"o1"}\n\n'
    )
    proxy_url, upstream = await running_proxy(
        stream_chunks=[safe_prefix, bad, followup],
        detail_stream=_DiscardStream(),
    )
    async with ClientSession() as c:
        r = await c.post(
            f"{proxy_url}/echo/v1/chat/completions",
            json={"stream": True, "model": "x"},
        )
    assert r.status == 200
    # Server raised after prepare() so the transport is reset; the client
    # sees a truncated response and retries.
    try:
        await r.read()
    except Exception:
        pass
    out = capsys.readouterr().out
    assert "⚠ abort: upstream emitted inline tool-call markup" in out
    # The safe prefix was emitted before the abort.
    assert "safe prefix" in out
    # The trigger report names the matched value; the bad chunk itself was
    # not forwarded as a separate streaming event.
    assert "matched value:" in out
    # The followup chunk (sent after the bad one) is dropped, not emitted.
    assert "after abort" not in out


async def test_abort_block_lands_in_detail_log(
    running_proxy, capsys, monkeypatch
):
    """The abort warning must also be written to the detailed log file
    so an operator can `grep "⚠ abort:" log/*.log` to find past aborts
    after the proxy has stopped running. The human stdout emission alone
    is gone once the process exits."""
    import trace_llm as t
    monkeypatch.setattr(t, "_real_stdout", lambda: sys.stdout)
    marker = t._INLINE_TOOL_CALL_MARKERS[0]
    safe = (
        b'event: response.output_text.delta\n'
        b'data: {"delta":"safe","item_id":"o1"}\n\n'
    )
    bad = (
        b'event: response.output_text.delta\n'
        b'data: {"delta":"' + marker.encode() + b'","item_id":"o1"}\n\n'
    )
    detail = io.StringIO()
    proxy_url, upstream = await running_proxy(
        stream_chunks=[safe, bad], detail_stream=detail,
    )
    async with ClientSession() as c:
        r = await c.post(
            f"{proxy_url}/echo/v1/chat/completions",
            json={"stream": True, "model": "x"},
        )
    assert r.status == 200
    try:
        await r.read()
    except Exception:
        pass
    log_text = detail.getvalue()
    # Distinctive ABORT banner so it's visually separate from REQUEST/RESPONSE.
    assert "-- ABORT" in log_text
    # Same static text the human stdout block uses — grep-friendly.
    assert "⚠ abort: upstream emitted inline tool-call markup; client will retry" in log_text
    assert f"marker: {marker!r}" in log_text
    # The abort lands AFTER the partial response is logged, so the bad
    # chunk is still in the detailed log for forensics.
    assert marker.encode().decode() in log_text


async def test_abort_on_inline_tool_call_markup_in_reasoning_text_delta(
    running_proxy, capsys, monkeypatch
):
    """Same abort logic applies to reasoning_text deltas — model leaks can
    appear there too, not just in output_text."""
    import trace_llm as t
    monkeypatch.setattr(t, "_real_stdout", lambda: sys.stdout)
    marker = t._INLINE_TOOL_CALL_MARKERS[0]
    safe = (
        b'event: response.reasoning_text.delta\n'
        b'data: {"delta":"thinking","item_id":"r1"}\n\n'
    )
    bad = (
        b'event: response.reasoning_text.delta\n'
        b'data: {"delta":"' + marker.encode() + b'","item_id":"r1"}\n\n'
    )
    proxy_url, upstream = await running_proxy(
        stream_chunks=[safe, bad],
        detail_stream=_DiscardStream(),
    )
    async with ClientSession() as c:
        r = await c.post(
            f"{proxy_url}/echo/v1/chat/completions",
            json={"stream": True, "model": "x"},
        )
    assert r.status == 200
    try:
        await r.read()
    except Exception:
        pass
    out = capsys.readouterr().out
    assert "⚠ abort: upstream emitted inline tool-call markup" in out
    assert "thinking" in out
    assert "matched value:" in out


async def test_clean_stream_does_not_abort(
    running_proxy, capsys, monkeypatch
):
    """Regression: a normal tool call delivered through
    `function_call_arguments.done` must NOT trigger the abort — only the
    raw XML markup does."""
    import trace_llm as t
    monkeypatch.setattr(t, "_real_stdout", lambda: sys.stdout)
    sse_chunks = [
        b'event: response.function_call_arguments.done\n'
        b'data: {"arguments":"{\\"cmd\\":\\"ls\\"}","item_id":"abc",'
        b'"name":"exec_command"}\n\n',
        b'event: response.completed\ndata: [DONE]\n\n',
    ]
    proxy_url, upstream = await running_proxy(stream_chunks=sse_chunks)
    async with ClientSession() as c:
        r = await c.post(
            f"{proxy_url}/echo/v1/chat/completions",
            json={"stream": True, "model": "x"},
        )
    assert r.status == 200
    body = await r.read()
    # Full stream forwarded, no partial abort.
    assert b"exec_command" in body
    assert b"[DONE]" in body
    out = capsys.readouterr().out
    assert "tool call (exec_command):" in out
    assert "⚠ abort" not in out


async def test_abort_on_inline_tool_call_markup_in_response_completed(
    running_proxy, capsys, monkeypatch
):
    """The original case from the log: the markup appears in the FINAL
    payload inside `response.completed.response.output[*].content[*].text`,
    not in any delta. The recursive walk must surface this and abort."""
    import trace_llm as t
    monkeypatch.setattr(t, "_real_stdout", lambda: sys.stdout)
    marker = t._INLINE_TOOL_CALL_MARKERS[0]
    safe = (
        b'event: response.output_text.delta\n'
        b'data: {"delta":"all good","item_id":"o1"}\n\n'
    )
    # Markup lives in the nested text of the final event.
    bad = (
        b'event: response.completed\n'
        b'data: {"response":{"id":"r1","output":[{"type":"message",'
        b'"content":[{"type":"output_text",'
        b'"text":"' + marker.encode() + b'"}]}]}}\n\n'
    )
    proxy_url, upstream = await running_proxy(
        stream_chunks=[safe, bad],
        detail_stream=_DiscardStream(),
    )
    async with ClientSession() as c:
        r = await c.post(
            f"{proxy_url}/echo/v1/chat/completions",
            json={"stream": True, "model": "x"},
        )
    assert r.status == 200
    try:
        await r.read()
    except Exception:
        pass
    out = capsys.readouterr().out
    assert "⚠ abort: upstream emitted inline tool-call markup" in out
    # The safe delta before the bad completed event is surfaced.
    assert "all good" in out
    # The nested markup is reported in the trigger report.
    assert "matched value:" in out


async def test_partial_progress_emitted_before_abort(
    running_proxy, capsys, monkeypatch
):
    """Chunks emitted on the human stream before the abort ARE surfaced
    on stdout — useful for debugging what the model produced before it
    went off template."""
    import trace_llm as t
    monkeypatch.setattr(t, "_real_stdout", lambda: sys.stdout)
    marker = t._INLINE_TOOL_CALL_MARKERS[0]
    chunk_a = (
        b'event: response.output_text.delta\n'
        b'data: {"delta":"AAA","item_id":"o1"}\n\n'
    )
    chunk_b = (
        b'event: response.output_text.delta\n'
        b'data: {"delta":"BBB","item_id":"o1"}\n\n'
    )
    chunk_c = (
        b'event: response.output_text.delta\n'
        b'data: {"delta":"' + marker.encode() + b'","item_id":"o1"}\n\n'
    )
    chunk_d = (
        b'event: response.output_text.delta\n'
        b'data: {"delta":"DDD","item_id":"o1"}\n\n'
    )
    proxy_url, upstream = await running_proxy(
        stream_chunks=[chunk_a, chunk_b, chunk_c, chunk_d],
        detail_stream=_DiscardStream(),
    )
    async with ClientSession() as c:
        r = await c.post(
            f"{proxy_url}/echo/v1/chat/completions",
            json={"stream": True, "model": "x"},
        )
    assert r.status == 200
    try:
        await r.read()
    except Exception:
        pass
    out = capsys.readouterr().out
    # A and B were emitted before the abort.
    assert "AAA" in out
    assert "BBB" in out
    # The bad chunk and the followup were not emitted as streaming events.
    assert "DDD" not in out
    # The trigger report names what was matched.
    assert "matched value:" in out
    assert "⚠ abort" in out


async def test_chunk_with_no_trailing_blank_line_is_still_parsed(
    running_proxy, capsys, monkeypatch
):
    """Regression: the upstream sometimes flushes the final SSE event as
    one TCP write WITHOUT the trailing blank line. The streaming loop now
    flushes the pending `data:` after `iter_any()` ends, defaulting the
    event type to `message` per the SSE spec when no `event:` line was
    seen — so the abort fires here too."""
    import trace_llm as t
    monkeypatch.setattr(t, "_real_stdout", lambda: sys.stdout)
    marker = t._INLINE_TOOL_CALL_MARKERS[0]
    # Chunk: a single `data:` line, NO `event:` line, NO trailing blank
    # line. The default event type is `message` per the SSE spec.
    chunk = (
        b'data: {"response":{"id":"r1","output":[{"type":"message",'
        b'"content":[{"type":"output_text","text":"' + marker.encode() + b'"}]}]}}\n'
    )
    proxy_url, upstream = await running_proxy(
        stream_chunks=[chunk],
        detail_stream=_DiscardStream(),
    )
    async with ClientSession() as c:
        r = await c.post(
            f"{proxy_url}/echo/v1/chat/completions",
            json={"stream": True, "model": "x"},
        )
    assert r.status == 200
    try:
        await r.read()
    except Exception:
        pass
    out = capsys.readouterr().out
    assert "⚠ abort: upstream emitted inline tool-call markup" in out
    # The default `message` event type surfaces in the trigger report.
    assert "event: message" in out


async def test_partial_chunk_alone_does_not_fire(
    running_proxy, capsys, monkeypatch
):
    """A chunk that ends MID-data-line (continuation expected in the next
    chunk) is buffered into the parser state, not emitted as a partial
    event. With only this chunk in the stream, the loop ends and the EOF
    flush runs, but the JSON is incomplete so the marker check has nothing
    to match against — no abort, no marker report."""
    import trace_llm as t
    monkeypatch.setattr(t, "_real_stdout", lambda: sys.stdout)
    # Half an event — no terminator, no closing brace.
    chunk = b'event: response.output_text.delta\ndata: {"delta":"hel'
    proxy_url, upstream = await running_proxy(
        stream_chunks=[chunk],
        detail_stream=_DiscardStream(),
    )
    async with ClientSession() as c:
        r = await c.post(
            f"{proxy_url}/echo/v1/chat/completions",
            json={"stream": True, "model": "x"},
        )
    assert r.status == 200
    try:
        await r.read()
    except Exception:
        pass
    out = capsys.readouterr().out
    assert "⚠ abort" not in out


async def test_event_split_across_two_chunks_with_marker_aborts(
    running_proxy, capsys, monkeypatch
):
    """Regression: a `response.completed` event whose `data:` JSON is split
    across two TCP reads must reassemble into one event so the abort
    check sees the parsed payload. Without the stateful parser, the first
    chunk yields `(event_type, None)` (JSON parse fails) and the second
    chunk yields nothing (its first line is a continuation that the old
    parser ignored) — the marker never gets scanned and the response
    slips through. The fix threads `_SseParserState` across calls so the
    continuation line concatenates with the buffered `data_str`."""
    import trace_llm as t
    monkeypatch.setattr(t, "_real_stdout", lambda: sys.stdout)
    marker = t._INLINE_TOOL_CALL_MARKERS[0]
    # A response.completed payload with the marker inside the message text.
    # We split the JSON mid-string value so neither chunk alone parses.
    # Split point sits inside the `"text":"<marker>"` string — both halves
    # are syntactically invalid JSON on their own.
    payload_prefix = (
        b'{"response":{"id":"r1","output":[{"type":"message",'
        b'"content":[{"type":"output_text","text":"'
    )
    payload_suffix = marker.encode() + b'"}]}]}}\n'
    chunk_a = b'event: response.completed\ndata: ' + payload_prefix
    chunk_b = payload_suffix + b'\n'
    proxy_url, upstream = await running_proxy(
        stream_chunks=[chunk_a, chunk_b],
        detail_stream=_DiscardStream(),
    )
    async with ClientSession() as c:
        r = await c.post(
            f"{proxy_url}/echo/v1/chat/completions",
            json={"stream": True, "model": "x"},
        )
    assert r.status == 200
    try:
        await r.read()
    except Exception:
        pass
    out = capsys.readouterr().out
    assert "⚠ abort: upstream emitted inline tool-call markup" in out
    # The reassembled event type surfaces in the trigger report.
    assert "event: response.completed" in out
    # The trigger report names what was matched.
    assert "matched value:" in out


async def test_marker_bytes_split_across_two_chunks_aborts(
    running_proxy, capsys, monkeypatch
):
    """Regression: the marker signature can land right at the chunk
    boundary too — neither chunk's `data_str` alone contains the full
    24-byte marker. The continuation-concatenation reassembles the bytes
    before the JSON terminator arrives, so the parsed event has the
    marker and the abort fires. Without this, the per-chunk scan misses
    the signature entirely and the leak slips through."""
    import trace_llm as t
    monkeypatch.setattr(t, "_real_stdout", lambda: sys.stdout)
    marker = t._INLINE_TOOL_CALL_MARKERS[0]
    # Split the marker at byte 10 so neither chunk's data_str alone
    # contains the full signature.
    marker_first = marker.encode()[:10]
    marker_second = marker.encode()[10:]
    chunk_a = (
        b"event: response.completed\ndata: "
        + b'{"r":{"text":"'
        + marker_first
    )
    chunk_b = marker_second + b'"}}\n\n'
    # Sanity check: the full marker is in neither half on its own.
    assert marker.encode() not in chunk_a
    assert marker.encode() not in chunk_b
    proxy_url, upstream = await running_proxy(
        stream_chunks=[chunk_a, chunk_b],
        detail_stream=_DiscardStream(),
    )
    async with ClientSession() as c:
        r = await c.post(
            f"{proxy_url}/echo/v1/chat/completions",
            json={"stream": True, "model": "x"},
        )
    assert r.status == 200
    try:
        await r.read()
    except Exception:
        pass
    out = capsys.readouterr().out
    assert "⚠ abort: upstream emitted inline tool-call markup" in out
    assert "event: response.completed" in out


async def test_non_streaming_body_with_marker_aborts(
    running_proxy, capsys, monkeypatch
):
    """Regression: a NON-streaming response body that contains the marker
    must also abort. The streaming-path marker check doesn't help here —
    the body is one big JSON blob, not SSE events. This is exactly the
    shape the second /tmp/x case took (raw pretty-printed JSON body)."""
    import trace_llm as t
    monkeypatch.setattr(t, "_real_stdout", lambda: sys.stdout)
    marker = t._INLINE_TOOL_CALL_MARKERS[0]
    body = (
        b'{"response":{"id":"r1","output":[{"type":"message",'
        b'"content":[{"type":"output_text","text":"' + marker.encode() + b'"}]}]}}'
    )
    # Override FakeUpstream to return the canned body instead of echoing the request.
    from aiohttp import web
    class _BodyUpstream:
        def __init__(self, body):
            self.body = body
            self.app = web.Application()
            self.app.router.add_route("*", "/{path:.*}", self._handle)
        async def _handle(self, request):
            return web.Response(
                status=200,
                headers={"content-type": "application/json"},
                body=self.body,
            )
    up = _BodyUpstream(body)
    up_srv = TestServer(up.app)
    await up_srv.start_server()
    proxy_app = t.make_app(
        {"echo": f"http://{up_srv.host}:{up_srv.port}"},
        quiet=False,
        log_dir="/tmp/test_log_dir",
        detail_stream=_DiscardStream(),
    )
    proxy_srv = TestServer(proxy_app)
    await proxy_srv.start_server()
    try:
        async with ClientSession() as c:
            r = await c.post(
                f"http://{proxy_srv.host}:{proxy_srv.port}/echo/v1/chat/completions",
                json={"stream": False, "model": "x"},
            )
        assert r.status == 500
        try:
            await r.read()
        except Exception:
            pass
        out = capsys.readouterr().out
        assert "⚠ abort: upstream emitted inline tool-call markup" in out
        assert "event: response.body" in out
    finally:
        await proxy_srv.close()
        await up_srv.close()


async def test_non_streaming_body_without_marker_passes_through(
    running_proxy, capsys, monkeypatch
):
    """Regression: a clean non-streaming body is forwarded unchanged."""
    import trace_llm as t
    monkeypatch.setattr(t, "_real_stdout", lambda: sys.stdout)
    body = b'{"response":{"id":"r1","output":[{"type":"message","content":[{"type":"output_text","text":"clean"}]}]}}'
    from aiohttp import web
    class _BodyUpstream:
        def __init__(self, body):
            self.body = body
            self.app = web.Application()
            self.app.router.add_route("*", "/{path:.*}", self._handle)
        async def _handle(self, request):
            return web.Response(
                status=200,
                headers={"content-type": "application/json"},
                body=self.body,
            )
    up = _BodyUpstream(body)
    up_srv = TestServer(up.app)
    await up_srv.start_server()
    proxy_app = t.make_app(
        {"echo": f"http://{up_srv.host}:{up_srv.port}"},
        quiet=False,
        log_dir="/tmp/test_log_dir",
        detail_stream=_DiscardStream(),
    )
    proxy_srv = TestServer(proxy_app)
    await proxy_srv.start_server()
    try:
        async with ClientSession() as c:
            r = await c.post(
                f"http://{proxy_srv.host}:{proxy_srv.port}/echo/v1/chat/completions",
                json={"stream": False, "model": "x"},
            )
        assert r.status == 200
        resp_body = await r.read()
        assert resp_body == body
        out = capsys.readouterr().out
        assert "⚠ abort" not in out
    finally:
        await proxy_srv.close()
        await up_srv.close()


async def test_abort_message_reports_what_triggered_it(
    running_proxy, capsys, monkeypatch
):
    """The abort warning must report the event type, the matched marker,
    and the matched value so the operator can tell deterministic leaks
    from flaky ones."""
    import trace_llm as t
    monkeypatch.setattr(t, "_real_stdout", lambda: sys.stdout)
    marker = t._INLINE_TOOL_CALL_MARKERS[0]
    safe = (
        b'event: response.output_text.delta\n'
        b'data: {"delta":"hello","item_id":"o1"}\n\n'
    )
    bad = (
        b'event: response.output_text.delta\n'
        b'data: {"delta":"hello ' + marker.encode() + b' world","item_id":"o1"}\n\n'
    )
    proxy_url, upstream = await running_proxy(
        stream_chunks=[safe, bad],
        detail_stream=_DiscardStream(),
    )
    async with ClientSession() as c:
        r = await c.post(
            f"{proxy_url}/echo/v1/chat/completions",
            json={"stream": True, "model": "x"},
        )
    assert r.status == 200
    try:
        await r.read()
    except Exception:
        pass
    out = capsys.readouterr().out
    # The trigger report includes the event type, the marker (as a Python
    # repr so unusual characters are visible), and the matched value.
    assert "event: response.output_text.delta" in out
    assert f"marker: {marker!r}" in out
    assert marker in out


async def test_turn_surfaces_all_items_in_order(
    running_proxy, capsys, monkeypatch
):
    """A turn can carry multiple new input items — a user message, a tool
    result, another user message, etc. The proxy surfaces ALL of them in
    chronological order, not just the last one. Tool results use the
    `client tool result:` prefix so they're distinguishable from user
    text (`client → agent:`)."""
    import trace_llm as t
    monkeypatch.setattr(t, "_real_stdout", lambda: sys.stdout)
    proxy_url, upstream = await running_proxy(detail_stream=_DiscardStream())
    async with ClientSession() as c:
        # Turn 1 — user asks the model to do something.
        await c.post(
            f"{proxy_url}/echo/v1/messages",
            json={
                "instructions": "agent",
                "tools": [],
                "input": [{"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": "first"}
                ]}],
                "client_metadata": {"session_id": "turn-surf", "turn_id": "t1"},
            },
        )
        # Turn 2 — model produced a tool call; client returns the result
        # AND a follow-up user message in the same turn.
        await c.post(
            f"{proxy_url}/echo/v1/messages",
            json={
                "instructions": "agent",
                "tools": [],
                "input": [
                    {"type": "message", "role": "user", "content": [
                        {"type": "input_text", "text": "first"}
                    ]},
                    {"type": "function_call_output", "call_id": "c1",
                     "output": "ls: file1 file2"},
                    {"type": "message", "role": "user", "content": [
                        {"type": "input_text", "text": "now cat file1"}
                    ]},
                ],
                "client_metadata": {"session_id": "turn-surf", "turn_id": "t2"},
            },
        )
    out = capsys.readouterr().out
    # All three items appear, in order.
    assert "client → agent:" in out
    assert "first" in out
    assert "client tool result:" in out
    assert "ls: file1 file2" in out
    assert "now cat file1" in out
    # Order check: tool result comes between the two user messages.
    pos_first = out.find("first")
    pos_tool = out.find("client tool result:")
    pos_follow = out.find("now cat file1")
    assert pos_first < pos_tool < pos_follow


async def test_turn_with_only_tool_results_still_surfaces(
    running_proxy, capsys, monkeypatch
):
    """A turn that's purely tool-result returns (no new user text) used to
    produce no stdout output. Now the tool result is surfaced."""
    import trace_llm as t
    monkeypatch.setattr(t, "_real_stdout", lambda: sys.stdout)
    proxy_url, upstream = await running_proxy(detail_stream=_DiscardStream())
    async with ClientSession() as c:
        # Turn 1 — establish context.
        await c.post(
            f"{proxy_url}/echo/v1/messages",
            json={
                "instructions": "agent",
                "tools": [],
                "input": [{"type": "message", "role": "user", "content": [
                    {"type": "input_text", "text": "kickoff"}
                ]}],
                "client_metadata": {"session_id": "tool-only", "turn_id": "t1"},
            },
        )
        first_out = capsys.readouterr().out
        # Turn 2 — only a tool result, no new user text.
        await c.post(
            f"{proxy_url}/echo/v1/messages",
            json={
                "instructions": "agent",
                "tools": [],
                "input": [
                    {"type": "message", "role": "user", "content": [
                        {"type": "input_text", "text": "kickoff"}
                    ]},
                    {"type": "function_call_output", "call_id": "c1",
                     "output": "result payload"},
                ],
                "client_metadata": {"session_id": "tool-only", "turn_id": "t2"},
            },
        )
        second_out = capsys.readouterr().out
    # Turn 1 has the kickoff text; turn 2 has the tool result.
    assert "kickoff" in first_out
    assert "client tool result:" in second_out
    assert "result payload" in second_out
    # Turn 2 must NOT re-emit the kickoff (it's unchanged from turn 1).
    assert second_out.count("client → agent:") == 0


async def test_client_disconnect_before_write_eof_does_not_clutter_logs(
    running_proxy, capsys, monkeypatch
):
    """Regression: a clean stream where the client closes between the
    last chunk's `response.write` and the post-loop `response.write_eof`
    used to surface as a noisy `ClientConnectionResetError: Cannot write
    to closing transport` traceback. aiohttp raises that error from its
    `_write` because the transport is gone — it's a normal hangup, not a
    bug. The proxy swallows it so the operator's log stays clean. The
    chunked-stream terminator simply doesn't get sent, which is fine:
    the client already disconnected.
    """
    import trace_llm as t
    monkeypatch.setattr(t, "_real_stdout", lambda: sys.stdout)
    # Two chunks; we'll have the fake upstream pause between them so the
    # client can disconnect in the gap.
    chunk_a = b'event: response.output_text.delta\ndata: {"delta":"a"}\n\n'
    chunk_b = b'event: response.completed\ndata: [DONE]\n\n'
    proxy_url, upstream = await running_proxy(
        stream_chunks=[chunk_a, chunk_b],
        detail_stream=_DiscardStream(),
    )

    async with ClientSession() as c:
        async with c.post(
            f"{proxy_url}/echo/v1/chat/completions",
            json={"stream": True, "model": "x"},
        ) as r:
            # Read just the first chunk, then exit the `async with` block
            # so aiohttp closes the client connection before the proxy
            # reaches its post-loop `write_eof`.
            buf = b""
            async for raw in r.content.iter_any():
                buf += raw
                if b'"delta":"a"' in buf:
                    break
            # Falling out of `async with` here closes the connection.
    # Give the proxy a moment to finish its write_eof on the closed socket.
    import asyncio as _asyncio
    await _asyncio.sleep(0.1)
    out = capsys.readouterr().out
    # No abort warning (stream was clean) and no aiohttp error log.
    assert "⚠ abort" not in out
    assert "Error handling request" not in out
    assert "ClientConnectionResetError" not in out
    assert "Cannot write to closing transport" not in out


async def test_split_data_then_new_event_with_marker_aborts(
    running_proxy, capsys, monkeypatch
):
    """Regression: a `response.completed` event whose `data:` JSON is split
    across two TCP reads AND whose continuation chunk starts a new `event:`
    line without a blank-line terminator between them must still abort on
    a marker in the reassembled payload. Before the fix, the new-`event:`
    branch in `_parse_sse_chunk` reset `data_str` to None unconditionally,
    silently dropping the reassembled previous event — the marker in
    `response.completed.response.output[*].content[*].text` slipped past
    the abort scan and reached the client. This combines the split-data
    regression with the marker-detection regression into one end-to-end
    shape."""
    import trace_llm as t
    monkeypatch.setattr(t, "_real_stdout", lambda: sys.stdout)
    marker = t._INLINE_TOOL_CALL_MARKERS[0]
    # A `response.completed` payload with the marker inside the message text.
    # We split mid-`text` value: chunk_a ends right after `"text":"` so
    # neither half is valid JSON on its own, and chunk_b starts the marker
    # bytes immediately — the new `event:` line comes right after the JSON
    # closes (no blank terminator between events).
    payload_prefix = (
        b'{"response":{"id":"r1","output":[{"type":"message",'
        b'"content":[{"type":"output_text","text":"'
    )
    payload_suffix = marker.encode() + b'"}]}]}}'
    chunk_a = b"event: response.completed\ndata: " + payload_prefix
    chunk_b = (
        payload_suffix
        + b"\nevent: response.refusal.delta"
        + b'\ndata: {"delta":"..."}'
        + b"\n\n"
    )
    # Sanity: chunk_a alone has no marker (it ends mid-`text` value, no
    # closing quote yet). chunk_b alone has the full marker signature in
    # its first bytes — that's the load-bearing split.
    assert marker.encode() not in chunk_a
    assert marker.encode() in chunk_b
    proxy_url, upstream = await running_proxy(
        stream_chunks=[chunk_a, chunk_b],
        detail_stream=_DiscardStream(),
    )
    async with ClientSession() as c:
        r = await c.post(
            f"{proxy_url}/echo/v1/chat/completions",
            json={"stream": True, "model": "x"},
        )
    assert r.status == 200
    try:
        await r.read()
    except Exception:
        pass
    out = capsys.readouterr().out
    # The reassembled event was flushed and the recursive marker scan
    # walked into `response.output[*].content[*].text` — abort fires.
    assert "⚠ abort: upstream emitted inline tool-call markup" in out
    assert "event: response.completed" in out
    assert "matched value:" in out
    # And the bad event was the one with the marker, not the trailing
    # `response.refusal.delta` (which has no marker and would otherwise
    # have been emitted to the client).
    assert "response.refusal.delta" not in out.split("⚠ abort")[1]


async def test_upstream_timeout_is_logged_with_traceback(monkeypatch):
    import asyncio

    import trace_llm as t
    from aiohttp import ClientTimeout

    monkeypatch.setattr(t, "_UPSTREAM_TIMEOUT", ClientTimeout(total=0.2))

    class _SlowUpstream:
        def __init__(self):
            self.app = web.Application()
            self.app.router.add_route("*", "/{path:.*}", self._handle)

        async def _handle(self, request):
            await asyncio.sleep(1)
            return web.json_response({"ok": True})

    up = _SlowUpstream()
    up_srv = TestServer(up.app)
    await up_srv.start_server()
    detail = io.StringIO()
    proxy_app = make_app(
        {"echo": f"http://{up_srv.host}:{up_srv.port}"},
        quiet=True,
        detail_stream=detail,
    )
    proxy_srv = TestServer(proxy_app)
    await proxy_srv.start_server()
    try:
        async with ClientSession() as c:
            r = await c.post(
                f"http://{proxy_srv.host}:{proxy_srv.port}/echo/v1/responses",
                json={"stream": True},
            )
            assert r.status == 504
    finally:
        await proxy_srv.close()
        await up_srv.close()

    logged = detail.getvalue()
    assert "⚠ proxy error: TimeoutError" in logged
    assert "Traceback" in logged
