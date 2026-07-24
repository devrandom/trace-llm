"""End-to-end tests: the real proxy + a fake upstream server."""

from __future__ import annotations

import json
import sys
from typing import AsyncIterator, Callable

import pytest
from aiohttp import ClientSession, web
from aiohttp.test_utils import TestServer

from trace_llm import make_app


# ---------- Fake upstream ----------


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
async def running_proxy() -> AsyncIterator[Callable[..., tuple[str, FakeUpstream]]]:
    """Factory that starts a (proxy, upstream) pair and tears both down at the end."""
    started: list[tuple[TestServer, TestServer]] = []

    async def _start(stream_chunks: list[bytes] | None = None) -> tuple[str, FakeUpstream]:
        upstream = FakeUpstream(stream_chunks=stream_chunks)
        up_srv = TestServer(upstream.app)
        await up_srv.start_server()
        proxy_app = make_app(
            {"echo": f"http://{up_srv.host}:{up_srv.port}"}, quiet=False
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
