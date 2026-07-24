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
import json
import sys
import time
import tomllib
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

# ---------------------------------------------------------------------------
# Logging helpers
# ---------------------------------------------------------------------------

def _separator(label: str, char: str = "\u2500", width: int = 80) -> str:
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


def log_request(provider: str, method: str, url: str, headers: dict, body: bytes | None) -> None:
    print(f"\n{_separator(f'REQUEST  [{provider}] {_ts()}')}")
    print(f"{method} {url}")
    for h in ("content-type", "x-api-key", "anthropic-version", "authorization"):
        val = headers.get(h)
        if val:
            print(f"  {h}: {_mask(val) if h in SECRET_HEADERS else val}")
    if body:
        print(f"\n{_try_format_json(body)}")
    sys.stdout.flush()


def log_response(provider: str, status: int, headers: dict, body: bytes | None, elapsed_ms: float) -> None:
    print(f"\n{_separator(f'RESPONSE {status} [{provider}] {_ts()} ({elapsed_ms:.0f}ms)')}")
    for h in ("content-type", "x-request-id", "request-id"):
        val = headers.get(h)
        if val:
            print(f"  {h}: {val}")
    if body:
        print(f"\n{_try_format_json(body)}")
    sys.stdout.flush()


# ---------------------------------------------------------------------------
# Request handler
# ---------------------------------------------------------------------------

async def handle(request: web.Request) -> web.Response | web.StreamResponse:
    session: ClientSession = request.app["session"]
    quiet: bool = request.app["quiet"]
    providers: dict[str, str] = request.app["providers"]

    matched = route(request.path, providers)
    if matched is None:
        return web.json_response(
            {"error": "Unknown provider prefix", "path": request.path},
            status=404,
        )

    provider, upstream, remainder = matched
    upstream_url = f"{upstream}{remainder}"

    # Forward headers, skip hop-by-hop
    fwd_headers = {
        k: v for k, v in request.headers.items()
        if k.lower() not in HOP_BY_HOP and k.lower() != "host"
    }
    fwd_headers["Host"] = upstream.split("://", 1)[1].split("/")[0]

    req_body = await request.read()

    if not quiet:
        log_request(provider, request.method, upstream_url, dict(request.headers), req_body)

    t0 = time.monotonic()

    # Check if this is a streaming request
    is_stream = False
    if req_body:
        try:
            parsed = json.loads(req_body)
            is_stream = parsed.get("stream", False)
        except (json.JSONDecodeError, UnicodeDecodeError):
            pass

    timeout = ClientTimeout(total=300, sock_read=300)

    if is_stream:
        # Stream response back to client while capturing for logging
        async with session.request(
            request.method, upstream_url,
            headers=fwd_headers, data=req_body,
            timeout=timeout,
        ) as upstream_resp:
            elapsed_ms = (time.monotonic() - t0) * 1000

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
            async for chunk in upstream_resp.content.iter_any():
                chunks.append(chunk)
                await response.write(chunk)

            await response.write_eof()

            if not quiet:
                full_body = b"".join(chunks)
                elapsed_ms = (time.monotonic() - t0) * 1000
                log_response(provider, upstream_resp.status, dict(upstream_resp.headers), full_body, elapsed_ms)

            return response
    else:
        # Non-streaming: read full response then forward
        async with session.request(
            request.method, upstream_url,
            headers=fwd_headers, data=req_body,
            timeout=timeout,
        ) as upstream_resp:
            resp_body = await upstream_resp.read()
            elapsed_ms = (time.monotonic() - t0) * 1000

            if not quiet:
                log_response(provider, upstream_resp.status, dict(upstream_resp.headers), resp_body, elapsed_ms)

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


def make_app(providers: dict[str, str], quiet: bool) -> web.Application:
    """Build the aiohttp Application. Used by main() and by tests."""
    app = web.Application()
    app["providers"] = providers
    app["quiet"] = quiet
    app.on_startup.append(on_startup)
    app.on_cleanup.append(on_cleanup)
    app.router.add_route("*", "/{path_info:.*}", handle)
    return app


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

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
        timestamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H%M%S")
        log_path = log_dir / f"{timestamp}.log"
        log_file = open(log_path, "w", buffering=1)
        latest = log_dir / "latest.log"
        if latest.is_symlink() or latest.exists():
            latest.unlink()
        latest.symlink_to(log_path.name)
        sys.stdout = _TeeWriter(original_stdout, log_file)
        sys.stderr = _TeeWriter(original_stderr, log_file)
        print(f"Logging to: {log_path}")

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

        app = make_app(providers, args.quiet)
        web.run_app(app, host="127.0.0.1", port=args.port, print=None)
    finally:
        sys.stdout = original_stdout
        sys.stderr = original_stderr
        if log_file:
            log_file.close()


if __name__ == "__main__":
    main()
