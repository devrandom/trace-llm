# Repository Guidelines

A short contributor guide for the LLM Tracing Proxy — a small aiohttp-based reverse proxy that routes requests to upstream LLM providers and logs full request/response traffic.

## Project Structure & Module Organization

The project is intentionally flat. There is no source tree or package.

- `trace_llm.py` — single-file async proxy (~300 lines). Public surface: `load_providers(path)`, `route(path, providers)`, `make_app(providers, quiet)`, `main()`. Private helpers (`_mask`, `_try_format_json`, `_ts`, `_separator`) handle formatting. `_TeeWriter` mirrors stdout to a per-run log file when `--log-dir` is enabled.
- `tests/` — pytest suite (`test_helpers.py`, `test_routing.py`, `test_proxy.py`).
- `pyproject.toml` — dependency manifest (Python ≥ 3.12, `aiohttp`) plus the `[dependency-groups] dev` group (`pytest`, `pytest-asyncio`) and `[tool.pytest.ini_options]` (`asyncio_mode = "auto"`). Locked in `uv.lock`.
- `.python-version`, `.envrc` — pin Python 3.12 and export any environment-specific tokens your local providers need.
- `providers.toml.example` — committed template for the provider routing table (`[providers]` section). Copy to `providers.toml` (gitignored) on first checkout and edit that local copy.
- `opencode.json` / `opencode.json-sample` — consumer-side provider config showing expected `baseURL` values.
- `log/` — created at runtime; not committed.

## Build, Test, and Development Commands

Run the proxy locally:

```bash
uv run python trace_llm.py             # default: logs to ./log/<UTC-timestamp>.log, stdout + file
uv run python trace_llm.py --port 9090
uv run python trace_llm.py --quiet     # suppress stdout request/response dumps (file still written)
uv run python trace_llm.py --no-log-dir # stdout only, no per-run log file
uv run python trace_llm.py --log-dir /tmp/proxy-logs
uv run python trace_llm.py --providers /path/to/providers.toml
```

Each run creates `log/<UTC-timestamp>.log` (line-buffered) and refreshes the `log/latest.log` symlink to it. `--no-log-dir` keeps stdout-only behavior. There is no build step. `uv` handles dependency resolution from `uv.lock`.

## Architecture

Request flow at runtime:

1. `main()` parses CLI args, calls `load_providers(args.providers)` to read `providers.toml`, then builds the app via `make_app(providers, quiet)`.
2. Every incoming request hits the wildcard route, which calls `handle()`.
3. `handle()` calls `route(request.path, app["providers"])` to match a prefix. First match in dict order wins (pin this in `test_routing.py` when adding providers).
4. Matched requests are forwarded to the upstream base URL; the upstream `Host` header is rewritten and hop-by-hop headers are stripped.
5. Bodies are read in full for non-streaming responses and streamed chunk-by-chunk when the request body has `"stream": true`.

Tests target three layers: pure helpers (`_mask`, `_try_format_json`, `load_providers`), the pure `route()` function, and the live app via `make_app` against a `TestServer` fake upstream.

## Coding Style & Naming Conventions

- Python ≥ 3.12; follow PEP 8 with 4-space indentation.
- Type hints throughout; `from __future__ import annotations` is already imported.
- `snake_case` for functions and variables, `UPPER_SNAKE_CASE` for module-level constants (`SECRET_HEADERS`, `HOP_BY_HOP`). The provider routing table is not a constant — it lives on `app["providers"]` at runtime.
- Private helpers prefixed with `_` (`_mask`, `_ts`, `_try_format_json`).
- Section headers use `# ---...---` comment banners — match this when adding new sections.
- No formatter or linter is configured in the repo; keep diffs minimal and consistent with surrounding code.

## Testing Guidelines

Run the suite from the project root:

```bash
uv run pytest                # full suite
uv run pytest -v             # verbose
uv run pytest tests/test_proxy.py   # end-to-end only
```

pytest-asyncio runs in `auto` mode (configured in `pyproject.toml`), so async test functions and async fixtures need no decorator. Test naming is `test_<unit>_<behavior>` for plain functions, `Test<Class>::test_<behavior>` for class-based groups.

For changes that touch upstream behavior end-to-end, also smoke-test manually with:

```bash
uv run python trace_llm.py            # leave running
curl -s http://localhost:8080/anthropic/v1/messages -H 'x-api-key: ...' -d '{...}'
```

Check `log/latest.log` for formatted request/response JSON, masked secret headers, and chunk-by-chunk streaming output.

## Commit & Pull Request Guidelines

Commit subjects in the existing history are short, imperative, and may bundle related changes with semicolons (e.g. `Add README; switch to pure Python aiohttp proxy instead of mitmproxy`). Follow that style.

For pull requests: describe the provider or behavior change, list affected files, and include a snippet of the resulting `log/` output when request/response handling changes.

## Security & Configuration Tips

- Add new providers by editing your local `providers.toml` under `[providers]` (copy from `providers.toml.example` on first checkout) — never hardcode credentials in `trace_llm.py`.
- Add any header carrying secrets to `SECRET_HEADERS` so `_mask` redacts them in stdout.
- New hop-by-hop or routing-affecting headers belong in `HOP_BY_HOP`.
- The proxy forwards the upstream `Host` header; do not log raw `Authorization` values.

## Agent-Specific Instructions

When working in this repo, prefer the Serena MCP tools for code exploration and editing over whole-file reads and free-form patches:

- `mcp__serena__get_symbols_overview` and `find_symbol` to locate definitions (`load_providers`, `route`, `make_app`, `handle`, `main` are the public surface of `trace_llm.py`).
- `find_referencing_symbols` before renaming or deleting — it surfaces every call site atomically.
- `replace_symbol_body`, `rename_symbol`, `safe_delete_symbol`, `insert_before_symbol`, `insert_after_symbol` for structure-aware edits.
- `search_for_pattern` when the symbol name is unknown.
- `replace_in_files` (with `dry_run=True` first) for cross-file renames or import swaps.

Read a symbol's body only when the edit requires it. After a Serena edit tool returns success, trust it — do not re-read the file to confirm the change propagated.
