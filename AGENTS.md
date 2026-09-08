# Repository Guidelines

A short contributor guide for the LLM Tracing Proxy — a small aiohttp-based reverse proxy that routes requests to upstream LLM providers and logs full request/response traffic.

## Trace Privacy Boundary

Do not add information from another repository into this repository. Captured
trajectories may reference many local projects; analyzer code and committed
reports must redact repository names, paths, commands, prompts, session IDs,
and other identifying content before storing or displaying them in this repo.
Use stable anonymous labels or hashes when aggregate analysis needs to correlate
findings. Keep external details only as short-lived, non-committed artifacts if
absolutely necessary.

## Project Structure & Module Organization

The project is intentionally flat. There is no source tree or package.

- `trace_llm.py` — single-file async proxy (~1010 lines). Public surface: `load_providers(path)`, `route(path, providers)`, `make_app(providers, quiet, detail_stream=None, log_dir=None)`, `main()`, `session_id_for(body, headers)`. Private helpers (`_mask`, `_try_format_json`, `_ts`, `_separator`) format the detailed JSON log; `_format_human`, `_log_human`, `_compute_delta`, `_parse_sse_chunk` drive the human-oriented stdout output. `_TeeWriter` mirrors stdout to a per-run log file when `--log-dir` is enabled. `_log_abort_warning` writes to human stdout (red block) AND mirrors the same lines into the detail log under a `-- ABORT ---` banner, so `grep "⚠ abort:" log/*.log` surfaces past aborts after the proxy exits.
- `analyze_trajectories.py` — stdlib-only CLI that streams detailed logs and emits anonymized aggregate trajectory reports. Do not add report modes that persist raw prompts, commands, paths, repository names, or session IDs from captured work.
- `docs/design/trajectory-analysis.md` — design notes for the trajectory analyzer.
- `docs/design/trajectory-analysis-pipeline.md` — design for the Python + LLM trajectory analysis pipeline (`--repo`, `--evidence`, `--report`).
- `tests/` — pytest suite (`test_helpers.py`, `test_routing.py`, `test_proxy.py`, `test_human.py`).
- `pyproject.toml` — dependency manifest (Python ≥ 3.12, `aiohttp`) plus the `[dependency-groups] dev` group (`pytest`, `pytest-asyncio`) and `[tool.pytest.ini_options]` (`asyncio_mode = "auto"`). Locked in `uv.lock`.
- `.python-version`, `.envrc` — pin Python 3.12 and export any environment-specific tokens your local providers need.
- `providers.toml.example` — committed template for the provider routing table (`[providers]` section). Copy to `providers.toml` (gitignored) on first checkout and edit that local copy.
- `opencode.json` / `opencode.json-sample` — consumer-side provider config showing expected `baseURL` values.
- `log/` — created at runtime; not committed. Holds per-run JSON traces (`<UTC-timestamp>.log` + `latest.log` symlink) and per-session delta state (`sessions/<state-id>.json`).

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

1. `main()` parses CLI args, calls `load_providers(args.providers)` to read `providers.toml`, opens a per-run log file (or skips it with `--no-log-dir`), then builds the app via `make_app(providers, quiet, detail_stream=log_file, log_dir=log_dir)`.
2. Every incoming request hits the wildcard route, which calls `handle()`.
3. `handle()` calls `route(request.path, app["providers"])` to match a prefix. First match in dict order wins (pin this in `test_routing.py` when adding providers).
4. Matched requests are forwarded to the upstream base URL; the upstream `Host` header is rewritten and hop-by-hop headers are stripped.
5. Bodies are read in full for non-streaming responses and streamed chunk-by-chunk when the request body has `"stream": true`.

Two parallel output channels:

- **Detailed JSON log** (per-run file) — every request and response is written in full via `log_request`/`log_response`, with secrets masked via `_mask`. Goes to the run's log file when `--log-dir` is enabled, else to stdout.
- **Human-oriented stdout** (when not `--quiet`) — delta-trimmed and ANSI-formatted. See "Human-oriented output" below.

Tests target three layers: pure helpers (`_mask`, `_try_format_json`, `load_providers`), the pure `route()` function, the live app via `make_app` against a `TestServer` fake upstream, and the human-output helpers (`session_id_for`, `_compute_delta`, `_parse_sse_chunk`, `_format_human`).

## Human-oriented output

Stdout gets a separate, human-readable stream alongside the detailed log file. ANSI codes are applied only when stdout is a TTY (so the log file stays clean of escape sequences).

- **Session ID** is read from `request_body["client_metadata"]["session_id"]` (Codex envelope field), with a fallback to parsing the `x-codex-turn-metadata` header. See `session_id_for()` and `log/` for samples.
- **Per-session state** lives in `log/sessions/<state-id>.json`, where the state ID is the session ID plus the Codex context window ID when available (to avoid false backtracks across contexts in one session) — `input_hashes` (list of per-item SHA-256 hashes of the last seen `input[]`) plus `system_signature` (canonical JSON of `instructions` + sorted `tools`). Survives proxy restarts. Writes are atomic (tmp + replace) and best-effort (errors swallowed).
- **Delta trimming**: `_compute_delta(prev_hashes, new_items)` returns the new tail items beyond the prior prefix. If an earlier (non-last) item hash diverges, the char delta is summed and emitted as a backtrack warning.
- **Backtrack warning**: a red standalone line like `⚠ backtrack: 86 chars changed in earlier context` when the client edits buried context instead of just appending a new turn.
- **Turn surfacing**: every new input item in a turn is emitted on stdout, in chronological order, not just the last one. `_extract_turn_items(item)` returns a list of `(prefix, text, style)` triples — user text messages yield `("client → agent:", text, "bold")` and tool results (`function_call_output` items) yield `("client tool result:", output, "bold_italic")` so they're visually distinct from user text. A turn that's purely tool-result returns (no new user text) still produces output. Items that aren't recognized (non-dict, empty content, empty output, etc.) are silently skipped.
- **System context**: `instructions` and `tools` live at the top level of the Responses request body, never in `input`. When their signature changes (or on the first turn of a session), the proxy emits italic lines: `system: (trimmed N chars)\n<flattened prompt>` (trimmed via `_trim_to_line`) and `tools: (N tools)\nname1, name2, ...` (never trimmed — small, rare, useful for debugging).
- **Streaming SSE**: during a streamed response, each chunk is parsed via `_parse_sse_chunk`, which threads an `_SseParserState` across calls so a `data:` line split across two TCP reads reassembles into one event (the next chunk's first line is treated as a continuation if it doesn't start with `event:` or `data:`). A buffered event is flushed in three places: (1) the blank-line terminator arriving mid-chunk, (2) a new `event:` line arriving before the previous event's terminator (the upstream skipped the blank line and went straight to the next event) — the buffered payload is emitted as a complete event first via `_finalize_sse_payload`, then state resets, (3) the end-of-stream flush after `iter_any()` returns, which also scans the raw `data_str` for markers so a truly truncated final event whose JSON never completes can't slip through. `response.reasoning_text.delta` is emitted in italics; `response.output_text.delta` is emitted as normal text; `response.function_call_arguments.done` is emitted as `tool call (NAME):\n{ARGS}` in italics (trimmed via `_trim_to_line`, with parallel calls tracked by `item_id`). Sections are joined by exactly one newline (no blank lines). Pending events default their event type to `message` per the SSE spec when no `event:` line was seen.
- **Inline-tool-call abort**: before any chunk is forwarded to the client, every event's payload is scanned via `_data_contains_inline_tool_call` for the markers `_INLINE_TOOL_CALL_MARKERS` (a tuple of substring signatures — e.g. `]<]>minimax[>[<tool_call>` — defined as a 1-tuple, never a bare string, so the iteration matches the full signature and not individual characters). The check is a recursive string walk, so it covers both flat fields (`delta` / `text` on streaming text events) and nested text inside `response.completed.response.output[*].content[*].text`. A hit means the model leaked its raw function-call template into a text payload and vLLM didn't parse it. The check also runs on the FULL JSON body of non-streaming responses. On hit in a streaming response: close the upstream, emit a multi-line red block on stdout AND mirror the same lines into the detail log under a `-- ABORT  <ts> ---` separator (via `_log_abort_warning` — `⚠ abort: ...`, then `event: <type>`, `marker: <repr>`, `matched value: <text>` so the operator can tell deterministic leaks from flaky ones; the detail-log copy is what survives past process exit, so `grep "⚠ abort:" log/*.log` finds past aborts), raise `ConnectionResetError` after `response.prepare()` so aiohttp tears down the client transport — client sees a truncated 200 and retries. On hit in a non-streaming response: log the same red block (event: `response.body`), raise `ConnectionResetError` BEFORE constructing `web.Response` — aiohttp returns 500, client retries. Safe events preceding a bad event in the same streaming chunk still surface on the human stdout; chunks after the hit are still collected into `chunks` so the detailed log captures what the upstream kept emitting, but they are not forwarded and not human-emitted. If the client disconnects mid-stream (`ConnectionResetError` / `asyncio.CancelledError` from `response.write`), the upstream is closed and the loop exits without the abort warning — that's a normal hangup, not a bad model.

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

Commit subjects in the existing history are short, imperative, and may bundle related changes with semicolons (e.g. `Add README; switch to pure Python aiohttp proxy`). Follow that style.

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

**Do not install packages, run `pip install` / `uv add` / system-level package managers, or modify the dev environment without consulting the user first.** The repo pins its toolchain in `uv.lock` and the dev dependency group in `pyproject.toml`; if something seems missing locally, surface the gap and ask before touching it.
