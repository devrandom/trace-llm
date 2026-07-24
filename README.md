# LLM Tracing Proxy

A multi-provider aiohttp reverse proxy for tracing LLM requests with path-based routing and logging.

## Quickstart

```bash
uv sync                                              # install runtime + dev deps from uv.lock
cp providers.toml.example providers.toml             # one-time, then edit your local copy
uv run python trace_llm.py                           # start the proxy on :8080
uv run pytest                                        # run the test suite
```

## Features

- **Multi-provider routing**: Routes requests to Anthropic, OpenCode Zen, or local llama.cpp
- **Path-based routing**: Different endpoints for each provider
- **Logging**: stdout and file logging with timestamps
- **Web UI**: Built-in web interface for viewing traces

## Usage

```bash
./run-proxy.sh
```

Logs are stored in `log/` directory with timestamps.

## Providers

- `localhost:8080/anthropic/*` → Anthropic API
- `localhost:8080/opencode/*` → OpenCode Zen API  
- `localhost:8080/local/*` → Local llama.cpp (MiniMax M2.5)

## Requirements

- Python 3.12+
- aiohttp
