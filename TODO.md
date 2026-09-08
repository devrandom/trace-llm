# TODO

## Proxy

- [x] Delta-trim the detailed log to avoid O(n²) log size across a session.
- [x] Store full input items (not just hashes) in session state; emit backtrack divergence info (index, char delta, old/new snippets) in `__delta__` marker.

## Analyzer

- [ ] Session grouping in `build_evidence()` uses `session_id` alone, but `analyze_log()` groups by `(source.name, session_id)` — multi-log runs can merge unrelated sessions.
- [ ] Evidence privacy: `--repo` mode uses real names/paths by design (explicit opt-in), but evidence written to files should warn about this or offer `--redact`.
- [ ] Cache-break detection for full-body (non-delta-trimmed) turns still uses hash-based `_find_divergence()` — should be migrated to use full item comparison once older logs are phased out.
