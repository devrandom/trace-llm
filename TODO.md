# TODO

## Proxy

- [x] Delta-trim the detailed log to avoid O(n²) log size across a session.

## Analyzer

- [ ] Persist `backtrack_chars` in the `__delta__` marker so the analyzer can detect prefix edits without full bodies.
- [ ] `_compute_delta()` backtrack char-count is dimensionally wrong (compares hash lengths to JSON lengths); fix or simplify to a boolean marker.
- [ ] Cache-break detection is dead for delta-trimmed logs (most turns after the fix). Either log full bodies on detected backtracks, or reconstruct alignment from `__delta__.elided` offsets.
- [ ] `_find_divergence()` should also compare `instructions_hash` and `tools_hash` to detect system-prompt/toolset changes that break caching.
- [ ] Session grouping in `build_evidence()` uses `session_id` alone, but `analyze_log()` groups by `(source.name, session_id)` — multi-log runs can merge unrelated sessions.
- [ ] Evidence privacy: `--repo` mode uses real names/paths by design (explicit opt-in), but evidence written to files should warn about this or offer `--redact`.
