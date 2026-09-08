# TODO

## Proxy

- [x] Delta-trim the detailed log to avoid O(n²) log size across a session. `log_request` now writes only new `input[]` items beyond the prior prefix plus a `__delta__` marker (elided count + total), reusing the existing `_compute_delta` and per-session state tracking. Session state is now computed unconditionally when `log_dir` is available (not just when `--quiet` is off). The trajectory analyzer already deduplicates by `call_id` so it handles the trimmed format without changes.
