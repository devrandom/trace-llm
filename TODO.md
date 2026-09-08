# TODO

## Proxy

- [ ] Delta-trim the detailed log to avoid O(n²) log size across a session. Currently `log_request` writes the full request body (entire `input[]` history) on every request. Should write only new `input[]` items beyond the prior prefix plus an elision marker (count + hash), reusing the existing `_compute_delta` and per-session state tracking. The trajectory analyzer must be updated to handle the trimmed format.
