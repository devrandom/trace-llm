"""Tests for the pure route() function."""

from __future__ import annotations

from trace_llm import route


PROVIDERS = {
    "anthropic": "https://api.anthropic.com",
    "opencode": "https://opencode.ai",
    "local": "http://localhost:9999",
    "internal": "https://internal.example.com/api",
}


class TestRoute:
    def test_exact_match_no_remainder(self):
        assert route("/anthropic", PROVIDERS) == (
            "anthropic",
            "https://api.anthropic.com",
            "",
        )

    def test_prefix_match_with_remainder(self):
        assert route("/anthropic/v1/messages", PROVIDERS) == (
            "anthropic",
            "https://api.anthropic.com",
            "/v1/messages",
        )

    def test_leading_slash_stripped(self):
        # both /foo and foo should match the same provider
        assert route("/local/v1/chat/completions", PROVIDERS) == route(
            "local/v1/chat/completions", PROVIDERS
        )

    def test_multiple_leading_slashes_stripped(self):
        # path.lstrip("/") handles this — document the behavior
        assert route("///opencode/zen/v1/messages", PROVIDERS) == (
            "opencode",
            "https://opencode.ai",
            "/zen/v1/messages",
        )

    def test_unknown_prefix_returns_none(self):
        assert route("/unknown/v1/messages", PROVIDERS) is None

    def test_empty_path_returns_none(self):
        assert route("/", PROVIDERS) is None
        assert route("", PROVIDERS) is None

    def test_dict_iteration_order_wins(self):
        # route() picks the first prefix that matches in dict iteration order.
        # Prefix length does not matter — only insertion order does.
        providers_a = {"internal": "http://main", "internalbeta": "http://beta"}
        providers_b = {"internalbeta": "http://beta", "internal": "http://main"}
        # /internalbeta/... matches internalbeta via startswith in both orders.
        # The difference: with providers_b, internalbeta is checked first.
        assert route("/internalbeta/v1/messages", providers_a) == (
            "internalbeta", "http://beta", "/v1/messages",
        )
        assert route("/internalbeta/v1/messages", providers_b) == (
            "internalbeta", "http://beta", "/v1/messages",
        )
        # /internal/... only matches the `internal` prefix (internalbeta is not a sibling).
        # In providers_a, internal is checked first and matches.
        assert route("/internal/v1/messages", providers_a) == (
            "internal", "http://main", "/v1/messages",
        )
        # In providers_b, internalbeta is checked first but does NOT match
        # "/internal/v1/messages" (no startswith), so internal wins anyway.
        assert route("/internal/v1/messages", providers_b) == (
            "internal", "http://main", "/v1/messages",
        )

    def test_exact_prefix_does_not_swallow_partial_overlap(self):
        # "/anthropicextra" must NOT match "anthropic" — it lacks the trailing "/".
        assert route("/anthropicextra", PROVIDERS) is None
