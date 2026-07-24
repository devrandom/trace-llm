"""Tests for the human-oriented output and session-state helpers."""

from __future__ import annotations

import json
import pytest

from trace_llm import (
    _compute_delta,
    _extract_turn_items,
    _format_human,
    _hash_input_item,
    _parse_sse_chunk,
    _system_signature,
    _trim_to_line,
    session_id_for,
)


# ---------- session_id_for ----------


class TestSessionIdFor:
    def test_reads_from_body_client_metadata(self):
        body = {"client_metadata": {"session_id": "abc", "turn_id": "t1"}}
        assert session_id_for(body, {}) == "abc"

    def test_falls_back_to_x_codex_turn_metadata_header(self):
        body = {}
        headers = {"x-codex-turn-metadata": json.dumps({"session_id": "xyz"})}
        assert session_id_for(body, headers) == "xyz"

    def test_body_wins_over_header(self):
        body = {"client_metadata": {"session_id": "from_body"}}
        headers = {"x-codex-turn-metadata": json.dumps({"session_id": "from_header"})}
        assert session_id_for(body, headers) == "from_body"

    def test_returns_none_when_neither_present(self):
        assert session_id_for({}, {}) is None

    def test_returns_none_on_garbage_header(self):
        assert session_id_for({}, {"x-codex-turn-metadata": "not json"}) is None


# ---------- _compute_delta ----------


def _user_item(text: str, role: str = "user") -> dict:
    return {"type": "message", "role": role, "content": [{"type": "input_text", "text": text}]}


class TestComputeDelta:
    def test_empty_prev_returns_all_new(self):
        items = [_user_item("a"), _user_item("b")]
        delta, backtrack = _compute_delta([], items)
        assert delta == items
        assert backtrack == 0

    def test_clean_extension_returns_only_tail(self):
        prev = [_user_item("a"), _user_item("b")]
        new = [_user_item("a"), _user_item("b"), _user_item("c")]
        delta, backtrack = _compute_delta([_hash_input_item(i) for i in prev], new)
        assert delta == [_user_item("c")]
        assert backtrack == 0

    def test_last_item_rewrite_is_not_a_backtrack(self):
        prev = [_user_item("a"), _user_item("b")]
        new = [_user_item("a"), _user_item("b-edited")]
        delta, backtrack = _compute_delta([_hash_input_item(i) for i in prev], new)
        assert backtrack == 0
        # The new last item is not part of the delta (it replaces the prior last).
        assert delta == []

    def test_earlier_item_rewrite_counts_as_backtrack(self):
        prev = [_user_item("first message"), _user_item("b")]
        new = [_user_item("first message EDITED"), _user_item("b")]
        delta, backtrack = _compute_delta([_hash_input_item(i) for i in prev], new)
        assert backtrack > 0
        assert delta == []

    def test_truncation_counts_as_backtrack(self):
        prev = [_user_item("a"), _user_item("b"), _user_item("c")]
        new = [_user_item("a")]
        delta, backtrack = _compute_delta([_hash_input_item(i) for i in prev], new)
        assert delta == []
        assert backtrack > 0


# ---------- _hash_input_item ----------


class TestHashInputItem:
    def test_same_item_same_hash(self):
        a = _user_item("hello")
        b = _user_item("hello")
        assert _hash_input_item(a) == _hash_input_item(b)

    def test_different_text_different_hash(self):
        a = _user_item("hello")
        b = _user_item("goodbye")
        assert _hash_input_item(a) != _hash_input_item(b)


# ---------- _extract_turn_items ----------


class TestExtractTurnItems:
    def test_string_content(self):
        assert _extract_turn_items({"content": "hi"}) == [("client → agent:", "hi", "bold")]

    def test_list_content_with_input_text(self):
        item = {"content": [{"type": "input_text", "text": "hello"}, {"type": "input_text", "text": "world"}]}
        assert _extract_turn_items(item) == [("client → agent:", "hello\nworld", "bold")]

    def test_non_text_content_ignored(self):
        item = {"content": [{"type": "image", "url": "x"}, {"type": "input_text", "text": "ok"}]}
        assert _extract_turn_items(item) == [("client → agent:", "ok", "bold")]

    def test_non_dict_returns_empty(self):
        assert _extract_turn_items("not a dict") == []

    def test_function_call_output_surfaces_as_tool_result(self):
        item = {"type": "function_call_output", "call_id": "abc", "output": "ls output"}
        assert _extract_turn_items(item) == [("client tool result:", "ls output", "bold_italic")]

    def test_function_call_output_is_trimmed_with_count(self):
        """Big tool results are trimmed at 200 chars via _trim_to_line,
        same as the system prompt and tool-call args, so a `cat` of a
        large file doesn't flood stdout."""
        long_output = "x" * 500
        item = {"type": "function_call_output", "call_id": "abc", "output": long_output}
        result = _extract_turn_items(item)
        assert len(result) == 1
        prefix, display, style = result[0]
        assert style == "bold_italic"
        # The display is trimmed.
        assert len(display) <= 203  # 200 chars + "..."
        assert display.endswith("...")
        # The prefix reports the trim count.
        assert "(trimmed 300 chars)" in prefix

    def test_short_function_call_output_not_trimmed(self):
        item = {"type": "function_call_output", "call_id": "abc", "output": "short"}
        result = _extract_turn_items(item)
        prefix, display, _ = result[0]
        assert prefix == "client tool result:"
        assert display == "short"
        assert "trimmed" not in prefix

    def test_empty_function_call_output_skipped(self):
        item = {"type": "function_call_output", "call_id": "abc", "output": ""}
        assert _extract_turn_items(item) == []

    def test_empty_content_skipped(self):
        assert _extract_turn_items({"content": ""}) == []
        assert _extract_turn_items({"content": []}) == []


# ---------- _trim_to_line ----------


class TestTrimToLine:
    def test_short_text_returns_unchanged(self):
        display, trimmed = _trim_to_line("hello world")
        assert display == "hello world"
        assert trimmed == 0

    def test_long_text_trims_with_count(self):
        long = "x" * 500
        display, trimmed = _trim_to_line(long, max_chars=200)
        assert display.endswith("...")
        assert len(display) <= 203  # 200 + "..."
        assert trimmed == 300

    def test_flattens_whitespace(self):
        text = "  line1\n\nline2\t\tline3   "
        display, trimmed = _trim_to_line(text)
        assert display == "line1 line2 line3"
        assert trimmed == 0

    def test_exact_boundary_no_trim(self):
        text = "x" * 200
        display, trimmed = _trim_to_line(text, max_chars=200)
        assert display == text
        assert trimmed == 0

    def test_one_over_boundary_trims_one(self):
        text = "x" * 201
        display, trimmed = _trim_to_line(text, max_chars=200)
        assert display.startswith("x" * 200)
        assert display.endswith("...")
        assert trimmed == 1


# ---------- _system_signature ----------


class TestSystemSignature:
    def test_non_dict_returns_empty(self):
        assert _system_signature(None) == ""
        assert _system_signature("not a dict") == ""

    def test_empty_body_returns_canonical_empty(self):
        # An empty dict still has a stable signature ({"instructions": "", "tools": []})
        # — this lets the proxy detect whether the system context is actually present.
        sig = _system_signature({})
        assert json.loads(sig) == {"instructions": "", "tools": []}

    def test_same_signature_across_extra_keys(self):
        # Only instructions and tools matter; other top-level keys are ignored.
        a = {"instructions": "x", "tools": [{"name": "a"}], "model": "m1"}
        b = {"instructions": "x", "tools": [{"name": "a"}], "model": "m2"}
        assert _system_signature(a) == _system_signature(b)

    def test_same_instructions_same_signature(self):
        a = {"instructions": "You are a helper.", "tools": []}
        b = {"instructions": "You are a helper.", "tools": [], "model": "x"}
        assert _system_signature(a) == _system_signature(b)

    def test_different_instructions_different_signature(self):
        a = {"instructions": "v1"}
        b = {"instructions": "v2"}
        assert _system_signature(a) != _system_signature(b)

    def test_different_tools_different_signature(self):
        a = {"tools": [{"name": "exec_command"}]}
        b = {"tools": [{"name": "exec_command"}, {"name": "view_image"}]}
        assert _system_signature(a) != _system_signature(b)

    def test_tool_order_does_not_matter(self):
        a = {"tools": [{"name": "a"}, {"name": "b"}]}
        b = {"tools": [{"name": "b"}, {"name": "a"}]}
        assert _system_signature(a) == _system_signature(b)


# ---------- _parse_sse_chunk ----------


class TestParseSseChunk:
    def test_reasoning_delta(self):
        chunk = b"event: response.reasoning_text.delta\ndata: {\"delta\":\"thinking...\"}\n\n"
        events = _parse_sse_chunk(chunk)
        assert events == [("response.reasoning_text.delta", {"delta": "thinking..."})]

    def test_output_text_delta(self):
        chunk = b"event: response.output_text.delta\ndata: {\"delta\":\"Hello\"}\n\n"
        events = _parse_sse_chunk(chunk)
        assert events == [("response.output_text.delta", {"delta": "Hello"})]

    def test_done_sentinel(self):
        chunk = b"event: response.completed\ndata: [DONE]\n\n"
        events = _parse_sse_chunk(chunk)
        assert events == [("response.completed", None)]

    def test_garbage_data_returns_none_for_data(self):
        chunk = b"event: response.output_text.delta\ndata: not-json\n\n"
        events = _parse_sse_chunk(chunk)
        assert events == [("response.output_text.delta", None)]

    def test_incomplete_chunk_returns_empty(self):
        chunk = b"event: response.output_text.delta\n"
        events = _parse_sse_chunk(chunk)
        assert events == []

    def test_multiple_events_in_one_chunk(self):
        chunk = (
            b"event: response.output_text.delta\ndata: {\"delta\":\"a\"}\n\n"
            b"event: response.output_text.delta\ndata: {\"delta\":\"b\"}\n\n"
            b"event: response.completed\ndata: [DONE]\n\n"
        )
        events = _parse_sse_chunk(chunk)
        assert events == [
            ("response.output_text.delta", {"delta": "a"}),
            ("response.output_text.delta", {"delta": "b"}),
            ("response.completed", None),
        ]


# ---------- _format_human ----------


class TestFormatHuman:
    def test_known_styles_wrap_with_ansi(self, monkeypatch):
        # Force TTY=True by stubbing the real stdout's isatty.
        import trace_llm as t
        class _FakeStdout:
            def isatty(self):
                return True
        monkeypatch.setattr(t, "_real_stdout", lambda: _FakeStdout())
        assert _format_human("hi", "bold") == "\033[1mhi\033[0m"
        assert _format_human("hi", "italic") == "\033[3mhi\033[0m"
        assert _format_human("hi", "red") == "\033[31mhi\033[0m"

    def test_normal_returns_plain(self, monkeypatch):
        import trace_llm as t
        class _FakeStdout:
            def isatty(self):
                return True
        monkeypatch.setattr(t, "_real_stdout", lambda: _FakeStdout())
        assert _format_human("hi", "normal") == "hi"

    def test_non_tty_returns_plain_for_all_styles(self, monkeypatch):
        import trace_llm as t
        class _FakeStdout:
            def isatty(self):
                return False
        monkeypatch.setattr(t, "_real_stdout", lambda: _FakeStdout())
        assert _format_human("hi", "bold") == "hi"
        assert _format_human("hi", "italic") == "hi"
        assert _format_human("hi", "red") == "hi"
