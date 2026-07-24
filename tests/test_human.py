"""Tests for the human-oriented output and session-state helpers."""

from __future__ import annotations

import json
import pytest

from trace_llm import (
    _compute_delta,
    _extract_user_text,
    _format_human,
    _hash_input_item,
    _parse_sse_chunk,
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


# ---------- _extract_user_text ----------


class TestExtractUserText:
    def test_string_content(self):
        assert _extract_user_text({"content": "hi"}) == "hi"

    def test_list_content_with_input_text(self):
        item = {"content": [{"type": "input_text", "text": "hello"}, {"type": "input_text", "text": "world"}]}
        assert _extract_user_text(item) == "hello\nworld"

    def test_non_text_content_ignored(self):
        item = {"content": [{"type": "image", "url": "x"}, {"type": "input_text", "text": "ok"}]}
        assert _extract_user_text(item) == "ok"

    def test_non_dict_returns_empty(self):
        assert _extract_user_text("not a dict") == ""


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
