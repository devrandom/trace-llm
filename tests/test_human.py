"""Tests for the human-oriented output and session-state helpers."""

from __future__ import annotations

import json
import pytest

from trace_llm import (
    _compute_delta,
    _extract_turn_items,
    _format_human,
    _hash_input_item,
    _INLINE_TOOL_CALL_MARKERS,
    _parse_sse_chunk,
    _state_id_for,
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


class TestStateIdFor:
    def test_scopes_state_by_context_window(self):
        headers = {
            "x-codex-turn-metadata": json.dumps({
                "session_id": "abc",
                "context_window_id": "ctx1",
            })
        }
        assert _state_id_for({}, headers) == "abc.ctx1"

    def test_same_session_different_contexts_get_different_keys(self):
        headers = {
            "x-codex-turn-metadata": json.dumps({
                "session_id": "abc",
                "context_window_id": "ctx1",
            })
        }
        preapproval_headers = {
            "x-codex-turn-metadata": json.dumps({
                "session_id": "abc",
                "context_window_id": "ctx2",
            })
        }
        assert _state_id_for({}, headers) != _state_id_for({}, preapproval_headers)

    def test_falls_back_to_session_id_without_context_window(self):
        body = {"client_metadata": {"session_id": "abc"}}
        assert _state_id_for(body, {}) == "abc"

    def test_returns_none_without_session_id(self):
        headers = {"x-codex-turn-metadata": json.dumps({"context_window_id": "ctx1"})}
        assert _state_id_for({}, headers) is None


# ---------- _compute_delta ----------


def _user_item(text: str, role: str = "user") -> dict:
    return {"type": "message", "role": role, "content": [{"type": "input_text", "text": text}]}


class TestComputeDelta:
    def test_empty_prev_returns_all_new(self):
        items = [_user_item("a"), _user_item("b")]
        delta, backtrack_index, backtrack_chars = _compute_delta([], items)
        assert delta == items
        assert backtrack_index == -1
        assert backtrack_chars == 0

    def test_clean_extension_returns_only_tail(self):
        prev = [_user_item("a"), _user_item("b")]
        new = [_user_item("a"), _user_item("b"), _user_item("c")]
        delta, backtrack_index, backtrack_chars = _compute_delta(prev, new)
        assert delta == [_user_item("c")]
        assert backtrack_index == -1
        assert backtrack_chars == 0

    def test_last_item_rewrite_diverges_for_cache(self):
        prev = [_user_item("a"), _user_item("b")]
        new = [_user_item("a"), _user_item("b-edited")]
        delta, backtrack_index, backtrack_chars = _compute_delta(prev, new)
        # A last-item rewrite IS a divergence for cache purposes — the prefix
        # changed. But the new item is part of the delta for logging.
        assert backtrack_index == 1
        assert backtrack_chars > 0
        assert delta == [_user_item("b-edited")]

    def test_earlier_item_rewrite_counts_as_backtrack(self):
        prev = [_user_item("first message"), _user_item("b")]
        new = [_user_item("first message EDITED"), _user_item("b")]
        delta, backtrack_index, backtrack_chars = _compute_delta(prev, new)
        assert backtrack_index == 0
        assert backtrack_chars > 0
        # delta includes items from the divergence point onward.
        assert delta == [_user_item("b")]

    def test_truncation_counts_as_backtrack(self):
        prev = [_user_item("a"), _user_item("b"), _user_item("c")]
        new = [_user_item("a")]
        delta, backtrack_index, backtrack_chars = _compute_delta(prev, new)
        assert delta == []
        assert backtrack_index == 1
        assert backtrack_chars > 0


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
        events, state = _parse_sse_chunk(chunk)
        assert events == [("response.reasoning_text.delta", {"delta": "thinking..."})]
        assert state.event_type is None and state.data_str is None

    def test_output_text_delta(self):
        chunk = b"event: response.output_text.delta\ndata: {\"delta\":\"Hello\"}\n\n"
        events, state = _parse_sse_chunk(chunk)
        assert events == [("response.output_text.delta", {"delta": "Hello"})]
        assert state.event_type is None and state.data_str is None

    def test_done_sentinel(self):
        chunk = b"event: response.completed\ndata: [DONE]\n\n"
        events, state = _parse_sse_chunk(chunk)
        assert events == [("response.completed", None)]
        assert state.event_type is None and state.data_str is None

    def test_garbage_data_returns_none_for_data(self):
        chunk = b"event: response.output_text.delta\ndata: not-json\n\n"
        events, _ = _parse_sse_chunk(chunk)
        assert events == [("response.output_text.delta", None)]

    def test_incomplete_chunk_buffers_state_for_next_call(self):
        chunk = b"event: response.output_text.delta\n"
        events, state = _parse_sse_chunk(chunk)
        assert events == []
        assert state.event_type == "response.output_text.delta"
        assert state.data_str is None

    def test_multiple_events_in_one_chunk(self):
        chunk = (
            b"event: response.output_text.delta\ndata: {\"delta\":\"a\"}\n\n"
            b"event: response.output_text.delta\ndata: {\"delta\":\"b\"}\n\n"
            b"event: response.completed\ndata: [DONE]\n\n"
        )
        events, state = _parse_sse_chunk(chunk)
        assert events == [
            ("response.output_text.delta", {"delta": "a"}),
            ("response.output_text.delta", {"delta": "b"}),
            ("response.completed", None),
        ]
        assert state.event_type is None and state.data_str is None

    def test_data_line_split_across_two_chunks_reassembles(self):
        """The bug: a `data:` line that spans two TCP reads must reassemble
        into one event so the abort check sees the parsed payload. The first
        chunk yields no events but buffers state; the second chunk picks up
        the continuation line and parses the now-complete JSON."""
        chunk_a = b'event: response.completed\ndata: {"response":{"id":"r1","o'
        events_a, state_a = _parse_sse_chunk(chunk_a)
        assert events_a == []
        assert state_a.event_type == "response.completed"
        assert state_a.data_str == '{"response":{"id":"r1","o'

        chunk_b = b'utput":[]}}\n\n'
        events_b, state_b = _parse_sse_chunk(chunk_b, state_a)
        assert events_b == [
            ("response.completed", {"response": {"id": "r1", "output": []}}),
        ]
        assert state_b.event_type is None and state_b.data_str is None

    def test_partial_json_across_chunks_does_not_emit_until_complete(self):
        """If the JSON itself spans the boundary (incomplete in the first
        chunk), we don't prematurely emit `(event_type, None)` — we wait for
        the next chunk to fill in the closing brace."""
        chunk_a = b'event: x\ndata: {"a":1,"b":'
        events_a, state_a = _parse_sse_chunk(chunk_a)
        assert events_a == []
        assert state_a.data_str == '{"a":1,"b":'

        chunk_b = b'2}\n\n'
        events_b, _ = _parse_sse_chunk(chunk_b, state_a)
        assert events_b == [("x", {"a": 1, "b": 2})]

    def test_marker_bytes_split_across_two_chunks_reassembles(self):
        """The marker can land right at the chunk boundary too — neither
        chunk alone contains the full 24-byte signature, so a stateless
        scan of each chunk's `data_str` would miss it. The continuation
        concatenation puts both halves back into one `data_str` before
        the JSON terminator arrives, so the marker scan on the parsed
        event fires."""
        marker = _INLINE_TOOL_CALL_MARKERS[0]
        marker_bytes = marker.encode()
        # Split the marker at byte 10 (the `m` of `minimax`).
        marker_first_half = marker_bytes[:10]
        marker_second_half = marker_bytes[10:]
        assert len(marker_first_half) == 10
        assert len(marker_second_half) == len(marker_bytes) - 10
        prefix = b'{"r":{"text":"'
        suffix = b'"}}'
        chunk_a = (
            b"event: response.completed\ndata: " + prefix + marker_first_half
        )
        chunk_b = marker_second_half + suffix + b"\n\n"
        events_a, state_a = _parse_sse_chunk(chunk_a)
        assert events_a == []
        assert state_a.data_str == (prefix + marker_first_half).decode()
        # Neither half contains the full marker on its own.
        assert marker not in state_a.data_str
        assert marker not in chunk_b.decode()

        events_b, _ = _parse_sse_chunk(chunk_b, state_a)
        assert len(events_b) == 1
        et, payload = events_b[0]
        assert et == "response.completed"
        # The marker lands inside the `text` string value, so the
        # parsed payload has the marker as the value of `text` — the
        # surrounding JSON structure is gone, just the inner string.
        assert payload == {"r": {"text": marker}}

    def test_new_event_line_emits_buffered_payload_first(self):
        """Regression: a `data:` line split across chunks whose continuation
        chunk starts a new `event:` line WITHOUT a blank-line terminator
        separating the two events must still emit the reassembled previous
        event. Before the fix, the new-`event:` branch reset `data_str` to
        None unconditionally and the previous event was silently dropped —
        losing the human-stream emission AND, more importantly, the marker
        scan on a payload like `response.completed.response.output[*].
        content[*].text` that carries the marker. With the fix, the
        buffered payload is flushed as a complete event before state resets.
        """
        chunk_a = b'event: response.completed\ndata: {"response":{"id":"r1","o'
        events_a, state_a = _parse_sse_chunk(chunk_a)
        assert events_a == []
        assert state_a.event_type == "response.completed"
        assert state_a.data_str == '{"response":{"id":"r1","o'

        # Continuation completes the JSON, then a new event starts without
        # a blank-line terminator between them.
        chunk_b = (
            b'utput":[]}}'
            b'\nevent: response.refusal.delta'
            b'\ndata: {"delta":"..."}'
            b'\n\n'
        )
        events_b, state_b = _parse_sse_chunk(chunk_b, state_a)
        assert events_b == [
            ("response.completed", {"response": {"id": "r1", "output": []}}),
            ("response.refusal.delta", {"delta": "..."}),
        ]
        assert state_b.event_type is None and state_b.data_str is None

    def test_new_event_line_without_buffered_payload_emits_normal_complete_event(self):
        """Sanity: an `event:` line with no buffered `data:` line followed
        by a blank-line terminator emits the event as `(event_type, None)`
        via the normal terminator branch (not the new-`event:` flush path,
        which only fires when there IS a buffered payload to flush first).
        """
        chunk = b"event: response.output_text.delta\n\n"
        events, state = _parse_sse_chunk(chunk)
        assert events == [("response.output_text.delta", None)]
        assert state.event_type is None and state.data_str is None

    def test_buffered_data_with_no_event_type_defaults_to_message(self):
        """If the previous `data:` line was buffered without an `event:`
        line preceding it (rare but possible), flushing on the new
        `event:` line uses the SSE-spec default `message` event type."""
        chunk_a = b'data: {"a": 1}'
        events_a, state_a = _parse_sse_chunk(chunk_a)
        assert events_a == []
        assert state_a.event_type is None
        assert state_a.data_str == '{"a": 1}'

        chunk_b = b'\nevent: response.output_text.delta\ndata: {"delta":"x"}\n\n'
        events_b, _ = _parse_sse_chunk(chunk_b, state_a)
        assert events_b == [
            ("message", {"a": 1}),
            ("response.output_text.delta", {"delta": "x"}),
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
