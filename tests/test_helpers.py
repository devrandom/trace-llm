"""Tests for pure helpers in trace-llm.py."""

from __future__ import annotations

import argparse
import json

import pytest

from trace_llm import _mask, _try_format_json, _parse_size, _RotatingLog, load_providers, _strip_response_echo


class TestMask:
    def test_long_value_shows_first_and_last(self):
        # "sk-1234567890abcdef" -> "sk-12345" + "..." + "cdef"
        assert _mask("sk-1234567890abcdef") == "sk-12345...cdef"

    def test_short_value_returned_unchanged(self):
        assert _mask("short") == "short"

    def test_exactly_sixteen_returned_unchanged(self):
        # 16 chars is the boundary; should not be masked
        v = "x" * 16
        assert _mask(v) == v

    def test_seventeen_chars_triggers_mask(self):
        v = "x" * 17
        result = _mask(v)
        assert "..." in result
        assert result.startswith("x" * 8)
        assert result.endswith("x" * 4)

    def test_empty_string(self):
        assert _mask("") == ""


class TestTryFormatJson:
    def test_valid_json_bytes_are_indented(self):
        out = _try_format_json(b'{"a":1,"b":2}')
        assert "\n" in out
        assert '"a": 1' in out

    def test_invalid_bytes_fall_back_to_utf8_replace(self):
        out = _try_format_json(b"\xff\xfe not json")
        # Should not raise; replacement char present
        assert "\ufffd" in out

    def test_empty_bytes(self):
        out = _try_format_json(b"")
        assert out == ""


class TestStripResponseEcho:
    def _sse_body(self, instructions: str, tools: list | None = None) -> bytes:
        payload = {
            "response": {
                "id": "resp_test123",
                "instructions": instructions,
                "tools": tools or [],
                "status": "completed",
                "output": [{"type": "message", "content": [{"text": "hello"}]}],
            },
            "type": "response.completed",
        }
        return f"event: response.completed\ndata: {json.dumps(payload)}\n\n".encode()

    def test_sse_instructions_stripped(self):
        body = self._sse_body("You are a coding agent. " * 100)
        result = _strip_response_echo(body).decode()
        assert "You are a coding agent" not in result
        assert "<echoed," in result
        assert "hello" in result  # output preserved

    def test_sse_without_instructions_unchanged(self):
        payload = {"response": {"id": "r", "output": []}, "type": "response.created"}
        body = f"data: {json.dumps(payload)}\n\n".encode()
        assert _strip_response_echo(body) == body

    def test_non_streaming_json_stripped(self):
        body = json.dumps({
            "id": "resp_test",
            "instructions": "You are a coding agent.",
            "tools": [{"name": "x"}],
            "output": [],
        }).encode()
        parsed = json.loads(_strip_response_echo(body))
        assert "<echoed from request" in parsed["instructions"]
        assert "<echoed" in parsed["tools"]

    def test_invalid_json_passthrough(self):
        body = b"not json"
        assert _strip_response_echo(body) == body

    def test_sse_null_instructions_tools_unchanged(self):
        payload = {"response": {"id": "r", "instructions": None, "tools": None, "output": []},
                   "type": "response.completed"}
        body = f"data: {json.dumps(payload)}\n\n".encode()
        assert _strip_response_echo(body) == body

    def test_json_null_instructions_tools_unchanged(self):
        body = json.dumps({"id": "x", "instructions": None, "tools": None, "output": []}).encode()
        assert _strip_response_echo(body) == body

    def test_multi_event_sse_all_stripped(self):
        instr = "x" * 5000
        events = []
        for etype in ("response.created", "response.completed"):
            payload = {"response": {"id": "r", "instructions": instr}, "type": etype}
            events.append(f"event: {etype}\ndata: {json.dumps(payload)}\n")
        body = "\n".join(events).encode()
        result = _strip_response_echo(body).decode()
        assert result.count("<echoed, 5000 chars>") == 2
        assert "xxxxx" not in result


class TestLoadProviders:
    def _write(self, tmp_path, body: str) -> str:
        p = tmp_path / "providers.toml"
        p.write_text(body)
        return str(p)

    def test_happy_path(self, tmp_path):
        path = self._write(tmp_path, '[providers]\nfoo = "http://foo"\nbar = "http://bar"\n')
        result = load_providers(path)
        assert result == {"foo": "http://foo", "bar": "http://bar"}

    def test_missing_providers_table_exits(self, tmp_path, capsys):
        path = self._write(tmp_path, '[other]\nfoo = "http://foo"\n')
        with pytest.raises(SystemExit) as exc:
            load_providers(path)
        assert "missing [providers] table" in str(exc.value)

    def test_empty_providers_table_exits(self, tmp_path):
        path = self._write(tmp_path, "[providers]\n")
        with pytest.raises(SystemExit) as exc:
            load_providers(path)
        assert "empty or malformed" in str(exc.value)

    def test_int_values_are_coerced_to_strings(self, tmp_path):
        # load_providers coerces all values through str(); pin that behavior.
        path = self._write(tmp_path, "[providers]\nn = 42\n")
        assert load_providers(path) == {"n": "42"}


class TestParseSize:
    def test_plain_bytes(self):
        assert _parse_size("1024") == 1024

    def test_lowercase_suffixes(self):
        assert _parse_size("1k") == 1024
        assert _parse_size("2mb") == 2 * 1024 * 1024

    def test_uppercase_suffixes(self):
        assert _parse_size("1K") == 1024
        assert _parse_size("1G") == 1024**3

    def test_fractional(self):
        assert _parse_size("1.5K") == 1536

    def test_invalid_rejected(self):
        with pytest.raises(argparse.ArgumentTypeError):
            _parse_size("banana")
        with pytest.raises(argparse.ArgumentTypeError):
            _parse_size("10x")


class TestRotatingLog:
    def _dated(self, log_dir):
        return [p for p in log_dir.iterdir() if p.name != "latest.log"]

    def test_does_not_rotate_below_limit(self, tmp_path):
        log = _RotatingLog(tmp_path, max_size=1000, keep=3)
        log.write("hello")
        log.flush()
        log.close()
        assert len(self._dated(tmp_path)) == 1

    def test_rotates_and_prunes_to_keep(self, tmp_path):
        log = _RotatingLog(tmp_path, max_size=10, keep=3)
        for _ in range(20):
            log.write("x" * 100)
        log.flush()
        log.close()
        assert len(self._dated(tmp_path)) == 3
        # latest.log symlink still present and resolves to a rotated file
        latest = tmp_path / "latest.log"
        assert latest.is_symlink()
        assert latest.resolve().name in {p.name for p in self._dated(tmp_path)}

    def test_prunes_existing_logs_on_startup(self, tmp_path):
        for ts in ("2026-01-01T010203", "2026-01-01T010204", "2026-01-01T010205"):
            (tmp_path / f"{ts}.log").write_text("x")
        _RotatingLog(tmp_path, max_size=1000, keep=2).close()
        assert len(self._dated(tmp_path)) == 2
        assert (tmp_path / "2026-01-01T010203.log").exists() is False

    def test_keep_zero_means_at_least_one(self, tmp_path):
        (tmp_path / "2026-01-01T010203.log").write_text("x")
        log = _RotatingLog(tmp_path, max_size=1000, keep=0)
        log.write("hello")
        log.close()
        assert len(self._dated(tmp_path)) == 1
