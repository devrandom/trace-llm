"""Tests for pure helpers in trace-llm.py."""

from __future__ import annotations

import pytest

from trace_llm import _mask, _try_format_json, load_providers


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
