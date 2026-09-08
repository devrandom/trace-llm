"""Tests for the streaming trajectory analyzer."""

from __future__ import annotations

import json
from pathlib import Path

from analyze_trajectories import analyze_log, build_report, build_evidence


def _write_capture(path: Path) -> None:
    request = {
        "model": "test-model",
        "client_metadata": {"session_id": "session-secret"},
        "instructions": "system",
        "tools": [{"name": "tool"}],
        "input": [
            {
                "type": "message",
                "role": "user",
                "content": [{"type": "input_text", "text": "secret task"}],
            },
            {
                "type": "function_call",
                "call_id": "call-1",
                "name": "exec_command",
                "arguments": json.dumps(
                    {"cmd": "cat secret.py", "workdir": "/home/user/proj/other-repo"}
                ),
            },
            {"type": "function_call_output", "call_id": "call-1", "output": "Traceback"},
        ],
    }
    response = {
        "response": {
            "usage": {
                "input_tokens": 100,
                "output_tokens": 10,
                "input_tokens_details": {"cached_tokens": 80},
                "output_tokens_details": {"reasoning_tokens": 4},
            },
            "output": [
                {"type": "function_call", "call_id": "call-2", "name": "exec_command", "arguments": ""},
                {"type": "function_call", "call_id": "call-2", "name": "exec_command", "arguments": "{\"cmd\": \"ls\", \"workdir\": \"/home/user/proj/other-repo\"}"}
            ],
        }
    }
    path.write_text(
        "-- REQUEST  [test] 00:00:00.000 ---\n"
        "POST https://upstream.invalid/v1/responses\n\n"
        f"{json.dumps(request)}\n"
        "-- RESPONSE 200 [test] 00:00:01.000 (1500ms) ---\n"
        "event: response.completed\n"
        f"data: {json.dumps(response)}\n"
    )


def test_analyze_log_extracts_metrics_and_report_is_redacted(tmp_path: Path) -> None:
    log = tmp_path / "capture.log"
    _write_capture(log)
    analysis = analyze_log(log)
    report = build_report(analysis)

    assert len(analysis.turns) == 1
    assert analysis.turns[0].input_tokens == 100
    assert analysis.turns[0].cached_tokens == 80
    assert analysis.turns[0].reasoning_tokens == 4
    assert analysis.turns[0].elapsed_ms == 1500
    assert len(analysis.calls) == 2
    assert analysis.calls[0].repo == "other-repo"
    assert len(analysis.outputs) == 1

    serialized = json.dumps(report)
    assert "other-repo" not in serialized
    assert "session-secret" not in serialized
    assert "secret task" not in serialized
    assert "cat secret.py" not in serialized
    assert report["totals"]["cache_hit_ratio"] == 0.8
    assert report["repositories"][0]["repo"].startswith("repo-")


def test_duplicate_request_call_is_deduplicated(tmp_path: Path) -> None:
    log = tmp_path / "capture.log"
    _write_capture(log)
    analysis = analyze_log(log)
    assert [call.call_id for call in analysis.calls] == ["call-1", "call-2"]


def test_repeated_call_is_detected(tmp_path: Path) -> None:
    log = tmp_path / "capture.log"
    _write_capture(log)
    analysis = analyze_log(log)
    analysis.calls[1].arguments = analysis.calls[0].arguments
    analysis.calls[1].key = analysis.calls[0].key
    analysis.calls[0].origin = "response"
    analysis.calls[1].origin = "response"
    report = build_report(analysis)
    assert report["repeated_calls"][0]["count"] == 2


def test_build_evidence_returns_structured_document(tmp_path: Path) -> None:
    log = tmp_path / "capture.log"
    _write_capture(log)
    analysis = analyze_log(log)
    evidence = build_evidence(analysis, "other-repo")

    assert evidence["repo"] == "other-repo"
    assert evidence["overview"]["total_turns"] == 1
    assert evidence["overview"]["input_tokens"] == 100
    assert len(evidence["sessions"]) == 1

    session = evidence["sessions"][0]
    assert session["turn_count"] == 1
    assert len(session["timeline"]) == 1
    timeline_entry = session["timeline"][0]
    assert timeline_entry["turn"] == 0
    assert len(timeline_entry["calls"]) == 1
    assert timeline_entry["calls"][0]["name"] == "exec_command"
    assert "ls" in timeline_entry["calls"][0]["args"]
    assert timeline_entry["input_tokens"] == 100
    assert timeline_entry["elapsed_ms"] == 1500

    # Response-emitted calls appear in timeline; request-history calls do not.
    assert session["repeated_calls"] == []
    assert session["failure_turns"] == []
