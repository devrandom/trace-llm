#!/usr/bin/env python3
"""Analyze trajectory friction from trace-llm detailed logs."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import statistics
import sys
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class ToolCall:
    call_id: str
    name: str
    arguments: str
    turn_index: int
    session_id: str
    repo: str = "unknown"
    key: tuple[str, ...] = field(default_factory=tuple)
    origin: str = "request"


@dataclass
class ToolOutput:
    call_id: str
    output: Any
    turn_index: int
    session_id: str


@dataclass
class Turn:
    source: Path
    index: int
    provider: str = "unknown"
    status: int | None = None
    elapsed_ms: float | None = None
    session_id: str = "unknown"
    model: str = "unknown"
    input_tokens: int = 0
    cached_tokens: int = 0
    output_tokens: int = 0
    reasoning_tokens: int = 0
    static_context_chars: int = 0
    request_body_chars: int = 0
    has_tool_call: bool = False
    has_assistant_text: bool = False
    calls: list[ToolCall] = field(default_factory=list)
    outputs: list[ToolOutput] = field(default_factory=list)
    first_user_text: str = ""
    instructions_hash: str = ""
    tools_hash: str = ""
    tool_names: list[str] = field(default_factory=list)
    is_delta_trimmed: bool = False
    delta_elided: int = 0
    input_item_count: int = 0
    input_hashes: list[str] = field(default_factory=list)
    input_previews: list[str] = field(default_factory=list)
    backtrack_index: int = -1
    backtrack_chars: int = 0
    backtrack_old: str = ""
    backtrack_new: str = ""

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens

    @property
    def cache_ratio(self) -> float:
        return self.cached_tokens / self.input_tokens if self.input_tokens else 0


@dataclass
class Session:
    session_id: str
    source: Path
    turns: list[Turn] = field(default_factory=list)
    task: str = "unknown task"

    @property
    def duration_ms(self) -> float:
        values = [t.elapsed_ms or 0 for t in self.turns]
        return sum(values)


@dataclass
class Analysis:
    turns: list[Turn]
    sessions: list[Session]
    calls: list[ToolCall]
    outputs: list[ToolOutput]


_REQUEST_RE = re.compile(r"^-- REQUEST\s+\[([^]]+)\]")
_RESPONSE_RE = re.compile(
    r"^-- RESPONSE\s+(\d+)\s+\[([^]]+)\].*?\((\d+)ms\)"
)
_REPO_RE = re.compile(r"/home/user/proj/([^/\s]+)")


def _item_preview(item: Any, limit: int = 200) -> str:
    """Extract a short human-readable preview of an input[] item for cache-break diffing."""
    if not isinstance(item, dict):
        return str(item)[:limit]
    item_type = item.get("type", "")
    role = item.get("role", "")
    if item_type == "message":
        text = _extract_text(item.get("content"))
        label = f"[{role}]" if role else "[message]"
        return f"{label} {text[:limit]}"
    if item_type == "function_call":
        name = item.get("name", "?")
        args = item.get("arguments", "")
        return f"[call {name}] {args[:limit]}"
    if item_type == "function_call_output":
        output = item.get("output", "")
        text = output if isinstance(output, str) else json.dumps(output, ensure_ascii=False)
        return f"[output] {text[:limit]}"
    if item_type == "reasoning":
        parts = []
        for c in item.get("content", []):
            if isinstance(c, dict) and isinstance(c.get("text"), str):
                parts.append(c["text"])
        return f"[reasoning] {' '.join(parts)[:limit]}"
    return f"[{item_type or 'unknown'}] {json.dumps(item, ensure_ascii=False)[:limit]}"


def _request_body_text(lines: list[str]) -> str:
    start = None
    for index, line in enumerate(lines):
        if line.lstrip().startswith("{"):
            start = index
            break
    if start is None:
        return ""
    return "".join(lines[start:])


def _parse_json_value(text: str) -> Any:
    if not text:
        return None
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        return None


def _extract_text(content: Any) -> str:
    if not isinstance(content, list):
        return ""
    pieces: list[str] = []
    for part in content:
        if not isinstance(part, dict):
            continue
        text = part.get("text")
        if isinstance(text, str):
            pieces.append(text)
    return "\n".join(piece for piece in pieces if piece)


def _session_id(body: dict[str, Any]) -> str:
    metadata = body.get("client_metadata")
    if isinstance(metadata, dict):
        value = metadata.get("session_id")
        if isinstance(value, str) and value:
            return value
    return "unknown"


def _static_context_chars(body: dict[str, Any]) -> int:
    instructions = body.get("instructions", "")
    tools = body.get("tools", [])
    return len(instructions if isinstance(instructions, str) else "") + len(
        json.dumps(tools, separators=(",", ":")) if tools else ""
    )


def _repo_from_value(value: Any) -> str | None:
    if not isinstance(value, str):
        return None
    match = _REPO_RE.search(value)
    if match:
        return match.group(1)
    path = Path(value)
    parts = path.parts
    if len(parts) >= 2 and parts[0] == "/":
        # This also handles checkouts outside ~/proj while remaining cheap.
        if "proj" in parts:
            index = parts.index("proj")
            if index + 1 < len(parts):
                return parts[index + 1]
    return None


def _repo_from_call(name: str, arguments: str) -> str:
    parsed = _parse_json_value(arguments)
    candidates: list[str] = []
    if isinstance(parsed, dict):
        for key in ("workdir", "cwd", "filePath", "file_path", "path", "relative_path"):
            value = parsed.get(key)
            if isinstance(value, str):
                candidates.append(value)
        if not candidates:
            candidates.append(json.dumps(parsed, sort_keys=True))
    else:
        candidates.append(arguments)
    for candidate in candidates:
        repo = _repo_from_value(candidate)
        if repo:
            return repo
    # Some nested MCP arguments carry a file path under a different key.
    match = _REPO_RE.search(f"{name} {arguments}")
    return match.group(1) if match else "unknown"


def _call_key(call: ToolCall) -> tuple[str, ...]:
    parsed = _parse_json_value(call.arguments)
    if call.name == "exec_command" and isinstance(parsed, dict):
        command = " ".join(str(parsed.get("cmd", "")).split())
        workdir = str(parsed.get("workdir", ""))
        return ("exec_command", workdir, command)
    if isinstance(parsed, dict):
        for key in ("filePath", "file_path", "path", "relative_path"):
            if key in parsed and isinstance(parsed[key], str):
                return (call.name, parsed[key])
    return (call.name, json.dumps(parsed, sort_keys=True, separators=(",", ":")))


def _output_text(output: Any) -> str:
    if isinstance(output, str):
        return output
    if isinstance(output, dict):
        for key in ("output", "text", "stdout", "stderr"):
            value = output.get(key)
            if isinstance(value, str):
                return value
        return json.dumps(output, sort_keys=True)
    if isinstance(output, list):
        return "\n".join(_output_text(item) for item in output)
    return "" if output is None else str(output)


_FAILURE_PATTERNS = (
    "Traceback (most recent call last)",
    "command not found",
    "No such file or directory",
    "Permission denied",
    "test failed",
    "FAILED",
    "error:",
    "ERROR:",
    "fatal:",
)


def _is_failure(output: Any) -> bool:
    text = _output_text(output)
    return any(marker in text for marker in _FAILURE_PATTERNS)


def _extract_response_calls(payload: dict[str, Any], turn: Turn) -> None:
    response = payload.get("response", payload)
    if not isinstance(response, dict):
        return
    usage = response.get("usage")
    if isinstance(usage, dict):
        details = usage.get("input_tokens_details")
        turn.input_tokens = int(usage.get("input_tokens") or turn.input_tokens)
        turn.output_tokens = int(usage.get("output_tokens") or turn.output_tokens)
        reasoning = usage.get("output_tokens_details")
        if isinstance(reasoning, dict):
            turn.reasoning_tokens = int(reasoning.get("reasoning_tokens") or 0)
        if isinstance(details, dict):
            turn.cached_tokens = int(details.get("cached_tokens") or 0)
    output = response.get("output", [])
    if not isinstance(output, list):
        return
    for item in output:
        if not isinstance(item, dict):
            continue
        if item.get("type") == "function_call":
            call_id = str(item.get("call_id") or item.get("id") or "")
            existing = next(
                (candidate for candidate in turn.calls if candidate.call_id == call_id),
                None,
            )
            arguments = str(item.get("arguments", ""))
            if existing is not None:
                if arguments and not existing.arguments:
                    existing.arguments = arguments
                    existing.key = _call_key(existing)
                continue
            call = ToolCall(
                call_id=call_id,
                name=str(item.get("name", "unknown")),
                arguments=str(item.get("arguments", "")),
                turn_index=turn.index,
                session_id=turn.session_id,
            )
            call.repo = _repo_from_call(call.name, call.arguments)
            call.key = _call_key(call)
            call.origin = "response"
            turn.calls.append(call)
            turn.has_tool_call = True
        elif item.get("type") == "message":
            text = _extract_text(item.get("content"))
            if text.strip():
                turn.has_assistant_text = True


def _process_request_body(lines: list[str], turn: Turn, state: dict[str, Any]) -> None:
    body = _parse_json_value(_request_body_text(lines))
    if not isinstance(body, dict):
        return
    turn.model = str(body.get("model", "unknown"))
    turn.session_id = _session_id(body) or turn.session_id
    turn.static_context_chars = _static_context_chars(body)
    turn.request_body_chars = len("".join(lines))

    # Context fingerprinting for cache-break analysis.
    instructions = body.get("instructions", "")
    turn.instructions_hash = hashlib.sha256(
        (instructions if isinstance(instructions, str) else "").encode()
    ).hexdigest()[:16]

    tools = body.get("tools", [])
    if isinstance(tools, list):
        tool_sigs = sorted(
            t.get("name", "") for t in tools if isinstance(t, dict)
        )
        turn.tool_names = tool_sigs
        turn.tools_hash = hashlib.sha256(
            json.dumps(tool_sigs, sort_keys=True).encode()
        ).hexdigest()[:16]

    delta_marker = body.get("__delta__")
    if isinstance(delta_marker, dict):
        turn.is_delta_trimmed = True
        turn.delta_elided = int(delta_marker.get("elided", 0))
        turn.input_item_count = int(delta_marker.get("total", 0))
        backtrack = delta_marker.get("backtrack")
        if isinstance(backtrack, dict):
            turn.backtrack_index = int(backtrack.get("index", -1))
            turn.backtrack_chars = int(backtrack.get("chars", 0))
            turn.backtrack_old = str(backtrack.get("old", ""))[:500]
            turn.backtrack_new = str(backtrack.get("new", ""))[:500]
    else:
        input_items = body.get("input", [])
        turn.input_item_count = len(input_items) if isinstance(input_items, list) else 0

    # Store per-item hashes and previews for cache-break diffing.
    input_items_all = body.get("input", [])
    if isinstance(input_items_all, list):
        for item in input_items_all:
            canonical = json.dumps(item, sort_keys=True, separators=(",", ":"))
            turn.input_hashes.append(hashlib.sha256(canonical.encode()).hexdigest()[:16])
            preview = _item_preview(item)
            turn.input_previews.append(preview)

    if state["first_user_by_session"].get(turn.session_id) is None:
        input_items = body.get("input", [])
        if isinstance(input_items, list):
            for item in input_items:
                if (
                    isinstance(item, dict)
                    and item.get("type") == "message"
                    and item.get("role") == "user"
                ):
                    text = _extract_text(item.get("content"))
                    if text.strip():
                        state["first_user_by_session"][turn.session_id] = text
                        turn.first_user_text = text
                        break
    input_items = body.get("input", [])
    if not isinstance(input_items, list):
        return
    for item in input_items:
        if not isinstance(item, dict):
            continue
        call_id = str(item.get("call_id") or item.get("id") or "")
        if item.get("type") == "function_call_output" and call_id:
            if call_id not in state["seen_outputs"]:
                state["seen_outputs"].add(call_id)
                turn.outputs.append(
                    ToolOutput(
                        call_id=call_id,
                        output=item.get("output"),
                        turn_index=turn.index,
                        session_id=turn.session_id,
                    )
                )
        elif item.get("type") == "function_call" and call_id:
            if call_id in state["seen_calls"]:
                continue
            state["seen_calls"].add(call_id)
            call = ToolCall(
                call_id=call_id,
                name=str(item.get("name", "unknown")),
                arguments=str(item.get("arguments", "")),
                turn_index=turn.index,
                session_id=turn.session_id,
            )
            call.repo = _repo_from_call(call.name, call.arguments)
            call.key = _call_key(call)
            turn.calls.append(call)


def _process_response(lines: list[str], turn: Turn) -> None:
    match = _RESPONSE_RE.match(lines[0]) if lines else None
    if match:
        turn.status = int(match.group(1))
        turn.provider = match.group(2)
        turn.elapsed_ms = float(match.group(3))
    for line in lines[1:]:
        if not line.startswith("data: "):
            continue
        payload = _parse_json_value(line[6:])
        if isinstance(payload, dict):
            _extract_response_calls(payload, turn)


def analyze_log(path: Path) -> Analysis:
    turns: list[Turn] = []
    calls: list[ToolCall] = []
    outputs: list[ToolOutput] = []
    sessions: dict[tuple[str, str], Session] = {}
    state = {"seen_calls": set[str](), "seen_outputs": set[str](), "first_user_by_session": {}}

    with path.open("r", encoding="utf-8", errors="replace") as handle:
        current_kind: str | None = None
        current: list[str] = []
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            if _REQUEST_RE.match(line):
                if current:
                    _finish_block(
                        current_kind, current, turns, calls, outputs, sessions, path, state
                    )
                current_kind = "request"
                current = [line]
                continue
            if _RESPONSE_RE.match(line):
                if current:
                    _finish_block(
                        current_kind, current, turns, calls, outputs, sessions, path, state
                    )
                current_kind = "response"
                current = [line]
                continue
            if current is not None:
                current.append(line)
        if current:
            _finish_block(
                current_kind, current, turns, calls, outputs, sessions, path, state
            )

    sessions: dict[tuple[str, str], Session] = {}
    for turn in turns:
        key = (turn.source.name, turn.session_id)
        session = sessions.setdefault(key, Session(turn.session_id, turn.source))
        session.turns.append(turn)
    for session in sessions.values():
        session.turns.sort(key=lambda item: item.index)
        session.task = state["first_user_by_session"].get(session.session_id, "unknown task")

    return Analysis(turns=turns, sessions=list(sessions.values()), calls=calls, outputs=outputs)


def _finish_block(
    kind: str | None,
    lines: list[str],
    turns: list[Turn],
    calls: list[ToolCall],
    outputs: list[ToolOutput],
    sessions: dict[tuple[str, str], Session],
    source: Path,
    state: dict[str, Any],
) -> None:
    if kind == "request":
        turn = Turn(source=source, index=len(turns))
        _process_request_body(lines, turn, state)
        turns.append(turn)
        calls.extend(turn.calls)
        outputs.extend(turn.outputs)
        key = (turn.source.name, turn.session_id)
        session = sessions.setdefault(key, Session(turn.session_id, source))
        session.turns.append(turn)
    elif kind == "response":
        if not turns:
            return
        turn = turns[-1]
        before_calls = len(turn.calls)
        _process_response(lines, turn)
        calls.extend(turn.calls[before_calls:])
        key = (turn.source.name, turn.session_id)
        session = sessions.setdefault(key, Session(turn.session_id, source))
        if session not in sessions[key].turns:
            sessions[key].turns.append(turn)


def _percentile(values: list[float], fraction: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = min(len(ordered) - 1, int(round(fraction * (len(ordered) - 1))))
    return ordered[index]


def _anonymous_label(value: str, prefix: str) -> str:
    digest = hashlib.sha256(value.encode("utf-8")).hexdigest()[:12]
    return f"{prefix}-{digest}"


def _redacted_key(key: tuple[str, ...]) -> str:
    value = json.dumps(key, ensure_ascii=False, separators=(",", ":"))
    return _anonymous_label(value, "call")


def _group_calls_by_session(calls: list[ToolCall]) -> dict[tuple[str, str], list[ToolCall]]:
    grouped: dict[tuple[str, str], list[ToolCall]] = defaultdict(list)
    for call in calls:
        grouped[(call.session_id, call.key)].append(call)
    return grouped


def _repeated_calls(calls: list[ToolCall]) -> list[dict[str, Any]]:
    grouped = _group_calls_by_session([call for call in calls if call.origin == "response"])
    repeated: list[dict[str, Any]] = []
    for (session_id, key), group in grouped.items():
        if len(group) < 2:
            continue
        repeated.append(
            {
                "session_id": _anonymous_label(session_id, "session"),
                "tool": group[0].name,
                "repo": _anonymous_label(group[0].repo, "repo"),
                "count": len(group),
                "key": _redacted_key(key),
                "turns": [group[0].turn_index, group[-1].turn_index],
            }
        )
    repeated.sort(key=lambda item: item["count"], reverse=True)
    return repeated


def _close_repetitions(calls: list[ToolCall]) -> list[dict[str, Any]]:
    grouped = _group_calls_by_session([call for call in calls if call.origin == "response"])
    loops: list[dict[str, Any]] = []
    for (session_id, key), group in grouped.items():
        ordered_calls = sorted(group, key=lambda call: call.turn_index)
        previous: ToolCall | None = None
        close: list[ToolCall] = []
        for call in ordered_calls:
            if previous is not None and call.turn_index - previous.turn_index <= 3:
                close.append(call)
            previous = call
        if len(close) >= 2:
            loops.append(
                {
                    "session_id": _anonymous_label(session_id, "session"),
                    "tool": group[0].name,
                    "repo": _anonymous_label(group[0].repo, "repo"),
                    "count": len(close),
                    "key": _redacted_key(key),
                    "first_turn": close[0].turn_index,
                    "last_turn": close[-1].turn_index,
                }
            )
    loops.sort(key=lambda item: item["count"], reverse=True)
    return loops


def _tool_only_streaks(sessions: list[Session]) -> list[dict[str, Any]]:
    streaks: list[dict[str, Any]] = []
    for session in sessions:
        streak: list[Turn] = []
        for turn in session.turns:
            if turn.has_tool_call and not turn.has_assistant_text:
                streak.append(turn)
                continue
            if len(streak) >= 3:
                streaks.append(
                    {
                        "session_id": _anonymous_label(session.session_id, "session"),
                        "repo": _anonymous_label(
                            next(
                                (call.repo for call in streak[0].calls if call.repo != "unknown"),
                                "unknown",
                            ),
                            "repo",
                        ),
                        "length": len(streak),
                        "first_turn": streak[0].index,
                        "last_turn": streak[-1].index,
                    }
                )
            streak = []
        if len(streak) >= 3:
            streaks.append(
                {
                    "session_id": _anonymous_label(session.session_id, "session"),
                    "repo": _anonymous_label(
                        next(
                            (call.repo for call in streak[0].calls if call.repo != "unknown"),
                            "unknown",
                        ),
                        "repo",
                    ),
                    "length": len(streak),
                    "first_turn": streak[0].index,
                    "last_turn": streak[-1].index,
                }
            )
    streaks.sort(key=lambda item: item["length"], reverse=True)
    return streaks


def _failures(outputs: list[ToolOutput]) -> list[dict[str, Any]]:
    counts: Counter[tuple[str, str]] = Counter()
    for output in outputs:
        if _is_failure(output.output):
            counts[("tool_failure", output.session_id)] += 1
    return [
        {
            "kind": kind,
            "session_id": _anonymous_label(session_id, "session"),
            "count": count,
        }
        for (kind, session_id), count in counts.most_common()
    ]


def _session_summary(session: Session) -> dict[str, Any]:
    input_tokens = sum(turn.input_tokens for turn in session.turns)
    cached_tokens = sum(turn.cached_tokens for turn in session.turns)
    output_tokens = sum(turn.output_tokens for turn in session.turns)
    reasoning_tokens = sum(turn.reasoning_tokens for turn in session.turns)
    latencies = [turn.elapsed_ms or 0 for turn in session.turns]
    return {
        "source": session.source.name,
        "session_id": _anonymous_label(session.session_id, "session"),
        "task": "redacted",
        "turns": len(session.turns),
        "duration_ms": session.duration_ms,
        "input_tokens": input_tokens,
        "cached_tokens": cached_tokens,
        "cache_hit_ratio": cached_tokens / input_tokens if input_tokens else 0,
        "output_tokens": output_tokens,
        "reasoning_tokens": reasoning_tokens,
        "median_latency_ms": statistics.median(latencies) if latencies else 0,
    }


def _repository_summary(analysis: Analysis) -> list[dict[str, Any]]:
    repos: dict[str, dict[str, Any]] = defaultdict(
        lambda: {
            "turns": 0,
            "calls": 0,
            "input_tokens": 0,
            "output_tokens": 0,
            "duration_ms": 0.0,
            "failures": 0,
        }
    )
    turn_repos: dict[int, Counter[str]] = defaultdict(Counter)
    for call in analysis.calls:
        if call.origin != "response":
            continue
        repos[call.repo]["calls"] += 1
        turn_repos[call.turn_index][call.repo] += 1
    for output in analysis.outputs:
        if _is_failure(output.output):
            repos["unknown"]["failures"] += 1
    for turn in analysis.turns:
        duration = turn.elapsed_ms or 0
        counts = turn_repos[turn.index]
        repo = counts.most_common(1)[0][0] if counts else "unknown"
        item = repos[repo]
        item["turns"] += 1
        item["input_tokens"] += turn.input_tokens
        item["output_tokens"] += turn.output_tokens
        item["duration_ms"] += duration
    return [
        {"repo": _anonymous_label(repo, "repo"), **values}
        for repo, values in sorted(repos.items(), key=lambda pair: pair[1]["input_tokens"], reverse=True)
    ]


def build_report(analysis: Analysis) -> dict[str, Any]:
    response_calls = [call for call in analysis.calls if call.origin == "response"]
    total_input = sum(turn.input_tokens for turn in analysis.turns)
    total_cached = sum(turn.cached_tokens for turn in analysis.turns)
    total_output = sum(turn.output_tokens for turn in analysis.turns)
    total_reasoning = sum(turn.reasoning_tokens for turn in analysis.turns)
    latencies = [turn.elapsed_ms or 0 for turn in analysis.turns]
    return {
        "totals": {
            "logs": len({turn.source.name for turn in analysis.turns}),
            "turns": len(analysis.turns),
            "tool_calls": len(response_calls),
            "tool_outputs": len(analysis.outputs),
            "input_tokens": total_input,
            "cached_tokens": total_cached,
            "cache_hit_ratio": total_cached / total_input if total_input else 0,
            "output_tokens": total_output,
            "reasoning_tokens": total_reasoning,
            "upstream_duration_ms": sum(latencies),
            "median_latency_ms": statistics.median(latencies) if latencies else 0,
            "p95_latency_ms": _percentile(latencies, 0.95),
        },
        "repositories": _repository_summary(analysis),
        "repeated_calls": _repeated_calls(analysis.calls)[:30],
        "close_repetitions": _close_repetitions(analysis.calls)[:20],
        "tool_only_streaks": _tool_only_streaks(analysis.sessions)[:20],
        "failure_markers": _failures(analysis.outputs)[:20],
        "sessions": [_session_summary(session) for session in analysis.sessions],
    }


def _print_summary(report: dict[str, Any], max_sessions: int) -> None:
    totals = report["totals"]
    print("Trajectory summary")
    print(
        "  turns={turns} tool_calls={tool_calls} input_tokens={input_tokens:,} "
        "cache_hit={cache_hit_ratio:.1%} output_tokens={output_tokens:,}".format(**totals)
    )
    print(
        "  upstream={upstream_duration_ms:,.0f}ms median={median_latency_ms:.0f}ms "
        "p95={p95_latency_ms:.0f}ms".format(**totals)
    )
    print("\nRepositories by input tokens")
    for row in report["repositories"][:10]:
        print(
            f"  {row['repo']}: turns={row['turns']} calls={row['calls']} "
            f"input={row['input_tokens']:,} duration={row['duration_ms'] / 1000:.1f}s"
        )
    print("\nRepeated calls")
    for row in report["repeated_calls"][:10]:
        print(f"  x{row['count']} {row['tool']} [{row['repo']}] {row['key']}")
    print("\nClose repetitions / possible loops")
    for row in report["close_repetitions"][:10]:
        print(f"  x{row['count']} {row['tool']} [{row['repo']}] turns={row['first_turn']}..{row['last_turn']} {row['key']}")
    print("\nTool-only streaks")
    for row in report["tool_only_streaks"][:10]:
        print(f"  {row['length']} turns [{row['repo']}] session={row['session_id'][:12]}")
    print("\nSessions")
    for row in report["sessions"][:max_sessions]:
        print(
            f"  {row['source']} {row['session_id'][:12]} turns={row['turns']} "
            f"input={row['input_tokens']:,} cache={row['cache_hit_ratio']:.0%} task={row['task']}"
        )


def _iter_log_paths(inputs: list[Path]) -> list[Path]:
    paths: list[Path] = []
    for path in inputs:
        if path.is_dir():
            paths.extend(sorted(path.glob("*.log"), key=lambda item: item.stat().st_mtime))
        else:
            paths.append(path)
    return paths


def _find_divergence(prev: Turn, curr: Turn) -> dict[str, Any]:
    """Find the first divergent input item between two turns and return old/new previews."""
    prev_hashes = prev.input_hashes
    curr_hashes = curr.input_hashes
    min_len = min(len(prev_hashes), len(curr_hashes))
    for i in range(min_len):
        if prev_hashes[i] != curr_hashes[i]:
            old = prev.input_previews[i] if i < len(prev.input_previews) else ""
            new = curr.input_previews[i] if i < len(curr.input_previews) else ""
            return {
                "item_index": i,
                "total_prev": len(prev_hashes),
                "total_curr": len(curr_hashes),
                "old": old,
                "new": new,
            }
    # All shared items match — one side has more items (pure append, no break).
    if len(prev_hashes) != len(curr_hashes):
        return {
            "item_index": min_len,
            "total_prev": len(prev_hashes),
            "total_curr": len(curr_hashes),
            "old": "",
            "new": "",
        }
    return {"item_index": -1, "total_prev": len(prev_hashes), "total_curr": len(curr_hashes), "old": "", "new": ""}


def _shorten_args(call: ToolCall, limit: int = 120) -> str:
    parsed = _parse_json_value(call.arguments)
    if call.name == "exec_command" and isinstance(parsed, dict):
        cmd = " ".join(str(parsed.get("cmd", "")).split())
        workdir = str(parsed.get("workdir", ""))
        cwd = Path(workdir).name if workdir else ""
        return f"{cmd} [cwd={cwd}]" if cwd else cmd
    if isinstance(parsed, dict):
        for key in ("filePath", "file_path", "path", "relative_path", "name_path_pattern"):
            if key in parsed and isinstance(parsed[key], str):
                return parsed[key]
        return json.dumps(parsed, ensure_ascii=False)[:limit]
    return call.arguments[:limit]


def _call_is_failure(output: ToolOutput) -> bool:
    text = _output_text(output.output)
    return any(marker in text for marker in _FAILURE_PATTERNS)


def build_evidence(
    analysis: Analysis,
    repo: str,
    max_sessions: int = 20,
    max_turns_per_session: int = 200,
) -> dict[str, Any]:
    """Build a structured JSON evidence document for LLM analysis."""
    response_calls = [c for c in analysis.calls if c.origin == "response"]

    turns_by_session: dict[str, list[Turn]] = defaultdict(list)
    for turn in analysis.turns:
        if any(c.repo == repo for c in turn.calls):
            turns_by_session[turn.session_id].append(turn)

    session_evidence = []
    for sid, session_turns in sorted(
        turns_by_session.items(), key=lambda x: -sum(t.input_tokens for t in x[1])
    )[:max_sessions]:
        session_turns.sort(key=lambda t: t.index)
        output_by_turn = defaultdict(list)
        for out in analysis.outputs:
            if out.session_id == sid:
                output_by_turn[out.turn_index].append(out)

        timeline = []
        for turn in session_turns[:max_turns_per_session]:
            call_entries = []
            for call in turn.calls:
                if call.origin != "response":
                    continue
                failures = any(
                    _call_is_failure(o) for o in output_by_turn.get(turn.index, [])
                )
                call_entries.append({
                    "name": call.name,
                    "args": _shorten_args(call),
                    "failure": failures,
                })
            timeline.append({
                "turn": turn.index,
                "calls": call_entries,
                "assistant_text": turn.has_assistant_text,
                "input_tokens": turn.input_tokens,
                "elapsed_ms": round(turn.elapsed_ms or 0),
            })

        call_groups: Counter[tuple[str, str]] = Counter()
        for call in response_calls:
            if call.session_id == sid:
                call_groups[(call.name, " ".join(_shorten_args(call, 200).split()))] += 1

        repeated = [
            {"tool": k[0], "args": k[1], "count": v}
            for k, v in call_groups.most_common()
            if v >= 2
        ]

        failures = [
            turn.index
            for turn in session_turns
            if any(_call_is_failure(o) for o in output_by_turn.get(turn.index, []))
        ]

        streaks = []
        streak_start = None
        for i, turn in enumerate(session_turns):
            if not turn.has_assistant_text:
                if streak_start is None:
                    streak_start = turn.index
            else:
                if streak_start is not None and i - streak_start >= 4:
                    streaks.append({"start": streak_start, "end": turn.index - 1, "length": i - streak_start})
                streak_start = None
        if streak_start is not None and len(session_turns) - streak_start >= 4:
            streaks.append({"start": streak_start, "end": session_turns[-1].index, "length": len(session_turns) - streak_start})

        # Cache-break detection: two sources.
        #
        # 1. Proxy-reported backtracks: the __delta__.backtrack field in
        #    delta-trimmed bodies carries the divergence index, char delta,
        #    and truncated old/new context. This works for every turn.
        # 2. Full-body turns (no __delta__): compare cache ratios and
        #    input_hashes directly. Compaction boundaries (input shrink >50%
        #    with divergence at item 0) are excluded.
        cache_breaks = []
        prev_turn: Turn | None = None
        for turn in session_turns:
            if prev_turn is not None and prev_turn.input_tokens > 0 and turn.input_tokens > 0:
                prev_ratio = prev_turn.cache_ratio
                curr_ratio = turn.cache_ratio
                if prev_ratio > 0.8 and curr_ratio < prev_ratio - 0.2:
                    # Check instructions/tools changes first — these sit before
                    # input[] in the tokenized prompt, so any change breaks
                    # the entire prefix cache.
                    meta_changes = []
                    if prev_turn.instructions_hash != turn.instructions_hash:
                        meta_changes.append("instructions_changed")
                    if prev_turn.tools_hash != turn.tools_hash:
                        meta_changes.append("tools_changed")

                    if turn.backtrack_index >= 0:
                        cache_breaks.append({
                            "turn": turn.index,
                            "prev_ratio": round(prev_ratio, 3),
                            "curr_ratio": round(curr_ratio, 3),
                            "input_tokens": turn.input_tokens,
                            "wasted_tokens": round(turn.input_tokens * (1 - curr_ratio)),
                            "meta_changes": meta_changes,
                            "divergence": {
                                "item_index": turn.backtrack_index,
                                "total_prev": turn.delta_elided + len(turn.input_hashes),
                                "total_curr": turn.delta_elided + len(turn.input_hashes),
                                "old": turn.backtrack_old,
                                "new": turn.backtrack_new,
                                "source": "proxy_backtrack",
                            },
                        })
                    elif not turn.is_delta_trimmed and not prev_turn.is_delta_trimmed:
                        divergence = _find_divergence(prev_turn, turn)
                        is_compaction = (
                            divergence["item_index"] == 0
                            and turn.input_tokens < prev_turn.input_tokens * 0.5
                        )
                        if not is_compaction:
                            cache_breaks.append({
                                "turn": turn.index,
                                "prev_ratio": round(prev_ratio, 3),
                                "curr_ratio": round(curr_ratio, 3),
                                "input_tokens": turn.input_tokens,
                                "wasted_tokens": round(turn.input_tokens * (1 - curr_ratio)),
                                "meta_changes": meta_changes,
                                "divergence": divergence,
                            })
                    elif meta_changes:
                        # Delta-trimmed turn with a system-prompt or toolset change.
                        cache_breaks.append({
                            "turn": turn.index,
                            "prev_ratio": round(prev_ratio, 3),
                            "curr_ratio": round(curr_ratio, 3),
                            "input_tokens": turn.input_tokens,
                            "wasted_tokens": round(turn.input_tokens * (1 - curr_ratio)),
                            "meta_changes": meta_changes,
                            "divergence": {"item_index": -1, "old": "", "new": "", "source": "meta_only"},
                        })
            prev_turn = turn

        task = ""
        for turn in session_turns:
            if turn.first_user_text:
                task = turn.first_user_text[:200].replace("\n", " ")
                break

        session_evidence.append({
            "session_id": sid if repo != "unknown" else _anonymous_label(sid, "session"),
            "repo": repo,
            "task_summary": task,
            "turn_count": len(session_turns),
            "input_tokens": sum(t.input_tokens for t in session_turns),
            "output_tokens": sum(t.output_tokens for t in session_turns),
            "cached_tokens": sum(t.cached_tokens for t in session_turns),
            "duration_ms": sum(t.elapsed_ms or 0 for t in session_turns),
            "timeline": timeline,
            "repeated_calls": repeated[:15],
            "failure_turns": failures,
            "tool_only_streaks": streaks,
            "cache_breaks": cache_breaks,
        })

    # Overview totals must reflect the repo-filtered turns, not all turns.
    filtered_turns = [t for turns in turns_by_session.values() for t in turns]
    total_input = sum(t.input_tokens for t in filtered_turns)
    total_cached = sum(t.cached_tokens for t in filtered_turns)
    total_output = sum(t.output_tokens for t in filtered_turns)
    total_reasoning = sum(t.reasoning_tokens for t in filtered_turns)
    lats = [t.elapsed_ms or 0 for t in filtered_turns]

    return {
        "repo": repo,
        "overview": {
            "total_turns": len(filtered_turns),
            "total_sessions": len(turns_by_session),
            "input_tokens": total_input,
            "cached_tokens": total_cached,
            "cache_hit_ratio": round(total_cached / total_input, 4) if total_input else 0,
            "output_tokens": total_output,
            "reasoning_tokens": total_reasoning,
            "upstream_duration_ms": sum(lats),
            "median_latency_ms": round(statistics.median(lats)) if lats else 0,
            "p95_latency_ms": round(_percentile(lats, 0.95)) if lats else 0,
        },
        "sessions": session_evidence,
    }


def _load_system_prompt() -> str:
    """Load the LLM analysis system prompt from analysis_prompt.md."""
    prompt_path = Path(__file__).resolve().parent / "analysis_prompt.md"
    if not prompt_path.exists():
        raise SystemExit(f"Error: {prompt_path} not found — required for --report")
    return prompt_path.read_text(encoding="utf-8")


def _load_analysis_config(path: Path | None = None) -> dict[str, str]:
    """Load model, api_base_url, and token_env_var from analysis_config.yml."""
    config_path = path or Path(__file__).resolve().parent / "analysis_config.yml"
    defaults = {
        "token_env_var": "ANALYSIS_LLM_API_KEY",
        "model": "",
        "api_base_url": "https://api.openai.com/v1",
    }
    if not config_path.exists():
        return defaults
    for line in config_path.read_text(encoding="utf-8").splitlines():
        stripped = line.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if ":" not in stripped:
            continue
        key, _, value = stripped.partition(":")
        key = key.strip()
        value = value.strip()
        if key in defaults and value:
            defaults[key] = value
    return defaults


def _call_llm(evidence: dict[str, Any]) -> str:
    """Send evidence JSON to the LLM and return the analysis text."""
    import urllib.request
    import os

    config = _load_analysis_config()
    token_env_var = config["token_env_var"]
    api_key = os.environ.get(token_env_var, "")
    model = config["model"]
    base_url = config["api_base_url"]

    if not api_key:
        return f"LLM analysis skipped: set {token_env_var} environment variable. Use --evidence for extraction only."
    if not model:
        return "LLM analysis skipped: set 'model' in analysis_config.yml."

    url = f"{base_url}/responses"
    payload = json.dumps({
        "model": model,
        "instructions": _load_system_prompt(),
        "input": json.dumps(evidence, ensure_ascii=False),
        "temperature": 0,
    }).encode("utf-8")

    req = urllib.request.Request(
        url,
        data=payload,
        headers={
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        },
    )
    with urllib.request.urlopen(req, timeout=120) as resp:
        body = json.loads(resp.read())

    # Extract text from the Responses API output array.
    for item in body.get("output", []):
        if item.get("type") == "message" and item.get("role") == "assistant":
            for content in item.get("content", []):
                if content.get("type") == "output_text":
                    return str(content.get("text", ""))
    return json.dumps(body, indent=2)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", nargs="*", type=Path, help="Log files or directories")
    parser.add_argument("--format", choices=("summary", "json"), default="summary")
    parser.add_argument("--max-sessions", type=int, default=20)
    parser.add_argument("--repo", type=str, default=None,
                       help="Filter to a specific repository (enables real names)")
    parser.add_argument("--evidence", action="store_true",
                       help="Output structured evidence JSON for LLM analysis")
    parser.add_argument("--report", action="store_true",
                       help="Run full pipeline: extraction + LLM analysis")
    args = parser.parse_args(argv)

    paths = _iter_log_paths(args.inputs or [Path("log")])
    if not paths:
        parser.error("no log files found")

    turns: list[Turn] = []
    sessions: list[Session] = []
    calls: list[ToolCall] = []
    outputs: list[ToolOutput] = []
    for path in paths:
        result = analyze_log(path)
        turns.extend(result.turns)
        sessions.extend(result.sessions)
        calls.extend(result.calls)
        outputs.extend(result.outputs)
    analysis = Analysis(turns, sessions, calls, outputs)

    if args.repo or args.evidence or args.report:
        repo = args.repo or "unknown"
        evidence = build_evidence(analysis, repo, max_sessions=args.max_sessions)

        if args.report:
            print(_call_llm(evidence))
        elif args.evidence:
            json.dump(evidence, sys.stdout, indent=2, ensure_ascii=False)
            print()
        else:
            # --repo without --evidence or --report: show unanonymized summary
            _print_summary(build_report(analysis), args.max_sessions)
        return 0

    report = build_report(analysis)
    if args.format == "json":
        json.dump(report, sys.stdout, indent=2, ensure_ascii=False)
        print()
    else:
        _print_summary(report, args.max_sessions)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
