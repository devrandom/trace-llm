# Trajectory Analysis Pipeline: Python + LLM

## Goal

Build a repeatable, general-purpose pipeline that analyzes captured agent
trajectories for any target repository and produces actionable optimization
recommendations. The pipeline has two stages:

1. **Python extraction** — deterministic, testable, no LLM. Parses logs,
   filters by repo, computes metrics, and outputs structured JSON evidence.
2. **LLM analysis** — sends the structured evidence to an LLM with a fixed
   prompt template and produces a qualitative report with optimization ideas.

The flow is repeatable: the same input logs and the same prompt template should
produce comparable (though not identical) LLM output. The Python stage is fully
deterministic and unit-testable; the LLM stage is a well-defined transformation.

## Usage

```bash
# Extraction only (no LLM call, output JSON evidence)
uv run python analyze_trajectories.py log --repo ycluster --evidence

# Full pipeline (extraction + LLM analysis + report to stdout)
uv run python analyze_trajectories.py log --repo ycluster --report

# Custom repo and custom log directory
uv run python analyze_trajectories.py /path/to/logs --repo myproject --report
```

The `--repo` flag filters turns by repository attribution (derived from
`workdir` and path arguments in tool calls). Without `--repo`, the pipeline
analyzes all repos and groups findings by repo.

## Stage 1: Python extraction

The existing `analyze_trajectories.py` already handles parsing, block pairing,
token extraction, and anonymized reporting. This design extends it with:

### `--repo <name>`

Filters turns to those where at least one response-emitted tool call references
the target repository (via `/home/user/proj/<name>/` in tool arguments). Turns
are then grouped by session, and each session gets a compressed timeline.

### `--evidence`

Outputs a JSON document containing everything the LLM stage needs:

```json
{
  "repo": "ycluster",
  "generated_at": "2026-09-08T10:00:00Z",
  "overview": {
    "total_turns": 471,
    "total_sessions": 12,
    "input_tokens": 50128537,
    "cached_tokens": 49100000,
    "cache_hit_ratio": 0.98,
    "output_tokens": 145000,
    "reasoning_tokens": 98000,
    "upstream_duration_ms": 2454800,
    "median_latency_ms": 3650,
    "p95_latency_ms": 14349
  },
  "sessions": [
    {
      "session_id": "anon-label-or-real-id",
      "task_summary": "first user message, truncated to 200 chars",
      "turn_count": 53,
      "input_tokens": 16021630,
      "duration_ms": 145000,
      "timeline": [
        {
          "turn": 0,
          "tool_calls": [
            {"name": "exec_command", "key_args": "git status", "failure": false}
          ],
          "has_assistant_text": false,
          "has_reasoning": true,
          "input_tokens": 310000,
          "elapsed_ms": 4200
        },
        {
          "turn": 1,
          "tool_calls": [
            {"name": "mcp__mcp_fstools__read", "key_args": "path=trace_llm.py", "failure": false},
            {"name": "mcp__mcp_fstools__edit", "key_args": "filePath=trace_llm.py", "failure": false}
          ],
          "has_assistant_text": true,
          "has_reasoning": true,
          "input_tokens": 315000,
          "elapsed_ms": 5100
        }
      ],
      "repeated_calls": [
        {"tool": "mcp__mcp_fstools__edit", "normalized_key": "...", "count": 31},
        {"tool": "exec_command", "normalized_key": "...", "count": 6}
      ],
      "failure_turns": [12, 18, 34],
      "tool_only_streaks": [
        {"start": 3, "end": 10, "length": 8}
      ]
    }
  ],
  "cross_session": {
    "most_repeated_calls": [...],
    "common_failure_patterns": [...],
    "longest_tool_only_streaks": [...]
  }
}
```

### What the timeline includes

The timeline is the critical piece for LLM analysis. Each turn entry contains:

* **Tool calls**: name plus a short, meaningful argument digest (for
  `exec_command`, the command string; for file tools, the file path; for other
  tools, the first 100 chars of JSON arguments). This gives the LLM enough
  context to identify *what* the agent was doing without raw payloads.
* **Failure flag**: whether the tool output matched failure markers.
* **Has assistant text / reasoning**: whether the turn produced prose or was
  tool-only.
* **Token and latency metrics**: input token count and upstream latency per
  turn, so the LLM can see where cost concentrated.

The timeline must NOT include raw tool output, reasoning text, or full request
bodies — those would exceed context limits and violate the privacy boundary.
The Python stage extracts the *shape* of the trajectory, not the content.

### Evidence privacy

When `--repo` is specified, the evidence JSON uses real repo names, file paths,
and commands — because the user explicitly asked to analyze that repo. This is
acceptable for stdout display or `/tmp` output, but the evidence JSON must not
be committed to the trace-llm repo. The existing anonymized report (no
`--repo` flag) remains the safe default for committed analysis.

## Stage 2: LLM analysis

### LLM call

The pipeline calls the OpenAI Responses API (or a compatible endpoint) using
stdlib `urllib.request`. Configuration comes from environment variables:

| Variable | Purpose | Default |
|---|---|---|
| `ANALYSIS_LLM_BASE_URL` | API endpoint | `https://api.openai.com/v1` |
| `ANALYSIS_LLM_API_KEY` | Bearer token | required |
| `ANALYSIS_LLM_MODEL` | Model to use | required |

No new dependency is added. The call is a single POST to `/v1/responses` with
the evidence JSON as the user message and a fixed system prompt.

### System prompt

The system prompt instructs the LLM to:

1. **Identify stuck points**: places where the agent repeated the same or
   similar tool calls without making progress, entered tool-only loops, or
   oscillated between two states.
2. **Identify re-derivation**: places where the agent re-read a file it had
   already read, re-ran a command it had already run, or re-discovered a fact
   that should have been available from context.
3. **Identify context waste**: turns where input tokens grew significantly but
   the tool calls suggest the agent was still exploring rather than acting.
4. **Propose optimizations**: for each finding, suggest a concrete change —
   a project memory record, an AGENTS.md improvement, a tool improvement, a
   workflow change, or a prompt change.
5. **Cite evidence**: reference specific session IDs and turn numbers.
6. **Rate confidence**: high / medium / low, based on how many sessions show
   the pattern.

### Output format

The LLM produces a markdown report:

```markdown
# Trajectory Analysis Report: ycluster

## Overview

[LLM-generated summary of the overall patterns observed]

## Finding 1: Repeated edits to the same file without convergence

**Confidence**: high (observed in 3 sessions, 52 total occurrences)

**Evidence**: Session `abc123`, turns 60–102: the agent called `edit` on
`vm_manager.py` 52 times, often with the same arguments. The session
also shows a 19-turn tool-only streak around turns 60–80.

**Root cause hypothesis**: The agent appears to be iterating on an edit without
sufficient feedback from tests or type checking. Each edit attempt likely
produces a small change that triggers a new error, rather than a convergent
repair.

**Optimization proposals**:
1. Add a project memory gotcha: "After editing vm_manager.py, run
   `python -m pytest tests/test_vm_manager.py` before the next edit."
2. Consider adding a pre-edit hook that injects the current test status.
3. Review whether the task instructions specify the expected behavior clearly
   enough for the agent to make fewer, larger edits.

## Finding 2: ...
```

## Pipeline flow

```
log/*.log
  │
  ▼
┌─────────────────────────────┐
│  Python extraction          │
│  parse_log()                │
│  filter_by_repo()           │
│  build_timelines()          │
│  compute_metrics()          │
│  detect_patterns()          │
└───────────┬─────────────────┘
            │
            ▼
     evidence.json  (structured, compressed, ~5–20k tokens)
            │
            ▼
┌─────────────────────────────┐
│  LLM analysis               │
│  system prompt + evidence   │
│  → markdown report          │
│  → optimization proposals   │
│  → memory record candidates │
└───────────┬─────────────────┘
            │
            ▼
     stdout report
```

## Implementation plan

### Phase 1: Extraction (build on existing code)

* Add `--repo` flag to filter turns by repo attribution.
* Add `--evidence` flag to output the structured JSON document.
* Build `build_timeline()` that compresses each turn into the format above.
* Build `detect_patterns()` that computes repeated calls, failure clusters, and
  tool-only streaks across sessions.
* Unit-test the timeline and pattern extraction with synthetic captures.

### Phase 2: LLM analysis

* Add `--report` flag that runs the full pipeline.
* Implement `_call_llm()` using stdlib `urllib.request` against the Responses API.
* Define the system prompt as a module-level constant.
* Parse the LLM response and print to stdout.
* Handle missing API key gracefully: print evidence JSON instead with a note.

### Phase 3: Integration with project memory

* Add a `--memory-candidates` flag that asks the LLM to output structured
  memory record proposals (kind, content, trigger conditions) in JSON.
* These can be reviewed and loaded into the project memory plugin's store.

## Size limits

The evidence JSON must fit within the LLM's context window alongside the
system prompt and the response. For very large captures:

* Limit the timeline to the 20 largest sessions by token cost.
* Cap the timeline per session at 200 turns; summarize beyond that.
* Use the token counts in `overview` to estimate the evidence size and warn if
  it exceeds ~100k characters (~25k tokens).

## Repeatability

The pipeline is repeatable in the sense that:

* The extraction stage is deterministic — same logs always produce the same JSON.
* The prompt template is fixed in code, not improvised.
* The LLM model and temperature are configurable but default to deterministic
  settings (temperature 0 if the API supports it).
* The output is written to stdout or a file, not to a mutable database.

This means the pipeline can be re-run after new captures accumulate, or after
a repo change, and the results compared.

## Relationship to existing code

`analyze_trajectories.py` already has the parsing, turn model, block pairing,
and anonymized reporting. The new work is:

1. `--repo` filter (straightforward: match repo name against call attribution).
2. `--evidence` output format (build timelines, include key_args, failures).
3. `--report` LLM call (stdlib HTTP, fixed prompt).
4. `--memory-candidates` structured output (optional Phase 3).

The existing anonymized summary and JSON formats remain unchanged and serve as
the privacy-safe default when no `--repo` is specified.
