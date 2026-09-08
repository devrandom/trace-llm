# Cue-Triggered Project Memory for Codex

## Summary

This design describes a Codex plugin that gives coding agents durable,
per-project memory delivered deterministically by the harness at the moment of
use — not by agent-initiated lookup. The plugin combines two mechanisms:

1. **Lifecycle hooks** (`SessionStart`, `UserPromptSubmit`, `PreToolUse`,
   `PostToolUse`, `Stop`) that evaluate cue triggers against the current event
   payload and inject matching memory records as `additionalContext`.
2. **An MCP server** that the agent can call explicitly to search, create, or
   supersede memory records when it does engage.

The key differentiator from existing plugins (engrim, codex-honcho,
project-memory-plugin, codex-project-memory) is per-event cue matching on
`PreToolUse`. Existing plugins inject a bulk context pack at session start and
rely on the agent to query mid-session. The Delivery, Not Storage paper
(arXiv:2607.20972) showed that voluntary mid-session memory use is approximately
zero even with frontier models (Claude Sonnet 5, GPT-5.x) and a pre-seeded
store, but that deterministic injection delivered in every equipped run with
zero false alarms. No existing plugin uses `PreToolUse` hooks for per-file or
per-symbol memory injection; this design fills that gap.

## Motivation

Trajectory analysis of proxy captures (see `analyze_trajectories.py` and
`docs/design/trajectory-analysis.md`) shows that agents repeatedly re-derive the
same facts across turns: reading the same file multiple times after compaction
boundaries, re-running identical commands, re-discovering project conventions
already documented in AGENTS.md but not triggered at the relevant moment. The
proxy-level optimizer identified repeated edit calls, redundant reads, and
tool-only streaks of 19+ turns as the highest-cost friction patterns.

The root cause is architectural: coding agents have one memory tier — documents
(AGENTS.md, plan files, memory directories) — that the agent must choose to
read. There is no second tier of situationally-bound operational facts that
return uninvited when the situation cues them. Codex hooks provide the
infrastructure for this second tier, but no existing plugin exploits it for
mid-session cue-triggered delivery.

## Architecture

### Plugin layout

```
.codex-plugin/
  plugin.json
hooks/
  hooks.json
hooks/
  session_start.py
  user_prompt_submit.py
  pre_tool_use.py
  post_tool_use.py
  stop.py
mcp/
  server.py
skills/
  memory.md
```

The plugin manifest (`.codex-plugin/plugin.json`) bundles hooks from
`hooks/hooks.json`. The MCP server is a stdio process registered under
`mcp_servers` in the manifest.

### Data flow

```
Session start
  → SessionStart hook fires
  → reads memory index (metadata only, budgeted)
  → returns additionalContext with session-scoped summary

User submits prompt
  → UserPromptSubmit hook fires
  → evaluates semantic and event triggers against prompt text
  → returns additionalContext for matching records

Agent calls a tool (Bash, apply_patch, MCP read, etc.)
  → PreToolUse hook fires
  → evaluates path, symbol, and semantic triggers against tool_input
  → returns additionalContext for matching records
  → fire ledger suppresses duplicates within the current context window

Tool returns output
  → PostToolUse hook fires
  → evaluates event triggers (error signatures, large output, file touched)
  → returns additionalContext if a relevant gotcha or constraint matches

Agent turn ends
  → Stop hook fires
  → optionally prompts agent to record new findings (via decision: block)
  → captures session state for the next run
```

### Storage

Memory records live in a project-scoped SQLite database at
`<repo>/.codex/memory.db`. SQLite is chosen over JSONL because:

* per-record updates and supersession require indexed lookups;
* FTS5 provides built-in keyword retrieval without an external service;
* WAL mode supports concurrent hook reads without locking;
* the database file is naturally gitignored (unlike Markdown, which would
  conflict with the privacy boundary established in AGENTS.md).

The database path is relative to the repository root, resolved by the hook via
`git rev-parse --show-toplevel` or the session `cwd` field.

### Record schema

```sql
CREATE TABLE records (
  id          TEXT PRIMARY KEY,       -- ULID
  kind        TEXT NOT NULL,          -- 'directive' | 'gotcha' | 'finding' | 'task' | 'reference'
  content     TEXT NOT NULL,          -- the memory text
  triggers    TEXT NOT NULL,          -- JSON array of trigger objects
  scope       TEXT DEFAULT 'project', -- 'project' | 'session' | 'global'
  evidence    TEXT DEFAULT 'partial', -- 'proven' | 'partial' | 'unknown'
  freshness   TEXT DEFAULT 'fresh',   -- 'fresh' | 'stale' | 'withdrawn'
  provenance  TEXT DEFAULT 'agent',   -- 'agent' | 'human' | 'analyzer'
  superseded_by TEXT,                 -- FK to records.id when superseded
  created_at  TEXT NOT NULL,          -- ISO 8601 UTC
  updated_at  TEXT NOT NULL,
  fire_count  INTEGER DEFAULT 0       -- delivery count for ranking
);

CREATE VIRTUAL TABLE records_fts USING fts5(content, content=records);
```

The `kind` field maps to the cognitive taxonomy from the Delivery paper:

* **directive**: a standing intention that must never be missed (always fires at
  session start and post-compaction).
* **gotcha**: a cue-anchored caveat tied to a specific file, symbol, or command
  pattern.
* **finding**: a semantic fact discoverable by content similarity.
* **task**: working state (what's in progress, what's blocked).
* **reference**: a pointer to a document, URL, or command output.

### Trigger vocabulary

Each record carries a `triggers` array. Each trigger is a JSON object:

```json
{"type": "path", "pattern": "src/api/**/*.py"}
```

| Type | Matches against | Example |
|---|---|---|
| `path` | glob over file path in `tool_input` | `"src/**/*.py"` |
| `symbol` | code entity name in `tool_input` | `"SessionMiddleware"` |
| `semantic` | FTS5 or embedding similarity against `tool_input` + prompt text | `{"floor": 0.6}` |
| `event` | hook event name or tool name | `"pre_compact"`, `"apply_patch"` |
| `temporal` | not-before or cooldown window | `{"not_before": "2026-01-01"}` |

Conjunction within a trigger object, disjunction across objects. Path triggers
use `fnmatch`-style glob matching against the file path extracted from
`tool_input` (for Bash, parsed from the command; for apply_patch, parsed from
the patch header; for MCP tools, matched against the tool's file arguments).

### Fire ledger

A per-session in-memory table tracks which record IDs have been delivered in the
current context window. When a hook fires, it first checks the ledger; if the
record was already delivered and no compaction boundary has since occurred, the
fire is suppressed. The ledger resets on `SessionStart` with `source: compact`,
allowing re-injection after compaction.

### Budget discipline

Hook output is capped by `additionalContextLimit` (default 2500 tokens). The
injection pipeline ranks matching records by:

1. kind priority (directive > gotcha > task > finding > reference)
2. fire count (fewer prior fires = higher priority, to surface never-seen notes)
3. evidence strength (proven > partial > unknown)

The top records fitting the budget are included. Each record is prefixed with a
provenance tag:

```
[memory:gotcha, recorded by agent, verify against current code]
```

### Capture pipeline

Memory records are created through three channels:

1. **Agent-authored via MCP.** The `remember` tool accepts content, kind, and
   optional triggers. The MCP server assigns provenance `agent` and creates a
   new record. A `supersede` tool marks an existing record's `superseded_by`
   field.
2. **Analyzer-sourced.** The trajectory analyzer identifies repeated
   normalised tool calls (e.g. the same edit invoked 50 times). A batch script
   converts these into candidate gotcha or finding records, which a human
   reviews and commits as seeds.
3. **Human-authored via CLI.** A `codex-memory add` command wraps the SQLite
   insert, assigning provenance `human`. Human records skip the provenance
   warning prefix.

### Supersession

When a record is superseded (because the code changed and the fact no longer
holds), the `superseded_by` field points to the replacement. Injection never
returns a superseded record. If no replacement exists, the record's freshness
moves to `stale` and injection includes a warning tag. This is the mechanism
that differentiates structured memory from a vector store, which cannot filter
by lifecycle state.

## Privacy boundary

The plugin operates entirely within the target repository. The SQLite database
lives in `.codex/` (gitignored), and no record content is transmitted to any
external service. The MCP server is a stdio process with no network calls. This
satisfies the AGENTS.md rule: no information from one repository's memory leaks
into another.

## Relationship to the trajectory analyzer

The analyzer (`analyze_trajectories.py`) produces anonymized aggregate reports.
Those reports identify which normalized tool keys recur most often. A separate
offline step (not yet implemented) would map those keys back to concrete file
paths and commands *within the target repository* and propose memory records
for human review. The analyzer itself never writes to another repo's memory.

## Existing work and gap

| System | Session injection | Cue-triggered mid-session injection | Supersession | Cross-agent |
|---|---|---|---|---|
| engrim | Yes (bulk) | No | No | Yes |
| codex-honcho | Yes (bulk) | No | No | Yes |
| project-memory-plugin | Yes (context-reading order) | No | No | No |
| codex-project-memory | No (MCP pull only) | No | No | No |
| **This design** | **Yes (budgeted)** | **Yes (PreToolUse)** | **Yes** | **Yes (via MCP)** |

## References

* arXiv:2607.20972 — Delivery, Not Storage: Cue-Anchored Working Memory as a
  Harness Property for Coding Agents
* arXiv:2608.13662 — Ontology-Grounded Project Memory for Coding Agents
* arXiv:2608.04278 — EA-Graph: Artifact-Anchored Verification Memory for Coding
  Agents under Upstream Drift
* arXiv:2606.23459 — TriggerBench: Investigating Prospective Memory for LLMs
* arXiv:2608.16630 — The Working Set of a Coding Agent: Coherence Debt in
  Repository-Scale Tasks
