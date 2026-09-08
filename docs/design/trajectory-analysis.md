# Trajectory analysis for proxy captures

## Goal

The proxy already records enough information to answer a different question from
“did this request work?”: what did the agent spend its time and context budget
doing? This design describes a local analyzer for the existing detailed log
format that surfaces high-level workflow friction:

* places where agents get stuck or loop;
* knowledge they repeatedly derive from scratch;
* context growth that is not matched by useful progress;
* repositories and tasks with the highest cost or friction.

The first version is intentionally read-only and stdlib-only.

## Status

A prototype lives at `analyze_trajectories.py`. It streams existing detailed
logs and emits anonymized summary or JSON reports:

```bash
uv run python analyze_trajectories.py log
uv run python analyze_trajectories.py log --format json
```

Reports use stable hashes for repository and session identifiers and omit raw
commands, prompts, paths, and tool output. The prototype should remain this way
unless a future opt-in mode has a clear operational need and privacy review.

## Related work

The signals in this design align with recent agent-evaluation work:

* **Tool learning stages.** Qu et al.’s *Tool Learning with Large Language
  Models: A Survey* (arXiv:2405.17935) frames tool use as task planning, tool
  selection, tool calling, and response generation. The analyzer treats
  friction in those stages as first-class evidence.
* **Process quality, not just outcomes.** *AgentLens* (arXiv:2605.12925) found
  that some successful SWE-agent runs still contain regression cycles, blind
  retries, missing verification, or temporally disordered work. This motivates
  analyzing trajectories even when the final task appears successful.
* **Redundant exploration and loops.** *When Agents go Astray* (arXiv:2509.02360)
  explicitly identifies redundant exploration, looping, and failure to stop as
  long-horizon SWE-agent inefficiencies.
* **Failure as a process.** *Failure as a Process* (arXiv:2607.09510) studies
  failure onset, evolution, and recovery in CLI coding-agent trajectories and
  reports that epistemic errors often start early and remain hidden until
  recovery becomes difficult.
* **Trace reduction and root causes.** *STRACE* (arXiv:2607.07702) argues that
  raw traces are redundant and heterogeneous, so optimization needs structured
  filtering and causal localization rather than naive truncation.
* **Prompt-cache-aware context.** *Don't Break the Cache*
  (arXiv:2601.06007) evaluates caching strategies for long-horizon agents and
  finds that keeping static context stable and dynamic content late can improve
  cost and latency.

## Inputs

The analyzer accepts a proxy log file or a directory of `*.log` files. It reads
the detailed log, not the human-oriented stdout stream. Detailed logs contain
separator-delimited request and response blocks, for example:

```text
-- REQUEST  [provider] HH:MM:SS.mmm ---
POST https://example.invalid/v1/responses
{
  ...
}

-- RESPONSE 200 [provider] HH:MM:SS.mmm (1234ms) ---
event: response.completed
data: {"type":"response.completed","response":{...}}
```

Because captures can contain very long lines and hundreds of megabytes of data,
the parser must stream line-by-line. It may retain only small per-turn and
aggregate records.

## Parsing model

A `Turn` begins at a `REQUEST` separator and includes the following
`RESPONSE` block. Unpaired or truncated final blocks are tolerated.

From requests the analyzer extracts, best-effort:

* provider, model, session ID, and static context size;
* user-visible task text;
* tool-call outputs already present in the accumulated `input` array;
* repository attribution from tool-call arguments.

From responses it extracts:

* HTTP status and upstream latency;
* SSE event payloads and the final `response.completed` object when available;
* token usage: input, cached input, output, and reasoning tokens;
* tool calls emitted by the model;
* whether the turn produced assistant prose or only tool calls.

Tool calls and outputs are deduplicated by call ID because later requests embed
the full prior history. This prevents an ever-growing transcript from inflating
event counts.

## Repository and task attribution

Repository attribution is derived from known project paths inside tool-call
arguments, especially `workdir`, `filePath`, `path`, and similar fields. A call
to `exec_command` with `/home/user/proj/foo` as its working directory is
attributed to `foo`. Calls without a discoverable repository are attributed to
`unknown`.

Each session is summarized by its first user message for internal grouping.
Reports redact this text and expose only aggregate metrics; display of task text
would require an explicit opt-in and privacy review.

## High-level signals

The prototype computes:

### Cost and latency

* turns, total upstream latency, median and p95 latency;
* input, output, reasoning, and cached-input token totals;
* cache-hit ratio by turn and session;
* context growth between turns.

### Stuckness

* repeated identical tool calls, especially with the same working directory and
  command;
* runs of tool-only turns with no assistant prose;
* repeated likely failures, such as tracebacks, command not found, missing
  files, or permission errors;
* repeated reads or searches of the same file, directory, or symbol.

### Re-derivation

Exact repetition is easy to identify. The prototype also normalizes a small
number of common tools so that incidental JSON argument formatting does not hide
repetition. For example, `exec_command` is keyed by command and working
directory, while the requested output token cap and yield timeout are ignored
for repetition purposes.

Repeated expensive reads are candidates for project memory, indexed context, or
smaller canonical documentation.

### Failure pressure

Likely failed tool outputs are classified by simple textual markers. This is
deliberately conservative; the goal is not forensic correctness, but discovery
of repeated operational friction.

## Output

`analyze_trajectories.py --format summary` prints a compact ranked report:

1. overall totals;
2. repositories ranked by cost and friction;
3. repeated tool calls;
4. candidate stuck loops;
5. likely failure markers;
6. session summaries with anonymized IDs and aggregate metrics.

`--format json` emits the same evidence in a machine-readable form for future
 dashboards or notebooks. The report never prints full request/response bodies,
 headers, credentials, or unbounded tool output.

## Prototype limitations

The first version favors useful approximations over a full semantic model:

* exact or lightly normalized repetition, rather than semantic equivalence;
* no cross-restart task linkage beyond proxy session ID;
* repository attribution is only as good as tool-call arguments;
* failure classification is heuristic;
* reasoning text is not reconstructed token-by-token.

Even so, the first run over existing captures should be sufficient to identify
the highest-value workflow and repository changes.
