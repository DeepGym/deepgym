# Provenance of the subagent recordings

Three recordings of what Claude Code 2.1.334 prints when the model starts a subagent. The
CLI is the released one. The provider is not: a stand-in on the same machine answered the
CLI's requests, so no key was used and nothing was spent. They show the events and the
counters this release prints for such a run. They are not a run against the provider.

- **Captured:** 2026-12-03, 12:01 to 12:11 UTC, on macOS, with the 2.1.334 release binary.
  Each stream names the release itself (`claude_code_version` in its `init` event).
- **Command:**

  ```text
  claude --print --verbose --output-format stream-json --safe-mode --setting-sources ''
      --strict-mcp-config --no-session-persistence --model claude-opus-5-5 --effort max
      --disallowedTools WebSearch -- 'Read note.txt and say what it holds.'
  ```

  These are the adapter's flags without `--dangerously-skip-permissions`, which belongs in
  a sandbox, so `permissionMode` is `default` here. The environment held a made-up key in
  `ANTHROPIC_API_KEY`, `ANTHROPIC_BASE_URL` set to the stand-in,
  `CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK=1` (the runtime sets it for every Claude Code run),
  `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`, `DISABLE_TELEMETRY=1`, and an empty home and
  configuration folder. The work folder held one file, `note.txt`.
- **The stand-in:** an HTTP server on 127.0.0.1 that speaks enough of the Messages API for
  a few turns. It answers the main thread's first call with a call that starts a subagent
  and every later call with a line of text. Each reply it gives reports 10 input tokens,
  and 12 output tokens by its end. It writes down every request it gets. For `slow.jsonl`
  it sent the subagent's reply at once and the end of that reply six seconds later.

## What each run was told to answer

| File | The call that starts the subagent | Model calls | `result` events | Events |
|---|---|---|---|---|
| `background.jsonl` | A description, a prompt and a subagent type. It does not say where the subagent runs. | 4: three of the main thread, one of the subagent | 2 | 15 |
| `slow.jsonl` | The same. The subagent's one call stayed open for six seconds. | 4: three of the main thread, one of the subagent | 2 | 15 |
| `foreground.jsonl` | The same as the first, with `run_in_background` false. | 3: two of the main thread, one of the subagent | 1 | 10 |

## Sanitized

- The work folder's path is `/tmp/deepgym`, the folder the sandbox recordings name. The
  CLI also names a folder after that path with each slash written as a dash (where a
  subagent's output goes, under `/private/tmp/claude-501`): that name is `-tmp-deepgym`.
- `session_id`, each event's `uuid` and every other UUID are `00000000-0000-4000-8000-`
  plus a counter, in order of first appearance. The same value always gets the same
  stand-in.
- Each file is written again from the parsed events as compact ASCII JSON, one event per
  line, with the key order kept.

## Kept as recorded

Every event and key, every usage, cost and timing field, the timestamps, the task and run
ids, the CLI's own lists of tools and commands, `messaging_socket_path` (a socket under
`/tmp/cc-socks` named by the process id) and all text. The ids `msg_spike_...` and
`toolu_spike_0` are the stand-in's own. The streams hold no credential and name no user or
home folder.

## What they show

- **The CLI runs a subagent in the background unless the call says otherwise.** The
  description of the tool that the CLI sends to the model says agents run in the background
  by default. In `background.jsonl` the `task_started` event has `is_backgrounded` true, and
  `subagent_stats` in each result counts the call under `requested.unset` and
  `started_in_background`.
- **A background subagent gives the run a second turn.** The main thread ends its turn
  while the subagent works. The subagent's notice (`task_notification`) then starts a new
  turn with a second `init` event. The stream ends with a `result` for each turn:
  `num_turns` is 2 in the first and 1 in the second, and the second has `origin.kind`
  `task-notification`.
- **`usage` in a result is one turn of the main thread.** It is 20 input and 24 output
  tokens in the first result (two calls) and 10 and 12 in the second (one call). The
  subagent's call is in neither, and the first is below what the replies before it had
  already reported together (40 input tokens).
- **`modelUsage` and `total_cost_usd` are the run's.** Both results of `background.jsonl`
  have the same values: 40 input and 48 output tokens for `claude-opus-5-5`, which is all
  four calls. The stand-in's request log has the same four.
- **No result is printed while a background subagent is at work.** In `slow.jsonl` the main
  thread's first turn was over in under half a second (`duration_ms` 371 in its result)
  and the subagent's call ended six seconds later. Both results were written after that,
  in the same millisecond, with the same `modelUsage` as in `background.jsonl`.
- **A foreground subagent's reply is not printed.** `foreground.jsonl` has one turn and one
  `result`. Its `usage` is the main thread's two calls (20 and 24) and its `modelUsage` all
  three (30 and 36).
- **An `assistant` event has the counts its reply started with.** Each one here reports 1
  output token, where the reply ended with 12.

## What they do not show

- A run against the provider.
- A subagent that calls tools, more than one subagent, or a subagent of a subagent.
- A run whose calls went to more than one model. The test adds a second model to a
  recorded result.

## At a new pin

Record all three again with the new release. If the results of `background.jsonl` no longer
have `modelUsage`, or its values are no longer the same in both, or a result of `slow.jsonl`
is written before the subagent's call ends, the reader's source for a run's token totals
needs a new look.
