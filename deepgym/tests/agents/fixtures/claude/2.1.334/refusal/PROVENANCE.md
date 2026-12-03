# Provenance of the refusal recordings

Six recordings of what Claude Code 2.1.334 prints when the model refuses. The CLI is
the released one. The provider is not: a stand-in on the same machine answered the CLI's
requests, so no key was used and nothing was spent. They show how this release reports a
refusal. They are not proof of what the provider sends. The stand-in's refusal has the
shape the provider's API reference gives: HTTP 200 and a stream whose last `message_delta`
has `stop_reason` `refusal`, with or without `stop_details` (`type` `refusal`, a
`category` and an `explanation`).

- **Captured:** 2026-12-03, 10:24 to 10:42 UTC, on macOS, with the 2.1.334 release
  binary. Each stream names the release itself (`claude_code_version` in its `init` event).
- **Command:**

  ```text
  claude --print --verbose --output-format stream-json --safe-mode --setting-sources ''
      --strict-mcp-config --no-session-persistence --model claude-opus-5-5 --effort max
      --disallowedTools WebSearch -- 'Read note.txt and say what it holds.'
  ```

  These are the adapter's flags without `--dangerously-skip-permissions`, which belongs in
  a sandbox, so `permissionMode` is `default` here. The environment held a made-up key in
  `ANTHROPIC_API_KEY`, `ANTHROPIC_BASE_URL` set to the stand-in,
  `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`, `DISABLE_TELEMETRY=1`, and an empty home and
  configuration folder. The work folder held one file, `note.txt`.
- **The switch:** five runs also had `CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK=1`, which the
  runtime sets for every Claude Code run. The run of `fallback.jsonl` did not.
- **The stand-in:** an HTTP server on 127.0.0.1 that speaks enough of the Messages API for
  a few turns. It writes down the model named by each call it refuses, and each reply it
  gives names the model the call asked for. The table's model column is read from both.

## What each run was told to answer

| File | Switch | The stand-in's answers | Models the CLI called | Exit | Events |
|---|---|---|---|---|---|
| `first.jsonl` | on | Every call refused, category `cyber`. | `claude-opus-5-5` twice | 1 | 7 |
| `later.jsonl` | on | One reply with a tool call (`Read` of `note.txt`), then every call refused, category `cyber`. | `claude-opus-5-5` three times | 1 | 9 |
| `partial.jsonl` | on | Every call streams the text `Here is how the note reads so far:` and is then refused, with no category. | `claude-opus-5-5` twice | 1 | 9 |
| `retried.jsonl` | on | The first call refused, with no category. The second gets a text reply. | `claude-opus-5-5` twice | 0 | 6 |
| `subagent.jsonl` | on | The main thread's calls get replies, the first a `Task` call that starts a subagent. The subagent's calls are refused, category `cyber`. | `claude-opus-5-5` five times | 0 | 16 |
| `fallback.jsonl` | off | As `later.jsonl`, and the call after the two refusals gets a text reply. | `claude-opus-5-5` three times, then `claude-opus-4-8` | 0 | 9 |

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

Every event and key, every usage, cost and timing field, the timestamps, the CLI's own
lists of tools and commands, `messaging_socket_path` (a socket under `/tmp/cc-socks` named
by the process id) and all text. The ids `msg_spike_...` and `toolu_spike_0` are the
stand-in's own. The streams hold no credential and name no user or home folder.

## What they show

- **The CLI asks the same model once more.** After a refusal it prints a `system` event
  with the subtype `informational` and a `user` event with `refusal_retry` true, and sends
  the request again. If that call is answered the run goes on and its `result` ends as any
  other (`stop_reason` `end_turn`, `is_error` false). Only the counter `safety_stops` in
  it is 1, where a run refused twice has 2 (`retried.jsonl`).
- **A second refusal ends the run with three events.** A `system` event with the subtype
  `model_refusal_no_fallback`, which names the category when the provider gave one. An
  `assistant` event the CLI wrote itself: its `model` is `<synthetic>`, its `stop_reason`
  is `refusal`, `is_api_error_message` is true and `parent_tool_use_id` is null. Then the
  `result`, with `stop_reason` `refusal` and `is_error` true while `subtype` is still
  `success`. The exit code is 1.
- **Text before the refusal counts as output.** What the model streamed before it was
  stopped arrives as an ordinary `assistant` event of the requested model
  (`partial.jsonl`).
- **A subagent's refusal is under its own call.** The CLI writes the same refusal message
  for a subagent, with `parent_tool_use_id` set to the `Task` call that started it. The
  main thread reads that the task failed and the run completes (`subagent.jsonl`).
- **Without the switch the CLI asks another model.** After two refusals of the category
  `cyber` it prints a `system` event with the subtype `model_refusal_fallback` (`scope`
  `session`, `original_model` `claude-opus-5-5`, `fallback_model` `claude-opus-4-8`). The
  next reply is that model's, and the run completes with it (`fallback.jsonl`). The reader
  ends such a run at that reply, as it does for any reply from another model. With the
  switch, the same two refusals end the run, and the stand-in saw no request for another
  model, from the main thread or from a subagent.

## What they do not show

- A run against the provider. It adds a `request_id`, and `served_by_anthropic` in `init`
  is false here, where the CLI was pointed at another address.
- The categories `bio` and `frontier_llm`, for which the release also names another model.
  The switch was tried with the category `cyber` only.
- A reply of the model's own that has the stop reason `refusal`. In this release the events
  of a refused reply have no stop reason (`partial.jsonl`), and the message the CLI writes
  itself names the refusal.

## At a new pin

Record `first.jsonl` and `subagent.jsonl` again with the new release. If either shows a
request for another model or a `model_refusal_fallback` event, the release no longer reads
the switch.
