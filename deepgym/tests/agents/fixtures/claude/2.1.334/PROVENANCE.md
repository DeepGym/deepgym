# Provenance of the Claude Code 2.1.334 recordings

## Provenance of `stream.jsonl`

A recording of one completed Claude Code 2.1.334 run. It is not a schema sample.

- **Captured:** 2026-12-03, 03:48 UTC, in an E2B sandbox whose template has the pinned CLIs
  installed from npm. `claude --version` in that sandbox reported 2.1.334.
- **Run by:** `ClaudeCodeAgent` through `Session.run_cli`, as the unprivileged agent user in
  `/tmp/deepgym`, on the built-in `multi_turn/debug_fix` task files.
- **Command:**

  ```text
  claude --print --verbose --output-format stream-json --safe-mode --setting-sources ''
      --strict-mcp-config --no-session-persistence --dangerously-skip-permissions
      --model claude-opus-5-5 --effort max --disallowedTools WebSearch -- '<task>'
  ```

  with `CLAUDE_CODE_MAX_OUTPUT_TOKENS=128000` in its environment, from the agent's
  `anthropic_output_tokens`. The flags are the adapter's defaults; the session adds
  `--disallowedTools WebSearch` unless the environment sets `cli_web_search`.
- **Task:** "The file buggy.py in your current working directory has a bug: sum_evens does
  not return the sum of the even numbers. Fix buggy.py so that every test in test_buggy.py
  passes (run them with: python3 test_buggy.py). Change nothing else. When the tests pass,
  reply with one sentence that says what the bug was."
- **Outcome:** exit code 0 and 37 events, all of the CLI's output. The task's verifier then
  passed 5 of 5 tests.

### Sanitized

The same value always gets the same stand-in, so events still refer to each other.

- `session_id` and each event's `uuid` (38 ids): `00000000-0000-4000-8000-` plus a counter,
  in order of first appearance.
- `message.id` and `request_id` (5 of each) and the tool call ids (4, in `tool_use.id`,
  `tool_use_id` and `tool_result_meta[].id`): `msg_sanitized_NN`, `req_sanitized_NN` and
  `toolu_sanitized_NN`.
- The `signature` of the 3 thinking blocks, opaque strings of up to 10,672 characters:
  `sanitized-signature`.
- The file is written again from the parsed events as compact ASCII JSON, one event per
  line, with the key order kept. A character outside ASCII is a `\u` escape.

### Kept as recorded

Every event and key, every usage, cost and timing field, the timestamps, the model name,
the CLI's own lists of tools and commands, the commands the model ran with their output,
and all text. The stream held no credential: the key reached the CLI in its environment
only, and the run's trace was checked for it.

### What it shows that the schema sample did not

- 23 of the 37 events are `system` events with the subtype `thinking_tokens`.
- A thinking block arrives with an empty `thinking` text and a `signature`.
- The `init` event lists the 22 built-in tools the CLI started with. `WebSearch` is not
  among them: the command line disallows it.
- The `result` event reports thinking tokens in `usage.output_tokens_details` and per
  model in `modelUsage`. Its `total_cost_usd` (0.122984) equals the token counts times the
  model's list prices.

## Provenance of `rejected-request.jsonl` and `out-of-credit.jsonl`

Two recordings of what Claude Code 2.1.334 prints when the provider refuses a model call.
The CLI is the released one. The provider is not: a stand-in on the same machine answered
the CLI's requests, so no key was used and nothing was spent. They show how this release
words a refusal. They are not proof of what the provider sends.

- **Captured:** 2026-12-03, 04:47 UTC, on macOS, with the 2.1.334 release binary. Each
  stream names the release itself (`claude_code_version` in its `init` event).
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
- **The stand-in:** an HTTP server on 127.0.0.1 that speaks enough of the Messages API for
  one turn. What it was told to answer:
  - `rejected-request.jsonl`: the first model call gets HTTP 400 with the error type
    `invalid_request_error` and the message `anthropic-workspace-id header must be a valid
    workspace ID.` That message is what the provider gave a request with a made-up key and
    a made-up workspace id on 2026-12-02. This file replaces the recording of that run,
    which Claude Code 2.1.302 made.
  - `out-of-credit.jsonl`: the first model call gets a reply with one tool call (`Read` of
    `note.txt`). The next gets HTTP 400 with the error type `invalid_request_error` and the
    message `Your credit balance is too low to access the Anthropic API. Please go to
    Plans & Billing to upgrade or purchase credits.` That status, type and message were
    not captured from the provider for this recording.
- **Outcome:** exit code 1 both times, with 4 and 6 events, all of the CLI's output.

### Sanitized

- The work folder's path is `/tmp/deepgym`, the folder the sandbox recordings name.
- `session_id`, each event's `uuid` and the id of the message the CLI wrote itself are
  `00000000-0000-4000-8000-` plus a counter, in order of first appearance. The same value
  always gets the same stand-in.
- Each file is written again from the parsed events as compact ASCII JSON, one event per
  line, with the key order kept.

### Kept as recorded

Every event and key, every usage, cost and timing field, the timestamps, the CLI's own
lists of tools and commands, `messaging_socket_path` (a socket under `/tmp/cc-socks` named
by the process id) and all text. The ids `msg_spike_...` and `toolu_spike_0` are the
stand-in's own. The streams hold no credential and name no user or home folder.

### What they show

- A failed model call ends the run with two events: an `assistant` event the CLI wrote
  itself (its `model` is `<synthetic>` and `is_api_error_message` is true), then the
  `result`, with `is_error` true while `subtype` is still `success`.
- Both events carry `api_error_status` (400) and `api_error_type` (`invalid_request_error`,
  the type in the provider's body). The 2.1.302 recording had no `api_error_type`.
- Only the `assistant` event carries `error`, the CLI's own category of the failure. It is
  `unknown` for the rejected request and `billing_error` for the account with no credit,
  which the CLI words as `Credit balance is too low` in place of the provider's message.
- With no credit, the status and the type are the same as for any other bad request. The
  category is the one field that tells the two apart.

### What a run against the provider adds

A `request_id` on the `assistant` event, which the 2.1.302 recording had: the stand-in
sent none. In `init`, `served_by_anthropic` is false here, where the CLI was pointed at
another address.
