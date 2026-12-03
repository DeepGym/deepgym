# Provenance of `stream.jsonl`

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

## Sanitized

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

## Kept as recorded

Every event and key, every usage, cost and timing field, the timestamps, the model name,
the CLI's own lists of tools and commands, the commands the model ran with their output,
and all text. The stream held no credential: the key reached the CLI in its environment
only, and the run's trace was checked for it.

## What it shows that the schema sample did not

- 23 of the 37 events are `system` events with the subtype `thinking_tokens`.
- A thinking block arrives with an empty `thinking` text and a `signature`.
- The `init` event lists the 22 built-in tools the CLI started with. `WebSearch` is not
  among them: the command line disallows it.
- The `result` event reports thinking tokens in `usage.output_tokens_details` and per
  model in `modelUsage`. Its `total_cost_usd` (0.122984) equals the token counts times the
  model's list prices.
