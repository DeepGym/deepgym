# Provenance of `stream.jsonl`

A recording of one completed Codex 0.173.0 run. It is not a schema sample. The two error
scenarios beside it (`retry-then-success.jsonl`, `terminal-provider-error.jsonl`) are still
derived from the source, as the README one folder up says.

- **Captured:** 2026-12-03, 03:52 UTC, in an E2B sandbox whose template has the pinned CLIs
  installed from npm. `codex --version` in that sandbox reported 0.173.0.
- **Run by:** `CodexAgent` through `Session.run_cli`, as the unprivileged agent user in
  `/tmp/deepgym`, on the built-in `multi_turn/debug_fix` task files.
- **Command:**

  ```text
  codex exec --json --ephemeral --ignore-user-config --skip-git-repo-check --color never
      --dangerously-bypass-approvals-and-sandbox --model gpt-6-astra
      --config 'web_search="disabled"' --config 'model_reasoning_effort="max"' -- '<task>'
  ```

  The flags are the adapter's defaults. The session adds the web search switch unless the
  environment sets `cli_web_search`, and the sandbox worker adds the effort: `max` is the
  highest level `codex debug models --bundled` lists for the model.
- **Task:** "The file buggy.py in your current working directory has a bug: sum_evens does
  not return the sum of the even numbers. Fix buggy.py so that every test in test_buggy.py
  passes (run them with: python3 test_buggy.py). Change nothing else. When the tests pass,
  reply with one sentence that says what the bug was."
- **Outcome:** exit code 0 and 17 events. The task's verifier then passed 5 of 5 tests.

## Sanitized

- `thread_id`: `00000000-0000-4000-8000-000000000001`.
- The file is written again from the parsed events as compact ASCII JSON, one event per
  line, with the key order kept. A character outside ASCII is a `\u` escape.

## Kept as recorded

Every event and key, the usage counts, the item ids (`item_0` to `item_7`), the commands
the model ran with their output, and all text. The stream held no credential: the key
reached the CLI in its environment only, and the run's trace was checked for it.

## Left out

The CLI also printed four lines that are not JSON events and are not in this file:
`Reading additional input from stdin...` and three `failed to refresh available models`
errors, each ending `Connection failed: error sending request`. The run completed all the
same.

## What it shows

- `turn.completed.usage` has both counts the source of the release defines:
  `cache_write_input_tokens` and `reasoning_output_tokens`. Cached and cache-write tokens
  are parts of `input_tokens` (56527 = 44717 + 11795 + 15).
- No event names the model that answered.
