# Provenance of the Codex 0.173.0 recordings

## Provenance of `stream.jsonl`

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

### Sanitized

- `thread_id`: `00000000-0000-4000-8000-000000000001`.
- The file is written again from the parsed events as compact ASCII JSON, one event per
  line, with the key order kept. A character outside ASCII is a `\u` escape.

### Kept as recorded

Every event and key, the usage counts, the item ids (`item_0` to `item_7`), the commands
the model ran with their output, and all text. The stream held no credential: the key
reached the CLI in its environment only, and the run's trace was checked for it.

### Left out

The CLI also printed four lines that are not JSON events and are not in this file:
`Reading additional input from stdin...` and three `failed to refresh available models`
errors, each ending `Connection failed: error sending request`. The run completed all the
same.

### What it shows

- `turn.completed.usage` has both counts the source of the release defines:
  `cache_write_input_tokens` and `reasoning_output_tokens`. Cached and cache-write tokens
  are parts of `input_tokens` (56527 = 44717 + 11795 + 15).
- No event names the model that answered.

## Provenance of `rejected-key.jsonl`, `out-of-quota.jsonl` and `server-error.jsonl`

Three recordings of what Codex 0.173.0 prints when the provider refuses a model call or
fails at one. The CLI is the released one. The provider is not: a stand-in on the same
machine answered the CLI's requests, so no key was used and nothing was spent. They show
how this release words such a failure. They are not proof of what the provider sends.

- **Captured:** 2026-12-03 on macOS, at 04:48 UTC, and `server-error.jsonl` at 05:32 UTC.
  The CLI ran as `npx -y @openai/codex@0.173.0`, whose `--version` reports
  `codex-cli 0.173.0`.
- **Command:**

  ```text
  codex exec --json --ephemeral --ignore-user-config --skip-git-repo-check --color never
      --model gpt-6-astra --config 'web_search="disabled"'
      --config 'model_reasoning_effort="max"' -c 'model_provider="fake"' -c '<provider>'
      -c check_for_update_on_startup=false -- 'Read note.txt and say what it holds.'
  ```

  where `<provider>` is one setting with no spaces in it:

  ```text
  model_providers.fake={name="fake",base_url="http://127.0.0.1:<port>/v1",
  wire_api="responses",env_key="CODEX_API_KEY"}
  ```

  These are the adapter's flags without `--dangerously-bypass-approvals-and-sandbox`, which
  belongs in a sandbox, and with three settings of the recording's own: two that point the
  CLI at the stand-in and one that stops its update check. For `rejected-key.jsonl` the
  provider entry also had `supports_websockets=true`, so the CLI tried a websocket first,
  as it does with the provider. The environment held a made-up key in `CODEX_API_KEY`, an
  empty `HOME` and `CODEX_HOME`, and proxy settings that send anything but loopback to a
  closed port. The work folder held one file, `note.txt`.
- **The stand-in:** an HTTP server on 127.0.0.1 that speaks enough of the Responses API
  for one turn. What it was told to answer:
  - `rejected-key.jsonl`: every model request, the websocket handshake included, gets
    HTTP 401 with the error type `invalid_request_error`, the code `invalid_api_key` and
    the message `Incorrect API key provided: sk-proj-****fake. You can find your API key
    at https://platform.openai.com/account/api-keys.` That message is what the provider
    gave a made-up key in the recording this file replaces, which Codex 0.172.0 made.
  - `out-of-quota.jsonl`: the first model request gets a reply with one command
    (`cat note.txt`). The next gets HTTP 429 with the error type and code
    `insufficient_quota`. That status, type and code were not captured from the provider
    for this recording.
  - `server-error.jsonl`: the first model request gets the same reply with one command.
    Every later one gets HTTP 500 with the error type and code `server_error` and the
    message `The server had an error while processing your request.` None of the four was
    captured from the provider for this recording.
- **Outcome:** exit code 1 each time, with 14, 6 and 11 events.

### Sanitized

- `thread_id`: `00000000-0000-4000-8000-000000000001`.
- Each file is written again from the parsed events as compact ASCII JSON, one event per
  line, with the key order kept.

### Kept as recorded

Every event and key, the item ids, the command with its output, and all text, which
includes the stand-in's address (`127.0.0.1:62499`) and request id (`req_fake_refusal`).
The key in the 401 message is the provider's own masked form of a made-up key. The
streams hold no credential and name no user or home folder.

### Left out

Lines the CLI printed outside its event stream: `Reading additional input from stdin...`
in all three runs, and seven `failed to connect to Responses WebSocket` log lines in the
run for `rejected-key.jsonl`.

### What they show

- `turn.failed.error` has `message` and nothing else, so the message is all a reader has.
- A refused key: four `error` events for the websocket (`Reconnecting... 2/5` to `5/5`),
  an `item.completed` of type `error` that says the CLI falls back to HTTPS, five more
  `Reconnecting...` errors, then an `error` and `turn.failed`, each with a message that
  starts with `unexpected status 401 Unauthorized:`.
- An account out of quota, after one completed command: an `error` and `turn.failed` with
  the CLI's own sentence, `Quota exceeded. Check your plan and billing details.`, in place
  of the provider's message. It names no status and no code, and the CLI does not retry.
- A server error, after one completed command: five `error` events (`Reconnecting... 1/5`
  to `5/5`), then an `error` and `turn.failed` with another sentence of the CLI's own,
  `We’re currently experiencing high demand, which may cause temporary errors.` It names
  no status and no code either. Its apostrophe is the typographic one (U+2019), which the
  file holds as an ASCII escape.

### What a run against the provider adds

The provider's own addresses in the message, and after the request id the parts
`cf-ray`, `auth error` and `auth error code`, which the 0.172.0 recording of the refused
key had. The stand-in sent none of the headers they come from.
