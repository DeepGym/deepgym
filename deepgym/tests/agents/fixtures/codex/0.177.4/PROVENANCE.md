# Provenance of the Codex 0.177.4 recordings

Four recordings of what Codex 0.177.4 prints on a run, one of what it logs, and a part of
its bundled model catalog. The CLI is the released one. The provider is not: a stand-in on
the same machine answered the CLI's requests, so no key was used, no model ran and nothing
was spent. They show how this release prints a run and words a failure. They are not proof
of what the provider sends. The two error scenarios beside them (`retry-then-success.jsonl`,
`terminal-provider-error.jsonl`) are the 0.173.0 ones, unchanged and still derived from the
source, as the README one folder up says. `every-tool.jsonl` was recorded later, on
2026-12-26, for a comparison with 0.180.0: `codex/0.180.0/PROVENANCE.md` says how.

- **Captured:** 2026-12-17, from 22:17 to 22:19 UTC, on macOS, with the release from npm,
  whose `--version` reports `codex-cli 0.177.4`.
- **Command:**

  ```text
  codex exec --json --ephemeral --ignore-user-config --skip-git-repo-check --color never
      --model gpt-6.3-astra --config 'shell_environment_policy.exclude=["RUST_LOG"]'
      -c 'model_provider="fake"' -c '<provider>' -c check_for_update_on_startup=false
      --config 'web_search="disabled"' --config 'model_reasoning_effort="max"'
      --config model_context_window=872000 -- 'Read note.txt and say what it holds.'
  ```

  where `<provider>` is one setting with no spaces in it:

  ```text
  model_providers.fake={name="fake",base_url="http://127.0.0.1:<port>/v1",
  wire_api="responses",env_key="CODEX_API_KEY"}
  ```

  This is the command line DeepGym starts, less `--dangerously-bypass-approvals-and-sandbox`,
  which belongs in a sandbox: the adapter's flags, the web search switch the session adds,
  and the effort and context window the supervisor's own code chose from this CLI's catalog.
  Three settings are the recording's own, where a host relay's would go: two point the CLI
  at the stand-in and one stops its update check. For `rejected-key.jsonl` the provider
  entry also had `supports_websockets=true`, so the CLI tried a websocket first, as it does
  with the provider. The environment held a made-up key in `CODEX_API_KEY`, the adapter's
  `RUST_LOG`, an empty `HOME` and `CODEX_HOME`, and proxy settings that send anything but
  loopback to a proxy that forwards nothing. The work folder held one file, `note.txt`.
- **The stand-in:** an HTTP server on 127.0.0.1 that speaks enough of the Responses API
  for one turn. A first model request gets one call of the shell tool the request offers,
  running `cat note.txt`, and the next a one-line reply. Each reply reports 1200 input
  tokens, 1000 of them cached, and 40 output tokens, 30 of them reasoning, and has the
  response header `openai-model: gpt-6.3-astra`. A refusal has the header
  `x-request-id: req_fake_refusal`. What it was told to answer:
  - `stream.jsonl`: as above, two model requests.
  - `rejected-key.jsonl`: every model request, the websocket handshake included, gets HTTP
    401 with the error type `invalid_request_error`, the code `invalid_api_key` and the
    message the stand-in of the 0.173.0 recording sent.
  - `out-of-quota.jsonl`: every model request after the first gets HTTP 429 with the error
    type and code `insufficient_quota`.
  - `server-error.jsonl`: every model request after the first gets HTTP 500 with the error
    type and code `server_error` and the message `The server had an error while processing
    your request.`

  None of these statuses, types, codes or messages was captured from the provider for these
  recordings.
- **Outcome:** exit code 0 with 6 events for `stream.jsonl`, and exit code 1 with 14, 6 and
  11 events for the three failures. Every request body asked for the effort `max`.

### Sanitized

- `thread_id`, and in the log the thread and submission ids: `00000000-0000-4000-8000-` plus
  a counter, in order of first appearance.
- Each stream is written again from the parsed events as compact ASCII JSON, one event per
  line, with the key order kept. A character outside ASCII is a `\u` escape.

### Kept as recorded

Every event and key, the item ids, the command with its output, the usage counts and all
text, which includes the stand-in's address and request id. The command is the shell the
CLI found on macOS (`/bin/zsh -lc 'cat note.txt'`). The streams hold no credential and name
no user or home folder.

### Left out

What the CLI printed outside its event stream, other than what `served-model.log` keeps:
`Reading additional input from stdin...`, a warning that the empty `CODEX_HOME` lies under
the system's temporary folder, and a warning that the thread asks a human for approval,
which `--dangerously-bypass-approvals-and-sandbox` turns off. With the adapter's `RUST_LOG`
each failed run also logged a `Turn error:` line with the failure's message, and the run of
`rejected-key.jsonl` seven `failed to connect to Responses WebSocket` errors and a warning
that its websocket prewarm failed. The CLI also tried to reach `github.com`,
`api.github.com`, `chatgpt.com` and `ab.chatgpt.com` through the proxy, which refused each;
the runs went on.

### `served-model.log`

The lines of its own log that Codex printed on the run of `stream.jsonl`: a `server reported
model gpt-6.3-astra (matches requested model)` line for each of the two model calls, from
the stand-in's `openai-model` header, and the line it logs when it shuts down. Timestamps as
recorded.

### `catalog.json`

The `gpt-6.3-astra` entry of what `codex debug models --bundled` printed with this release,
in the same shape, with the four keys the supervisor reads (`slug`, `context_window`,
`max_context_window` and `supported_reasoning_levels`) as printed. The whole entry has 40
keys, 86,708 bytes as compact JSON with its instructions to the model; the supervisor reads
no other key.

### What they show

- The same kinds of event as 0.173.0. `codex-rs/exec/src/exec_events.rs` at
  `rust-v0.177.4` adds an optional `phase` to an agent message (absent here) and names a web
  search item's id `call_id`; the two error scenarios hold neither, and
  `event_processor_with_jsonl_output.rs` changed only for subagent and final-message events.
- `turn.completed.usage` adds up the two replies: 2400 input, 2000 cached, 80 output and 60
  reasoning tokens, and `cache_write_input_tokens` 0.
- The three failures read as they did from 0.173.0, with the same events and messages. In a
  first recording of the refused key, made the same way about 20 minutes earlier, two of
  the websocket refusals said `Unknown error` in place of the stand-in's message: the CLI
  does not always read the body of a refused handshake. Its `turn.failed` was the same.
- No event names the model. Only the log does.
- The catalog gives `gpt-6.3-astra` the level `persistent`, which no model in 0.173.0's
  catalog has, and a context window of 272,000 tokens that can be raised to 872,000.
  0.173.0's catalog has no `gpt-6.3-astra`.
