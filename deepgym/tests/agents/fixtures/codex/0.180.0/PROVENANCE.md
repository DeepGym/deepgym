# Provenance of the Codex 0.180.0 recordings

Six recordings of what Codex 0.180.0 prints on a run, one of what it logs, and a part of its
bundled model catalog. The CLI is the released one. The provider is not: a stand-in answered
the CLI's requests, so no model ran, no provider's key was used and nothing was spent on one.
They show how this release prints a run and words a failure. They are not proof of what the
provider sends. The two error scenarios beside them (`retry-then-success.jsonl`,
`terminal-provider-error.jsonl`) are the 0.173.0 ones, unchanged and still derived from the
source, as the README one folder up says.

- **Captured:** 2026-12-26, all but `every-tool.jsonl` from 10:13 to 10:15 UTC on macOS, with
  the release from npm, whose `--version` reports `codex-cli 0.180.0`.
- **Command:**

  ```text
  codex exec --json --ephemeral --ignore-user-config --skip-git-repo-check --color never
      --disable statsig_gates --model gpt-6.3-astra
      --config 'shell_environment_policy.exclude=["RUST_LOG"]'
      -c 'model_provider="fake"' -c '<provider>' -c check_for_update_on_startup=false
      --web-search disabled --effort max --config model_context_window=872000
      -- 'Read note.txt and say what it holds.'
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
  loopback to a proxy that forwards nothing. The work folder held `note.txt`.
- **The stand-in:** an HTTP server on 127.0.0.1 that speaks enough of the Responses API
  for one turn, the one of the 0.177.4 recordings. A first model request gets one call of the
  shell tool the request offers, running `cat note.txt`, and the next a one-line reply. Each
  reply reports 1200 input tokens, 1000 of them cached, and 40 output tokens, 30 of them
  reasoning, and has the response header `openai-model: gpt-6.3-astra`. A refusal has the
  header `x-request-id: req_fake_refusal`. What it was told to answer:
  - `stream.jsonl`: as above, two model requests.
  - `rejected-key.jsonl`: every model request, the websocket handshake included, gets HTTP
    401 with the error type `invalid_request_error` and the code `invalid_api_key`.
  - `out-of-quota.jsonl`: every model request after the first gets HTTP 429 with the error
    type and code `insufficient_quota`.
  - `plan-used-up.jsonl`: every model request after the first gets HTTP 429 with the error
    type `usage_limit_reached` and the plan type `pro`.
  - `server-error.jsonl`: every model request after the first gets HTTP 500 with the error
    type and code `server_error`.

  None of these statuses, types, codes or messages was captured from the provider for these
  recordings.
- **Outcome:** exit code 0 with 8 events for `stream.jsonl`, and exit code 1 with 14, 8, 8
  and 13 events for the four failures. Every request body asked for the effort `max`.

### `every-tool.jsonl`

One run of `CodexAgent` in an E2B sandbox, on 2026-12-26 at 10:08 UTC, with the command line
DeepGym starts, `--dangerously-bypass-approvals-and-sandbox` included, and the host relay. The
relay's upstream was a second stand-in, whose replies are a script: one call for each tool the
requests offer, one per reply, in this order.

1. `send_message_to_user_async`, `request_user_input_async`, `list_agent_models`, `clock.sleep`.
2. The code tool `exec` with a patch that adds a file, then with a command that exits with 3,
   then with a look at an image.
3. `spawn_agent`, `wait_agent`, `list_agents`, `send_message`, `followup_task`, `wait_agent`,
   `interrupt_agent`. The agent it starts answers each request with one word.
4. `exec` with a command that takes longer than the call waits, and `wait` for it.
5. A tool that does not exist, and a last message.

`codex/0.177.4/every-tool.jsonl` is the same script on that release, a minute later, in a
sandbox of its own, with DeepGym as it was when 0.177.4 was pinned. Both runs ended with exit
code 0 after 20 model requests.

### Sanitized

- `thread_id` and the thread ids in items, and in the log the thread, turn, preparation and
  submission ids: `00000000-0000-4000-8000-` plus a counter, in order of first appearance.
- Each stream is written again from the parsed events as compact ASCII JSON, one event per
  line, with the key order kept. A character outside ASCII is a `\u` escape.

### Kept as recorded

Every event and key, the item ids, the commands with their output, the usage counts and all
text, which includes the stand-in's address and request id. A command is the shell the CLI
found (`/bin/zsh -lc 'cat note.txt'` on macOS). The streams hold no credential and name no user
or home folder.

### Left out

What the CLI printed outside its event stream, other than what `served-model.log` keeps:
`Reading additional input from stdin. Close stdin to start the turn.`, a warning that the empty
`CODEX_HOME` lies under the system's temporary folder, and a warning that the thread asks a
human for approval, which `--dangerously-bypass-approvals-and-sandbox` turns off (the sandbox
run printed neither warning). With the adapter's `RUST_LOG` each failed run also logged a
`Turn error:` line with the failure's message, and the run of `rejected-key.jsonl` seven
`failed to connect to Responses WebSocket` errors and a warning that its websocket prewarm
failed. The CLI also tried to reach `github.com`, `api.github.com`, `chatgpt.com` and
`ab.chatgpt.com` through the proxy, which refused each; the runs went on.

### `served-model.log`

The lines of its own log that Codex printed on the run of `stream.jsonl`: a `server reported
model gpt-6.3-astra (matches requested model)` line for each of the two model calls, from the
stand-in's `openai-model` header, a `step_preparation_us` line before each, which is new since
0.177.4, and the line it logs when it shuts down. Timestamps as recorded.

### `catalog.json`

The `gpt-6.3-astra` entry of what `codex debug models --bundled` printed with this release,
in the same shape, with the four keys the supervisor reads (`slug`, `context_window`,
`max_context_window` and `supported_reasoning_levels`) as printed. The whole catalog is byte
for byte the one 0.177.4 prints.

### What they show

- New items, which 0.178.0 brought (`codex-rs/exec/src/exec_events.rs`). `tool_call` names a
  tool and nothing else: `exec` around the commands, patches and images a script of the
  model's asks for, a message tool beside the message it sent, and each call 0.177.4 printed
  nothing of. `sub_agent_activity` says that an agent was written to, interrupted or done. In
  `every-tool.jsonl` they are 17 of the 26 completed items. The other nine are the nine that
  0.177.4 printed, in the same order and with the same content but for their ids.
- Not recorded: `hook_prompt` and `function_call_output`, which the same source defines as a
  hook's prompt and a result supplied to the thread, and the new names in `collab_tool_call`.
- A warning is still an `error` item, now with `"severity": "warning"`. The notice of a
  reroute has none, in the source.
- `turn.completed.usage` adds up the main thread's replies as before: 2400 input, 2000 cached,
  80 output and 60 reasoning tokens for `stream.jsonl`. In both runs of every tool the two
  requests of the agent that was started are not in it.
- The failures read as they did from 0.177.4, with the same events and messages but for the
  items above. As there, a refused websocket handshake says `Unknown error` now and then.
- No event names the model. Only the log does.
