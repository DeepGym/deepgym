# Provenance of the Claude Code 2.1.352 recordings

Three recordings of what Claude Code 2.1.352 prints on a run. The CLI is the released one.
The provider is not: a stand-in on the same machine answered the CLI's requests, so no key
was used, no model ran and nothing was spent. They show how this release prints a run and
words a refusal. They are not proof of what the provider sends.

- **Captured:** 2026-12-17, from 21:58 to 21:59 UTC, on macOS, with the release binary from
  npm. Each stream names the release itself (`claude_code_version` in its `init` event).
- **Command:**

  ```text
  claude --print --verbose --output-format stream-json --safe-mode --setting-sources ''
      --strict-mcp-config --no-session-persistence --model claude-opus-5-5 --effort max
      --disallowedTools WebSearch -- 'Read note.txt and say what it holds.'
  ```

  These are the adapter's flags without `--dangerously-skip-permissions`, which belongs in a
  sandbox, so `permissionMode` is `default` here, and with the session's web search switch.
  The environment held a made-up key in `ANTHROPIC_API_KEY`, `ANTHROPIC_BASE_URL` set to the
  stand-in, `CLAUDE_CODE_DISABLE_REFUSAL_FALLBACK=1` as the session sets it,
  `CLAUDE_CODE_DISABLE_NONESSENTIAL_TRAFFIC=1`, `DISABLE_TELEMETRY=1`,
  `DISABLE_AUTOUPDATER=1`, `CLAUDE_CODE_DISABLE_OFFICIAL_MARKETPLACE_AUTOINSTALL=1`, an empty
  home and configuration folder, `git` and `ssh` stand-ins that fail first on `PATH`, and
  proxy settings that send anything but loopback to a proxy that forwards nothing. The work
  folder held one file, `note.txt`.
- **The stand-in:** an HTTP server on 127.0.0.1 that speaks enough of the Messages API for
  one turn. A first model call gets one `Read` of `note.txt`, and the next a one-line reply.
  Each reply reports 12 input tokens, 2400 written to the cache, 9600 read from it and 48
  output tokens. What it was told to answer:
  - `stream.jsonl`: as above, two model calls.
  - `rejected-request.jsonl`: every model call gets HTTP 400 with the error type
    `invalid_request_error` and the message `anthropic-workspace-id header must be a valid
    workspace ID.`, the provider's words for a made-up workspace id on 2026-12-02. The CLI
    made 4 calls. With only its first call refused, it went on and completed, as 2.1.334
    did against the same stand-in.
  - `out-of-credit.jsonl`: the second model call gets HTTP 400 with the error type
    `invalid_request_error` and the message `Your credit balance is too low to access the
    Anthropic API. Please go to Plans & Billing to upgrade or purchase credits.` That status,
    type and message were not captured from the provider for this recording.
- **Outcome:** exit code 0 with 6 events for `stream.jsonl`, and exit code 1 with 4 and 6
  events for the two refusals, all of the CLI's output.

### Sanitized

- The work folder's path is `/tmp/deepgym`, the folder the sandbox recordings name.
- `session_id`, each event's `uuid` and the id of the message the CLI wrote itself are
  `00000000-0000-4000-8000-` plus a counter, in order of first appearance. The same value
  always gets the same stand-in.
- Each file is written again from the parsed events as compact ASCII JSON, one event per
  line, with the key order kept.

### Kept as recorded

Every event and key, every usage, cost and timing field, the timestamps, the CLI's own lists
of tools and commands, `messaging_socket_path` and all text. The ids `msg_standin_...` and
`toolu_standin_...` are the stand-in's own. The streams hold no credential and name no user
or home folder.

### What they show

- The same shapes as 2.1.334: a failed model call ends the run with an `assistant` event the
  CLI wrote itself (model `<synthetic>`), then the `result`, both with `api_error_status`
  400 and `api_error_type` `invalid_request_error`. The `assistant` event's `error` is
  `unknown` for the rejected request and `billing_error` for the account with no credit,
  which the CLI words as `Credit balance is too low`.
- The `result` of the completed run adds up both replies' token counts, cache counts
  included, and reports a `total_cost_usd`.
