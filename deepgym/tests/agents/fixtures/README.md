Version compatibility streams live at `<command>/<version>/stream.jsonl`. Tests
resolve the command and version through `deepgym.agents.SUPPORTED_CLIS`; a version
bump fails until its fixture exists. The streams of the two pinned releases,
`claude/2.1.352/stream.jsonl` and `codex/0.180.0/stream.jsonl`, are sanitized
recordings of one completed run each, made against a stand-in for the
provider, with no model. The `PROVENANCE.md` beside each gives the command, the capture
date and what was sanitized. The separate
`claude.jsonl` and `codex.jsonl` schema samples remain fixed inputs for detailed
accounting and malformed-event unit tests, so new recordings need not reproduce
their particular token counts, identifiers, or text.

`claude.jsonl`, `codex.jsonl` and the two Codex error scenarios are hand-authored
from the documented CLI event shapes and published reference parser schemas. They are
**schema-derived fixtures**, not captured model runs. No SDK or provider API is used
to replay any fixture. A recording covers the one release and the one kind of run it
was made from: a new release needs its own before end-to-end compatibility is claimed.

- `claude/*/stream.jsonl`: stream-json assistant/tool/result lifecycle, cumulative usage.
- `codex/*/stream.jsonl`: exec --json command/message/task lifecycle, cached input usage.

For an upgrade, record a harmless completed task from the pinned CLI in an
authorized environment, including a tool call, final response, and token usage.
Sanitize credentials, user paths, and identifiers without changing event shape or
usage fields. Add a provenance note beside the fixture with the command, capture
date, and sanitizations. Never relabel a schema-derived sample as a recording.
The compatibility parser check accepts any completed task with nonempty final
text and reported output-token usage. Run `python -m pytest tests/agents -q` with the new
release installed: some of these tests start it.

Commands in these samples must only be preserved as nested observations. Tests
fail if an adapter tries to execute them again through `Session.step`.

## Refused accounts (2026-12-03)

What the two pinned CLIs print when the provider refuses a model call because the account
is out of credit or over a spend limit. Each CLI ran with a made-up key against a stand-in
for the provider on the same machine, so the left column is what the stand-in was told to
send, not something captured from a provider. Each row ran as the first model call and
again after one tool call, and the CLI printed the same both times. Two ran once: the
workspace limit after a tool call, the 402 from Codex as the first call.

| The stand-in sent | The CLI printed |
| --- | --- |
| Claude Code 2.1.334 | |
| 400 `invalid_request_error`, `Your credit balance is too low ...` | `error: "billing_error"` on the `assistant` event the CLI writes itself, with the text `Credit balance is too low`. The `result` has `api_error_status` 400 and no category. |
| 400 `invalid_request_error`, `You have reached your specified API usage limits. ...`, also with `workspace API usage limits` | `error: "unknown"`, status 400, and `API Error: 400` then the message as sent |
| 402 `billing_error` | `error: "unknown"`, `api_error_status` 402 |
| Codex 0.173.0 | |
| 429, type and code `insufficient_quota` | `turn.failed` with the message `Quota exceeded. Check your plan and billing details.`: no status, no code |
| 429, code `project_spend_limit_exceeded` | `Your API project has reached its spend limit.` |
| 400, code `billing_hard_limit_reached` | the body as sent, and nothing else |
| 402 | `unexpected status 402 Payment Required: ...` |

Three controls ran the same way. A 400 for a bad request has the same status, type and
category from Claude Code as the spend limit, and from Codex it is again the body alone. A
429 with another code from Codex is `exceeded retry limit, last status: 429 ...`.

Read in the Codex source at `rust-v0.173.0`, not run, with paths under `codex-rs/`:
`exec/src/exec_events.rs` gives a failed turn a `message` only;
`codex-api/src/api_bridge.rs` turns an HTTP 400 into its body, and a 429 of type
`insufficient_quota` into the quota error; `codex-api/src/error.rs` names the spend limit
codes for a key, a project and an organization; `protocol/src/error.rs` holds both
sentences. The code `billing_hard_limit_reached` is one users report with an HTTP 400. The
provider pages read for this do not list it.

`claude/2.1.334/out-of-credit.jsonl` and `codex/0.173.0/out-of-quota.jsonl` are two of
these runs, and the `PROVENANCE.md` beside each says how it was made. So the note of
2026-10-18 below, that a failure with a message only is never read as the provider's, no
longer holds for the messages above, for one that starts with an HTTP status, or for the
three sentences of the next section. A body alone is read as the HTTP 400 it came with.

## The provider's own failures (2026-12-03)

The same stand-in, answering as a provider that fails. Claude Code keeps the status.
Codex words three of these in a sentence of its own, with no status.

| The stand-in sent | The CLI printed |
| --- | --- |
| Codex 0.173.0 | |
| 500 `server_error`, as the first call and again after one tool call | five `Reconnecting... n/5` errors, then `We’re currently experiencing high demand, which may cause temporary errors.` |
| 503 with no code, after one tool call | five reconnects, then `unexpected status 503 Service Unavailable: ...` |
| 503, code `server_is_overloaded`, after one tool call | `Selected model is at capacity. Please try a different model.`, with no retry |
| 503, code `slow_down`, after one tool call | five reconnects, then `rate limit exceeded: ` and the message as sent |
| 404, code `model_not_found`, as the first call | the message as sent and nothing else, with no retry |
| Claude Code 2.1.334 | |
| 500 `api_error`, after one tool call | `api_error_status` 500 and `error: "server_error"`, after about three minutes of its own retries |
| 529 `overloaded_error`, after one tool call | `api_error_status` 529 and `error: "server_error"` |

The 500 sentence has a typographic apostrophe (U+2019). `codex-api/src/api_bridge.rs` at
`rust-v0.173.0` gives a rate limit inside a stream the same `rate limit exceeded: ` words,
which was read and not run. The messages the stand-in sent are made up, the 404 one
included: a model the provider does not know has no words of the CLI's own to read, so
such a run is still scored.

`codex/0.173.0/server-error.jsonl` is the 500 after one tool call.

## Codex 0.180.0 (2026-12-26)

The pin moved from Codex 0.177.4. This was checked without a model call:

- `codex/0.180.0/` has a new recording of each run 0.177.4 has, of a used-up ChatGPT plan
  (`plan-used-up.jsonl`), and of a run that calls every tool the CLI offers
  (`every-tool.jsonl`). 0.177.4 has the last one too, from the same script, so
  `tests/agents/test_cli_codex_turns.py` can hold the two against each other.
- Since 0.178.0 `exec --json` prints items that name what was done and nothing else
  (`tool_call`, `sub_agent_activity`): the run of every tool has 26 completed items, and 9 of
  them are all that 0.177.4 prints. Everything else kept its shape, but for a `severity` on a
  warning.
- `codex exec --help` lists every flag the adapter passes, now with `--effort`,
  `--web-search` and `--disable`. The first two replace a `--config` setting whose use this
  release calls deprecated.
- `tests/agents/test_cli_codex_request.py` starts the installed release with the adapter's
  command line and reads its first request: the effort, the approval policy, no web tool.
- The bundled model catalog is byte for byte the one of 0.177.4.

The two Codex error scenarios moved over unchanged, still schema-derived.

## Claude Code 2.1.352 and Codex 0.177.4 (2026-12-18)

The pins moved from Claude Code 2.1.334 and Codex 0.173.0. This was checked without a
model call:

- `claude --help` of 2.1.352 and `codex exec --help` of 0.177.4, both installed from npm,
  list every flag the adapters pass (`test_installed_cli_supports_adapter_flags` passes for
  both).
- `codex debug models --bundled` on 0.177.4 gives `gpt-6.3-astra` a level `persistent`,
  which the effort resolver now ranks last, and 0.173.0's catalog has no `gpt-6.3-astra`.
  `codex/0.177.4/catalog.json` keeps the keys of that entry the supervisor reads.
- `codex-rs/exec/src/exec_events.rs` at `rust-v0.177.4` adds an optional `phase` to an
  agent message and names a web search item's id `call_id`. No sample here has either.

Each pinned release has new recordings, made against a stand-in for the provider with no
model: a completed run (`stream.jsonl`) and failed ones, `rejected-key.jsonl`,
`out-of-quota.jsonl` and `server-error.jsonl` for Codex, `rejected-request.jsonl` and
`out-of-credit.jsonl` for Claude Code. `codex/0.177.4/served-model.log` holds the lines of
its own log in which Codex names the model that answered. The `PROVENANCE.md` beside them
says how each was made. The two Codex error scenarios moved over unchanged, still
schema-derived. The subagent and refusal recordings stay in `claude/2.1.334/`, where their
tests read them: they were not made again with 2.1.352.

## Claude Code 2.1.334 and Codex 0.173.0 (2026-12-03)

The pins moved from Claude Code 2.1.302 and Codex 0.172.0. This was checked without a
model call:

- `claude --help` of an installed 2.1.334 and `codex exec --help` of 0.173.0 (run with
  `npx`, not installed) list every flag the adapters pass
  (`test_installed_cli_supports_adapter_flags` passes for both).
- `codex debug models --bundled` on 0.173.0 still prints the catalog the effort resolver
  reads, and every reasoning level in it is one the resolver ranks.
- `codex-rs/exec/src/exec_events.rs` and `event_processor_with_jsonl_output.rs` are the
  same at the release tags `rust-v0.172.0` and `rust-v0.173.0`.

The samples moved over unchanged, still schema-derived. Later that day a recording of one
completed run on each pinned release replaced the two `stream.jsonl` files; the
`PROVENANCE.md` beside each says how it was made. The Codex recording has both usage
counts the 0.172.0 note below describes. The two Codex error scenarios are still
schema-derived.

## Claude Code subagents (2026-12-03)

`claude/2.1.334/subagent/` has three recordings of what the pinned Claude Code prints when
the model starts a subagent: two the CLI ran in the background, as it does unless the model
asks otherwise, and one in the foreground. A stand-in answered the CLI's requests, so no
model was called. The note beside them, `PROVENANCE.md`, says how each was made, what was
sanitized, what they show and what they do not. `tests/agents/test_cli_subagents.py`
replays them.

## Codex 0.172.0 (2026-12-02)

The pin moved from 0.162.1 to 0.172.0. This was checked without a model call:

- `codex exec --help` of an installed 0.172.0 lists every flag the adapter passes
  (`test_installed_cli_supports_adapter_flags`).
- The event shapes were read from the Codex source at its release tag `rust-v0.172.0`.
  `codex-rs/exec/src/exec_events.rs` defines the event types the parser reads
  (`thread.started`, `turn.started`, `turn.completed`, `turn.failed`, `item.started`,
  `item.updated`, `item.completed`, `error`).
- Its `Usage` has two counts the 0.162.1 samples lack: `cache_write_input_tokens` and
  `reasoning_output_tokens`. `codex-rs/codex-api/src/sse/responses.rs` fills the first from
  the API's `input_tokens_details.cache_write_tokens`, so it is a part of `input_tokens`,
  as `cached_input_tokens` is. The parser takes both out of the input count and keeps the
  reasoning count, a part of the output.

`codex/0.172.0/stream.jsonl` is still a schema-derived sample, now with the 0.172.0 usage
fields. The two error scenarios beside it moved over unchanged.

## Codex error evidence (2026-10-18)

Written for the 0.162.1 pin. The installed npm package at
`/opt/homebrew/lib/node_modules/@openai/codex/package.json` matched the pinned release in
`SUPPORTED_CLIS`; its `codex --version` agreed.
`codex exec --json --help` documents JSONL output but does not define error/retry fields.
Exact pinned-release retry emission is **not confirmed**; no model call was made.

A local checkout of the Codex source at upstream
`7498521d288b9b3b96ffba4eedf089d8d6e06a84` (an older snapshot, not release proof):

- `codex-rs/app-server/src/bespoke_event_handling.rs:1054-1070` emits intermediate
  stream errors with `will_retry: true`.
- `codex-rs/exec/src/event_processor_with_jsonl_output.rs:447-457` converts these
  notifications to message-only `error` events and keeps running, dropping retry
  and structured error metadata. Lines 525-557 handle terminal turn outcomes.
- `codex-rs/exec/src/exec_events.rs:90-94` defines `ThreadErrorEvent` with only
  `message`; `exec/tests/event_processor_with_json_output.rs:1691-1740` also keeps
  running after an error notification with `will_retry: false`.
- `codex-rs/app-server-protocol/src/protocol/v2/shared.rs:70-120` defines the
  structured provider codes used only when a terminal error actually retains them.

The versioned `retry-then-success.jsonl` is a source-derived regression scenario,
not a captured run. `terminal-provider-error.jsonl` tests retained structured fields;
their presence in the pinned `exec --json` output is **not confirmed**. Message-only
terminal failures stay generic `error`. Standalone errors cannot prove terminality,
so the parser waits for a terminal event or process exit, bounded by the wall-time
budget where one is set. Neither success nor provider attribution is inferred from prose.

## Claude Code refusals (2026-12-03)

`claude/2.1.334/refusal/` has six recordings of what the pinned Claude Code prints when
the model refuses: before and after the first model output, a refusal its own retry
recovers from, a subagent's, and what it does without the switch that keeps it from asking
another model. A stand-in answered the CLI's requests, so no model was called. The note
beside them, `PROVENANCE.md`, says how each was made, what was sanitized, what they show
and what they do not. `tests/agents/test_cli_refusal.py` replays them.
