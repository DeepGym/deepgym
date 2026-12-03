Version compatibility streams live at `<command>/<version>/stream.jsonl`. Tests
resolve the command and version through `deepgym.agents.SUPPORTED_CLIS`; a version
bump fails until its fixture exists. The streams of the two pinned releases,
`claude/2.1.334/stream.jsonl` and `codex/0.173.0/stream.jsonl`, are sanitized
recordings of one completed run each, made on 2026-12-03. The `PROVENANCE.md` beside
each gives the command, the capture date and what was sanitized. The separate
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
text and reported output-token usage. Run
`python -m pytest tests/agents/test_cli_compat.py tests/agents/test_cli.py -q`.

Commands in these samples must only be preserved as nested observations. Tests
fail if an adapter tries to execute them again through `Session.step`.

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
