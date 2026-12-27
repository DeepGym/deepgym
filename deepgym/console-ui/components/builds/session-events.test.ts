/** A recorded session folded into rows: both CLIs, how a session ends, and that nothing said is dropped. */

import { expect, test } from 'bun:test';
import { readFileSync } from 'node:fs';
import { join } from 'node:path';
import { Glob } from 'bun';
import { fields } from '@/lib/json-fields';
import { BUILDS, recorded } from './fixtures';
import { assistant } from './samples/events';
import { sessionEvents } from './session-events';
import { strings } from './test-kit';
import type { RawEvent } from './types';

const SAMPLES = join(import.meta.dir, '../../../tests/agents/fixtures');

/**
 * The repo's sample session at `pattern`. Its folder is named after a CLI version, which changes,
 * and an older version's folder can stay beside the pinned one's: the newest is taken.
 */
function sample(pattern: string): RawEvent[] {
  const paths = [...new Glob(pattern).scanSync(SAMPLES)];
  const path = paths.toSorted((a, b) => a.localeCompare(b, 'en', { numeric: true })).at(-1) ?? '';
  return readFileSync(join(SAMPLES, path), 'utf8')
    .trim()
    .split('\n')
    .map((line) => JSON.parse(line));
}

// Fixed schema samples, then one recorded run of each pinned CLI, and one with every tool of Codex's.
const CLAUDE = sample('claude.jsonl');
const CODEX = sample('codex.jsonl');
const LIVE_CLAUDE = sample('claude/*/stream.jsonl');
const LIVE_CODEX = sample('codex/*/stream.jsonl');
const EVERY_TOOL = sample('codex/*/every-tool.jsonl');
const CODEX_RETRY = sample('codex/*/retry-then-success.jsonl');
const CODEX_FAILURE = sample('codex/*/terminal-provider-error.jsonl');

const BARE = { text: null, turns: null, durationMs: null, costUsd: null, usage: null };

test('a Claude Code session folds into rows, each call joined with its answer', () => {
  expect(sessionEvents(CLAUDE)).toEqual([
    { kind: 'start', model: null },
    {
      kind: 'command',
      name: 'Bash',
      command: 'printf fixture-only',
      rest: {},
      output: 'fixture-only',
      exitCode: null,
      status: 'done',
    },
    { kind: 'message', text: 'The requested change is complete.' },
    // The result repeats the last message word for word, so its text is not shown twice. Every
    // count of its usage is kept, under Claude Code's own name for it.
    {
      kind: 'end',
      ok: true,
      ...BARE,
      turns: 2,
      costUsd: 0.0012,
      usage: {
        input_tokens: 30,
        output_tokens: 13,
        cache_read_input_tokens: 10,
        cache_creation_input_tokens: 2,
      },
    },
  ]);
});

test('a Claude Code result keeps the counts of a usage that holds more than counts', () => {
  const usage = {
    input_tokens: 4,
    output_tokens: 157,
    service_tier: 'standard',
    server_tool_use: { web_search_requests: 0 },
  };
  // What is no count is bookkeeping, left to the session trace like the rest of the result.
  expect(sessionEvents([{ type: 'result', subtype: 'success', usage }])).toEqual([
    { kind: 'end', ok: true, ...BARE, usage: { input_tokens: 4, output_tokens: 157 } },
  ]);
  // A result that reports no usage has no counts, which is not the same as counts of 0.
  expect(sessionEvents([{ type: 'result', subtype: 'success', usage: 'none' }])).toEqual([
    { kind: 'end', ok: true, ...BARE },
  ]);
});

test('a Codex session folds into the same rows, a started command joined with its completion', () => {
  expect(sessionEvents(CODEX)).toEqual([
    {
      kind: 'command',
      name: 'command_execution',
      command: 'printf fixture-only',
      rest: {},
      output: 'fixture-only',
      exitCode: 0,
      status: 'done',
    },
    { kind: 'message', text: 'The requested change is complete.' },
    // Every count the turn reports, under Codex's own name for it.
    {
      kind: 'end',
      ok: true,
      ...BARE,
      usage: { input_tokens: 40, cached_input_tokens: 10, output_tokens: 12 },
    },
  ]);
});

test('a recorded run of each CLI reads as calls and messages, with no event shown raw', () => {
  for (const events of [LIVE_CLAUDE, LIVE_CODEX, EVERY_TOOL]) {
    const rows = sessionEvents(events);
    expect(rows.filter((row) => row.kind === 'raw')).toEqual([]);
    expect(rows.some((row) => row.kind === 'message')).toBe(true);
    expect(rows.some((row) => 'name' in row)).toBe(true);
    expect(rows.at(-1)).toMatchObject({
      kind: 'end',
      ok: true,
      usage: { output_tokens: expect.any(Number) },
    });
  }
});

test('a Codex error is a row of its own, and a failed turn ends the session with all the error carries', () => {
  expect(sessionEvents(CODEX_RETRY)).toEqual([
    { kind: 'error', message: 'An opaque intermediate diagnostic' },
    { kind: 'message', text: 'Completed after recovery.' },
    { kind: 'end', ok: true, ...BARE, usage: { input_tokens: 20, cached_input_tokens: 0, output_tokens: 5 } },
  ]);

  const [error, end] = sessionEvents(CODEX_FAILURE);
  // This error has no message of its own, so it is shown whole.
  expect(error).toEqual({ kind: 'raw', value: CODEX_FAILURE[2] });
  expect(end).toMatchObject({ kind: 'end', ok: false });
  expect(end).toHaveProperty(
    'text',
    '{"message":"Opaque terminal diagnostic","codexErrorInfo":{"responseTooManyFailedAttempts":{"httpStatusCode":503}}}',
  );
});

test('a failed turn that repeats the error before it says those words once', () => {
  const message = 'stream disconnected before completion';
  const failed = { type: 'turn.failed', error: { message } };

  expect(sessionEvents([{ type: 'error', message }, failed])).toEqual([
    { kind: 'error', message },
    { kind: 'end', ok: false, ...BARE },
  ]);
  // With no error before it, or another one, the failed turn keeps its words.
  expect(sessionEvents([failed])).toEqual([{ kind: 'end', ok: false, ...BARE, text: message }]);
  expect(sessionEvents([{ type: 'error', message: 'retrying' }, failed]).at(-1)).toHaveProperty(
    'text',
    message,
  );
});

test('a result that says more than the last message keeps its words', () => {
  const rows = sessionEvents([
    assistant({ type: 'text', text: 'Done.' }),
    { type: 'result', subtype: 'success', result: 'Done. Two files changed.' },
  ]);

  expect(rows.at(-1)).toMatchObject({ kind: 'end', ok: true, text: 'Done. Two files changed.' });
});

test('a Claude Code result that is not a success ends the session with an error and all it says', () => {
  const end = (event: object) => sessionEvents([{ type: 'result', ...event }])[0];

  expect(end({ subtype: 'success', result: 'Done.' })).toEqual({
    kind: 'end',
    ok: true,
    ...BARE,
    text: 'Done.',
  });
  expect(end({ subtype: 'success', is_error: true, result: 'Credit balance is too low' })).toEqual({
    kind: 'end',
    ok: false,
    ...BARE,
    text: 'Credit balance is too low',
  });
  // With nothing else to say, the subtype is the reason.
  expect(end({ subtype: 'error_max_turns', num_turns: 30 })).toEqual({
    kind: 'end',
    ok: false,
    ...BARE,
    turns: 30,
    text: 'error_max_turns',
  });
  // The reasons, then what the result itself says: neither hides the other.
  const errors = ['boom', { code: 7 }];
  expect(end({ subtype: 'error_during_execution', errors, result: 'partial answer' })).toEqual({
    kind: 'end',
    ok: false,
    ...BARE,
    text: 'boom\n{"code":7}\npartial answer',
  });
});

test('blank text gets no row', () => {
  const blank = assistant(
    { type: 'text', text: '\n\n' },
    { type: 'thinking', thinking: '', signature: 'abc' },
  );
  expect(sessionEvents([blank, { stdout: '' }, { type: 'thread.started', thread_id: 't' }])).toEqual([]);
});

/** The keys an event holds what it says under. */
const CONTENT = new Set([
  'text',
  'thinking',
  'command',
  'content',
  'aggregated_output',
  'file_path',
  'old_string',
  'new_string',
  'path',
  'kind',
  'message',
  'result',
  'stdout',
  'model',
]);

/** Every value held under `key`, at any depth of `value`. */
function under(value: unknown, key: string): unknown[] {
  if (Array.isArray(value)) return value.flatMap((item) => under(item, key));
  if (value === null || typeof value !== 'object') return [];
  return Object.entries(value).flatMap(([name, item]) => [
    ...(name === key ? [item] : []),
    ...under(item, key),
  ]);
}

/** Calls whose input says more than the one field a row is named by. */
const WORDY = [
  assistant({
    type: 'tool_use',
    id: 't1',
    name: 'Bash',
    input: { command: 'make test', description: 'Run the unit tests' },
  }),
  assistant({
    type: 'tool_use',
    id: 't2',
    name: 'NotebookEdit',
    input: { notebook_path: 'cases.ipynb', new_source: 'cases = load()', cell_id: 'cell-7' },
  }),
  assistant({ type: 'tool_use', id: 't3', name: 'Grep', input: { pattern: 'total', glob: '*.py' } }),
];

test('nothing an event says is dropped: every text, command, output, path, message and input is in a row', () => {
  const sessions = BUILDS.filter((build) => build.session !== null).map(recorded);
  // What a helper agent did is a `kind` here, a name and no file change: it gets no row.
  const everyTool = EVERY_TOOL.filter((event) => fields(event.item)?.type !== 'sub_agent_activity');
  const live = [LIVE_CLAUDE, LIVE_CODEX, everyTool];
  const all = [...sessions, CLAUDE, CODEX, ...live, CODEX_RETRY, CODEX_FAILURE, WORDY];
  // The start row says the model; the rest of the start event lists the CLI's setup (its tools and
  // plugins), which the session trace keeps.
  const setupLeftOut = (event: RawEvent): RawEvent =>
    event.subtype === 'init' ? { type: event.type, subtype: event.subtype, model: event.model } : event;
  for (const events of all.map((session) => session.map(setupLeftOut))) {
    const shown = strings(sessionEvents(events));
    // All a tool was given counts, whatever its fields are called.
    const said = [...strings(events, (key) => CONTENT.has(key)), ...strings(under(events, 'input'))];
    expect(said.length).toBeGreaterThan(0);
    expect(said.filter((value) => !shown.some((row) => row.includes(value)))).toEqual([]);
  }
});
