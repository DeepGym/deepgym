/** A tool call folded into a row: its answer, its status and every field it was given, in both CLIs. */

import { expect, test } from 'bun:test';
import type { Fields } from '@/lib/json-fields';
import type { JsonValue } from '@/lib/types';
import { answered, called, item } from './samples/events';
import { sessionEvents } from './session-events';
import type { RawEvent } from './types';

/** Claude Code: a Bash call with id `id`. */
const bash = (id: string) => called(id, 'Bash', { command: 'make test' });

/** Claude Code: the row of one call of the tool `name` given `input`, before its answer. */
const row = (name: string, input: Fields) => sessionEvents([called('t1', name, input)])[0];

test('a call with no answer yet is running, in both dialects', () => {
  const started = { id: 'i1', type: 'command_execution', command: 'make', status: 'in_progress' };
  expect(sessionEvents([bash('t1')])).toMatchObject([{ kind: 'command', output: null, status: 'running' }]);
  expect(sessionEvents([{ type: 'item.started', item: started }])).toMatchObject([
    { kind: 'command', output: null, status: 'running' },
  ]);
});

test("a tool's answer is read as a string, as text blocks, and kept whole when it is neither", () => {
  const output = (fields: Fields) => sessionEvents([bash('t1'), answered('t1', fields)])[0];
  const image = { type: 'image', source: { data: 'aGk=' } };

  expect(output({ content: 'ok' })).toMatchObject({ output: 'ok', status: 'done' });
  expect(
    output({
      content: [
        { type: 'text', text: 'one' },
        { type: 'text', text: 'two' },
      ],
    }),
  ).toMatchObject({ output: 'one\ntwo', status: 'done' });
  expect(output({ content: [{ type: 'text', text: 'seen' }, image] })).toMatchObject({
    output: `seen\n${JSON.stringify(image)}`,
  });
  expect(output({})).toMatchObject({ output: null, status: 'done' });
});

test('a failed command is failed, with its exit code when the event has one', () => {
  expect(
    sessionEvents([bash('t1'), answered('t1', { content: 'Exit code 2', is_error: true })]),
  ).toMatchObject([{ kind: 'command', output: 'Exit code 2', exitCode: null, status: 'failed' }]);

  const item = { id: 'i1', type: 'command_execution', command: 'make test' };
  const rows = sessionEvents([
    { type: 'item.started', item: { ...item, aggregated_output: '', status: 'in_progress' } },
    { type: 'item.completed', item: { ...item, aggregated_output: 'boom', exit_code: 2, status: 'failed' } },
  ]);
  expect(rows).toMatchObject([{ kind: 'command', output: 'boom', exitCode: 2, status: 'failed' }]);
});

test('what Codex only names gets no row; the command inside it does', () => {
  const code = { type: 'tool_call', tool: 'exec' };
  const make = { id: 'i2', type: 'command_execution', command: 'make', status: 'in_progress' };
  const rows = sessionEvents([
    item('item.started', { id: 'i1', ...code }),
    item('item.started', make),
    item('item.completed', { ...make, aggregated_output: 'ok', exit_code: 0, status: 'completed' }),
    item('item.completed', { id: 'i1', ...code }),
    item('item.completed', { id: 'i3', type: 'tool_call', tool: 'wait' }),
    item('item.completed', { id: 'i4', type: 'sub_agent_activity', kind: 'interacted' }),
  ]);
  expect(rows).toEqual([
    {
      kind: 'command',
      name: 'command_execution',
      command: 'make',
      output: 'ok',
      exitCode: 0,
      status: 'done',
      rest: {},
    },
  ]);
});

test('a notice of Codex is a line, and a helper agent one line however many calls are about it', () => {
  const lines = (...events: RawEvent[]) => sessionEvents(events);
  const message = 'Falling back from WebSockets to HTTPS transport.';
  const start = { id: 'i1', type: 'collab_tool_call', tool: 'spawn_agent', prompt: null };
  const wait = { ...start, id: 'i2', tool: 'wait' };

  expect(
    lines(
      item('item.completed', { id: 'i0', type: 'error', message, severity: 'warning' }),
      item('item.started', { ...start, status: 'in_progress' }),
      item('item.completed', { ...start, status: 'completed' }),
      item('item.started', { ...wait, status: 'in_progress' }),
      item('item.completed', { ...wait, status: 'completed' }),
    ),
  ).toEqual([
    { kind: 'notice', text: message },
    { kind: 'notice', text: 'Started a helper agent' },
  ]);
  // What it was told, when Codex says that, and that it did not start.
  expect(
    lines(item('item.completed', { ...start, prompt: 'Read the source.', status: 'completed' })),
  ).toEqual([{ kind: 'notice', text: 'Started a helper agent: Read the source.' }]);
  expect(lines(item('item.completed', { ...start, status: 'failed' }))).toEqual([
    { kind: 'notice', text: 'Could not start a helper agent' },
  ]);
});

test('a refused call says why once, in its own row, also when no answer follows', () => {
  const message = 'This part requires approval: make test';
  const refusal = { type: 'system', subtype: 'permission_denied', tool_use_id: 'b1', message };
  const refused = { kind: 'command', output: message, status: 'failed' };
  const answer = answered('b1', { content: message, is_error: true });
  expect(sessionEvents([bash('b1'), refusal, answer])).toMatchObject([refused]);
  expect(sessionEvents([bash('b1'), refusal])).toMatchObject([refused]);
  expect(sessionEvents([refusal])).toEqual([{ kind: 'raw', value: refusal }]);
});

test('an edit carries its path and the text it wrote or swapped', () => {
  expect(
    row('MultiEdit', {
      file_path: 'a.py',
      edits: [
        { old_string: 'a', new_string: 'b' },
        { old_string: 'c', new_string: 'd' },
      ],
    }),
  ).toMatchObject({
    kind: 'edit',
    changes: [{ path: 'a.py', kind: null }],
    replacements: [
      { old: 'a', new: 'b' },
      { old: 'c', new: 'd' },
    ],
  });
  expect(row('NotebookEdit', { notebook_path: 'a.ipynb' })).toMatchObject({
    kind: 'edit',
    changes: [{ path: 'a.ipynb', kind: null }],
    content: null,
    replacements: [],
  });
  // An edit tool that names no file is still a tool call, shown with all of its input.
  expect(row('Write', { content: 'x' })).toMatchObject({
    kind: 'tool',
    name: 'Write',
    rest: { content: 'x' },
  });
});

test('every field a call was given is in its row once: read into a field of its own, or kept in rest', () => {
  const waiting = { output: null, status: 'running' };
  const file = { kind: 'edit', changes: [{ path: 'a.py', kind: null }], ...waiting };

  expect(
    row('Bash', { command: 'make', description: 'Build it', timeout: 120_000, run_in_background: true }),
  ).toEqual({
    kind: 'command',
    name: 'Bash',
    command: 'make',
    exitCode: null,
    rest: { description: 'Build it', timeout: 120_000, run_in_background: true },
    ...waiting,
  });
  // A notebook cell's new source is the text written; which cell and how stay beside it.
  expect(
    row('NotebookEdit', {
      notebook_path: 'a.ipynb',
      new_source: 'x = 1',
      cell_id: 'c3',
      edit_mode: 'replace',
    }),
  ).toEqual({
    ...file,
    name: 'NotebookEdit',
    changes: [{ path: 'a.ipynb', kind: null }],
    content: 'x = 1',
    replacements: [],
    rest: { cell_id: 'c3', edit_mode: 'replace' },
  });
  expect(row('Edit', { file_path: 'a.py', old_string: 'a', new_string: 'b', replace_all: true })).toEqual({
    ...file,
    name: 'Edit',
    content: null,
    replacements: [{ old: 'a', new: 'b' }],
    rest: { replace_all: true },
  });
  // A list of swaps where one says more than its two texts is kept as it arrived.
  const edits: JsonValue[] = [
    { old_string: 'a', new_string: 'b' },
    { old_string: 'c', new_string: 'd', replace_all: true },
  ];
  expect(row('MultiEdit', { file_path: 'a.py', edits })).toEqual({
    ...file,
    name: 'MultiEdit',
    content: null,
    replacements: [],
    rest: { edits },
  });
  // Content that is not text is not read as the file written.
  expect(row('Write', { file_path: 'a.py', content: ['x'] })).toEqual({
    ...file,
    name: 'Write',
    content: null,
    replacements: [],
    rest: { content: ['x'] },
  });

  const item = { id: 'i1', type: 'command_execution', command: 'make', status: 'in_progress' };
  expect(sessionEvents([{ type: 'item.started', item: { ...item, cwd: '/w' } }])).toEqual([
    {
      kind: 'command',
      name: 'command_execution',
      command: 'make',
      exitCode: null,
      rest: { cwd: '/w' },
      ...waiting,
    },
  ]);
});

test('a Codex status this page has no reading for is kept as sent, and the call is no longer running', () => {
  const item = { id: 'i1', type: 'command_execution', command: 'rm -rf /', aggregated_output: '' };
  const declined = { type: 'item.completed', item: { ...item, exit_code: null, status: 'declined' } };
  const row = { kind: 'command', name: 'command_execution', command: 'rm -rf /', rest: {}, exitCode: null };

  expect(
    sessionEvents([
      { type: 'item.started', item: { ...item, exit_code: null, status: 'in_progress' } },
      declined,
    ]),
  ).toEqual([{ ...row, output: '', status: 'declined' }]);
  // The same without a start before it.
  expect(sessionEvents([declined])).toEqual([{ ...row, output: '', status: 'declined' }]);
});

test('what a Codex item holds that its row could not read stays in rest, or the item shows whole', () => {
  const item = { id: 'i1', type: 'command_execution', command: 'make', status: 'completed' };
  const odd = { ...item, aggregated_output: { stdout: 'ok' }, exit_code: '2' };
  expect(sessionEvents([{ type: 'item.completed', item: odd }])).toEqual([
    {
      kind: 'command',
      name: 'command_execution',
      command: 'make',
      output: null,
      exitCode: null,
      rest: { aggregated_output: { stdout: 'ok' }, exit_code: '2' },
      status: 'done',
    },
  ]);

  // A file change that says more than a path and a kind is shown as it arrived.
  const changes = [{ path: 'a.py', kind: 'update', move_path: 'b.py' }];
  const moved = {
    type: 'item.completed',
    item: { id: 'i2', type: 'file_change', changes, status: 'completed' },
  };
  expect(sessionEvents([moved])).toEqual([{ kind: 'raw', value: moved }]);
});
