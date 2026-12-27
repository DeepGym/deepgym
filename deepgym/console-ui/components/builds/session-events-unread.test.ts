/** Events the page cannot read, folded into rows: an unknown one, a plain line and a malformed one. */

import { expect, test } from 'bun:test';
import type { JsonValue } from '@/lib/types';
import { assistant, called, item, returned } from './samples/events';
import { sessionEvents } from './session-events';
import type { RawEvent } from './types';

test('an event the page does not know stays visible, and a line that was not JSON stays a line', () => {
  const hook = { type: 'system', subtype: 'hook_response', stdout: 'ran' };
  const search = {
    type: 'item.completed',
    item: { id: 'i1', type: 'web_search', query: 'decimal rounding' },
  };
  const orphan = { type: 'tool_result', tool_use_id: 'never-called', content: 'late' };
  const redacted = { type: 'redacted_thinking', data: 'abc' };

  expect(
    sessionEvents([
      { type: 'rate_limit_event', resets_at: 1 },
      hook,
      search,
      { stdout: 'warning: retrying after a stream error' },
      { type: 'user', message: { content: [orphan] } },
      assistant(redacted, { type: 'text', text: 'Still here.' }),
    ]),
  ).toEqual([
    { kind: 'raw', value: { type: 'rate_limit_event', resets_at: 1 } },
    { kind: 'raw', value: hook },
    { kind: 'raw', value: search },
    { kind: 'stdout', text: 'warning: retrying after a stream error' },
    { kind: 'raw', value: orphan },
    { kind: 'raw', value: redacted },
    { kind: 'message', text: 'Still here.' },
  ]);
});

test('what Claude Code tells of its own work gets no row, but a usage limit that is near does', () => {
  // As Claude Code 2.1.358 sends them, cut to the fields that say what they are.
  const limit = (status: string) => ({
    type: 'rate_limit_event',
    rate_limit_info: { status, rateLimitType: 'seven_day' },
  });
  const near = limit('allowed_warning');

  expect(
    sessionEvents([
      limit('allowed'),
      { type: 'system', subtype: 'task_started', task_id: 'b1', tool_use_id: 't1' },
      { type: 'tool_progress', tool_use_id: 't1', elapsed_time_seconds: 30 },
      { type: 'system', subtype: 'task_updated', task_id: 'b1', patch: { is_backgrounded: true } },
      { type: 'system', subtype: 'background_tasks_changed', tasks: [{ task_id: 'b1' }] },
      near,
    ]),
  ).toEqual([{ kind: 'raw', value: near }]);
});

test('a command that fails in the background is told, as its row was closed before its end', () => {
  const ended = (id: string, status: string, summary: string | null = `${id} was stopped`): RawEvent => ({
    type: 'system',
    subtype: 'task_notification',
    tool_use_id: id,
    status,
    summary,
  });
  const rows = sessionEvents([
    called('t1', 'Bash', { command: 'pytest' }),
    ended('t1', 'failed'), // In the foreground its end comes before its answer, which says it.
    returned('t1', '1 failed', true),
    called('t2', 'Bash', { command: 'make' }),
    ended('t2', 'completed'),
    returned('t2', 'built'),
    called('t3', 'Bash', { command: 'sleep 1' }),
    returned('t3', 'moved to the background'),
    ended('t3', 'completed'),
    called('t4', 'Bash', { command: 'sleep 9' }),
    returned('t4', 'moved to the background'),
    ended('t4', 'failed'),
  ]);

  expect(rows.map((row) => row.kind)).toEqual(['command', 'command', 'command', 'command', 'notice']);
  expect(rows.at(-1)).toEqual({ kind: 'notice', text: 't4 was stopped' });

  const wordless = ended('t5', 'failed', null);
  expect(sessionEvents([wordless])).toEqual([{ kind: 'raw', value: wordless }]);
});

test('an item the page does not know is one row, in its newest state', () => {
  const search = { id: 'i1', type: 'web_search', query: '' };
  const found = item('item.completed', { ...search, query: 'decimal rounding' });
  expect(sessionEvents([item('item.started', search), found])).toEqual([{ kind: 'raw', value: found }]);
});

test('a malformed event does not throw: it becomes a raw row', () => {
  // As the route delivers them: each a JSON object, whatever its fields.
  const malformed: RawEvent[] = [
    {},
    { type: 5 },
    { type: 'system' },
    { type: 'assistant' },
    { type: 'assistant', message: { content: 'hello' } },
    // No blocks: nothing to read, so the event itself is what shows.
    { type: 'assistant', message: { content: [] } },
    { type: 'user', message: { content: [] } },
    { type: 'user', message: null },
    { type: 'result', is_error: false },
    { type: 'item.completed' },
    { type: 'item.completed', item: { id: 'i1', type: 'agent_message', text: 5 } },
    { type: 'item.completed', item: { id: 'i2', type: 'command_execution', status: 'completed' } },
    {
      type: 'item.started',
      item: { id: 'i3', type: 'file_change', changes: [{ kind: 'add' }], status: 'completed' },
    },
    { type: 'turn.completed' },
    { type: 'turn.completed', usage: { input_tokens: 'many' } },
    // One value is not a count, so no count is picked out of it: the whole event shows.
    { type: 'turn.completed', usage: { input_tokens: 9, output_tokens: 1, by_model: { fast: 9 } } },
    { type: 'turn.failed' },
    { type: 'error', message: 5 },
    { stdout: 5 },
    { stdout: 'a line', and: 'more' },
  ];
  expect(sessionEvents(malformed)).toEqual(malformed.map((value) => ({ kind: 'raw', value })));

  const blocks: JsonValue[] = [
    null,
    5,
    { type: 'text' },
    { type: 'tool_use', id: 't1' },
    { type: 'tool_use', name: 'Bash' },
  ];
  expect(sessionEvents([assistant(...blocks)])).toEqual(blocks.map((value) => ({ kind: 'raw', value })));
});
