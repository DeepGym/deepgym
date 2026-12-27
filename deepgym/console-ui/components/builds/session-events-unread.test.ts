/** Events the page cannot read, folded into rows: an unknown one, a plain line and a malformed one. */

import { expect, test } from 'bun:test';
import type { JsonValue } from '@/lib/types';
import { assistant, item } from './samples/events';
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
