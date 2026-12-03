import { expect, test } from 'bun:test';
import { action } from '@/test/traces';
import { actionKind, actionMark, chordKeys, describeAction } from './describe-action';

test('an action reads as a line of plain words, with what it acted on as the trace has it', () => {
  const said = (fields: Parameters<typeof action>[0]) => describeAction(action(fields));
  expect(said({ action_type: 'click', x: 376, y: 121 })).toBe('Click at (376, 121)');
  expect(said({ action_type: 'double_click', x: 10, y: 20 })).toBe('Double-click at (10, 20)');
  expect(said({ action_type: 'right_click', x: 10, y: 20 })).toBe('Right-click at (10, 20)');
  expect(said({ action_type: 'move', x: 0, y: 0 })).toBe('Move the pointer to (0, 0)');
  expect(said({ action_type: 'drag', x: 465, y: 178, to_x: 918, to_y: 178 })).toBe(
    'Drag from (465, 178) to (918, 178)',
  );
  expect(said({ action_type: 'type', content: 'Pay rent' })).toBe('Type "Pay rent"');
  // A key is said as recorded: "ctrl+S" and "ctrl+s" are not the same chord.
  expect(said({ action_type: 'key', content: 'ctrl+S' })).toBe('Press ctrl+S');
  expect(said({ action_type: 'scroll', content: 'down', amount: 3 })).toBe('Scroll down by 3');
  expect(said({ action_type: 'wait', amount: 2 })).toBe('Wait 2s');
  expect(said({ action_type: 'write_file', path: 'notes/plan.md' })).toBe('Write notes/plan.md');
  expect(said({ action_type: 'tool', tool: 'search' })).toBe('Call search');
  expect(said({ action_type: 'screenshot' })).toBe('Take a screenshot');
  expect(said({ action_type: 'done' })).toBe('Finish');
});

test('a command reads as its first line, and an action with nothing to name as its verb alone', () => {
  for (const type of ['bash', 'code', 'cli']) {
    expect(describeAction(action({ action_type: type, content: 'ls -la\necho done' }))).toBe('Run ls -la');
  }
  expect(describeAction(action({ action_type: 'bash', content: '' }))).toBe('Run');
  expect(describeAction(action({ action_type: 'write_file' }))).toBe('Write');
  expect(describeAction(action({ action_type: 'tool' }))).toBe('Call');
});

test('a type this page does not know is said as recorded, and no action is the final observation', () => {
  expect(describeAction(action({ action_type: 'a type from a newer trace' }))).toBe(
    'a type from a newer trace',
  );
  expect(describeAction(null)).toBe('Final observation');
});

test('a pointer action marks its point: two rings for a double click, a label for a right click or a move', () => {
  expect(actionMark(action({ action_type: 'click', x: 407, y: 179 }))).toEqual({
    kind: 'point',
    at: { x: 407, y: 179 },
    rings: 1,
    label: null,
  });
  expect(actionMark(action({ action_type: 'double_click', x: 10, y: 20 }))).toEqual({
    kind: 'point',
    at: { x: 10, y: 20 },
    rings: 2,
    label: null,
  });
  expect(actionMark(action({ action_type: 'right_click', x: 10, y: 20 }))).toMatchObject({
    rings: 1,
    label: 'right',
  });
  // The top left pixel is a point, not a missing one.
  expect(actionMark(action({ action_type: 'move', x: 0, y: 0 }))).toEqual({
    kind: 'point',
    at: { x: 0, y: 0 },
    rings: 1,
    label: 'move',
  });
});

test('a drag is a vector from where it started to where it ended', () => {
  expect(actionMark(action({ action_type: 'drag', x: 120, y: 300, to_x: 480, to_y: 340 }))).toEqual({
    kind: 'drag',
    from: { x: 120, y: 300 },
    to: { x: 480, y: 340 },
  });
});

test('typed text is kept whole and a chord is split into its keys', () => {
  const text = `line one\n${'a long line '.repeat(200)}`;
  expect(actionMark(action({ action_type: 'type', content: text }))).toEqual({ kind: 'text', text });
  expect(actionMark(action({ action_type: 'key', content: 'ctrl+shift+n' }))).toEqual({
    kind: 'keys',
    keys: ['ctrl', 'shift', 'n'],
  });
  expect(chordKeys('Return')).toEqual(['Return']);
  expect(chordKeys('ctrl++')).toEqual(['ctrl', '+']);
  expect(chordKeys('+')).toEqual(['+']);
});

test('a scroll points its direction from its point, or from no point when it has none', () => {
  expect(actionMark(action({ action_type: 'scroll', content: 'down', amount: 3, x: 512, y: 400 }))).toEqual({
    kind: 'scroll',
    at: { x: 512, y: 400 },
    direction: 'down',
    amount: 3,
  });
  expect(actionMark(action({ action_type: 'scroll', content: 'left', amount: 1 }))).toEqual({
    kind: 'scroll',
    at: null,
    direction: 'left',
    amount: 1,
  });
});

test('an action is of the kind of thing it did, and of none when it did nothing of those', () => {
  const kind = (type: string) => actionKind(action({ action_type: type }));
  expect(['code', 'bash', 'cli'].map(kind)).toEqual(['command', 'command', 'command']);
  expect(['click', 'double_click', 'drag', 'type', 'key', 'scroll', 'screenshot'].map(kind)).toEqual(
    Array(7).fill('screen'),
  );
  expect(kind('write_file')).toBe('file');
  expect(kind('tool')).toBe('tool');
  // Nothing ran and nothing was written: no kind picks these out.
  expect(['wait', 'done', 'a type from a newer trace'].map(kind)).toEqual([null, null, null]);
});

test('an action with nothing to place on the screen has no mark', () => {
  expect(actionMark(null)).toBeNull();
  expect(actionMark(action({ action_type: 'bash', content: 'ls' }))).toBeNull();
  expect(actionMark(action({ action_type: 'done' }))).toBeNull();
  expect(actionMark(action({ action_type: 'wait', amount: 2 }))).toBeNull();
  expect(actionMark(action({ action_type: 'click' }))).toBeNull();
  expect(actionMark(action({ action_type: 'drag', x: 1, y: 2 }))).toBeNull();
  expect(actionMark(action({ action_type: 'type' }))).toBeNull();
  expect(actionMark(action({ action_type: 'scroll', content: 'sideways', x: 1, y: 2 }))).toBeNull();
});
