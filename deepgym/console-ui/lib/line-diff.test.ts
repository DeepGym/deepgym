import { expect, test } from 'bun:test';
import { diffText, lineDiff } from './line-diff';

test('marks kept, removed and added lines with both line numbers', () => {
  const rows = lineDiff('a\nb\nc', 'a\nx\nc\nd');
  expect(rows.map((row) => `${row.type}:${row.text}`)).toEqual(['ctx:a', 'del:b', 'add:x', 'ctx:c', 'add:d']);
  expect(rows[1]).toEqual({ type: 'del', old: 2, cur: null, text: 'b' });
  expect(rows[4]).toEqual({ type: 'add', old: null, cur: 4, text: 'd' });
});

test('a diff as text puts each line behind its mark and numbers the changed ones from 1', () => {
  expect(diffText(lineDiff('a\nb\nc', 'a\nx\nc\nd'))).toEqual({
    text: '  a\n- b\n+ x\n  c\n+ d',
    changed: [2, 3, 5],
    added: 2,
    removed: 1,
  });
});

test('identical text is all context', () => {
  expect(lineDiff('same\ntext', 'same\ntext').every((row) => row.type === 'ctx')).toBe(true);
});
