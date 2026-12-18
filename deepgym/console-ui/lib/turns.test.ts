import { expect, test } from 'bun:test';
import { call, TURNS } from '@/test/cli-turns';
import { failedTurns, turnFailure, turnKind, turnTitle } from './turns';

test('a turn says what it did in one line: what the model said or thought, or the call', () => {
  expect(TURNS.map(turnTitle)).toEqual([
    'Thought: Check the plan first.',
    'Said: I will read the plan.',
    'Read plan.json',
    'Ran: sqlite3 shop.db ".tables"',
    'Final reply: Backup taken, plan applied.',
  ]);
  expect(turnTitle(call('Bash', { command: '\n  cd /work\nmake test', description: 'Build' }))).toBe(
    'Ran: cd /work',
  );
  expect(turnTitle(call('command_execution', { command: 'ls -la' }))).toBe('Ran: ls -la');
  expect(turnTitle(call('Write', { file_path: 'notes/out.txt', content: 'hi' }))).toBe('Wrote out.txt');
  expect(turnTitle(call('MultiEdit', { file_path: '/a/b.py', edits: [] }))).toBe('Edited b.py');
  const changes = [
    { path: '/w/a.txt', kind: 'add' },
    { path: '/w/b.txt', kind: 'update' },
  ];
  expect(turnTitle(call('file_change', { changes }))).toBe('Changed a.txt, b.txt');
  expect(turnTitle(call('Grep', { pattern: 'TODO', path: '/work' }))).toBe('Called Grep: TODO');
  expect(turnTitle(call('TodoWrite', { todos: [] }))).toBe('Called TodoWrite');
  // A file tool that names no file is said as any other call.
  expect(turnTitle(call('Read', { offset: 3 }))).toBe('Called Read');
});

test("a turn's kind picks it out: messages, thinking, commands, files and other tools", () => {
  expect(TURNS.map(turnKind)).toEqual(['thinking', 'message', 'file', 'command', 'message']);
  expect(turnKind(call('file_change', { changes: [] }))).toBe('file');
  expect(turnKind(call('WebFetch', { url: 'https://example.com' }))).toBe('tool');
  // A Bash call with no command to show is a tool call like any other.
  expect(turnKind(call('Bash', {}))).toBe('tool');
});

test('a call fails by what the CLI said: its exit code when it has one', () => {
  expect(failedTurns(TURNS)).toEqual([3]);
  expect(turnFailure(TURNS[3])).toBe('The tool reported an error');
  expect(turnFailure(call('command_execution', { command: 'ls' }, { failed: true, exit_code: 2 }))).toBe(
    'Exited with code 2',
  );
  expect(turnFailure(TURNS[2])).toBeNull();
});
