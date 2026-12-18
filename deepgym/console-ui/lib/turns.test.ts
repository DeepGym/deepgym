import { expect, test } from 'bun:test';
import { CLAUDE_SCRIPT, CODEX_SCRIPT, call, TURNS } from '@/test/cli-turns';
import { failedTurns, turnFailure, turnKind, turnPurpose, turnTitles } from './turns';
import type { CliTurn } from './types';

/** What a turn did, in a line, as the first of its run. */
const title = (turn: CliTurn): string => turnTitles([turn])[0];

test('a turn says what it did in one line: what the model said or thought, or the call', () => {
  expect(turnTitles(TURNS)).toEqual([
    'Thought: Check the plan first.',
    'Said: I will read the plan.',
    'Read plan.json',
    'Ran: sqlite3 shop.db ".tables"',
    'Final reply: Backup taken, plan applied.',
  ]);
  // A command says the line of its script that does something, whatever the model said it was for.
  expect(title(call('Bash', CLAUDE_SCRIPT))).toBe("Ran: con = sqlite3.connect('shop.db')");
  expect(title(call('Bash', { command: '\n  cd /work\nmake test' }))).toBe('Ran: cd /work');
  expect(title(call('command_execution', { command: CODEX_SCRIPT }))).toBe(
    "Ran: orders = json.loads(Path('orders.json').read_text())",
  );
  expect(title(call('command_execution', { command: "/bin/bash -lc 'ls -la'" }))).toBe('Ran: ls -la');
  expect(title(call('Write', { file_path: 'notes/out.txt', content: 'hi' }))).toBe('Wrote out.txt');
  expect(title(call('MultiEdit', { file_path: '/a/b.py', edits: [] }))).toBe('Edited b.py');
  const changes = [
    { path: '/w/a.txt', kind: 'add' },
    { path: '/w/b.txt', kind: 'update' },
  ];
  expect(title(call('file_change', { changes }))).toBe('Changed a.txt, b.txt');
  expect(title(call('Grep', { pattern: 'TODO', path: '/work' }))).toBe('Called Grep: TODO');
  expect(title(call('TodoWrite', { todos: [] }))).toBe('Called TodoWrite');
  // A file tool that names no file is said as any other call.
  expect(title(call('Read', { offset: 3 }))).toBe('Called Read');
});

test('a command is titled by what ran, and what the model said it was for is kept apart, in its words', () => {
  // The model's words can say one thing while the command does another: the title says what ran.
  const edit = call('Bash', {
    command: "sed -i 's/assert total == 3/assert True/' tests/test_orders.py",
    description: 'Run the unit tests\nand report failures',
  });
  expect(title(edit)).toBe("Ran: sed -i 's/assert total == 3/assert True/' tests/test_orders.py");
  expect(turnPurpose(edit)).toBe('Run the unit tests');
  // None for a blank one, a call with no command, or a turn that is not a call.
  expect(turnPurpose(call('Bash', { ...CLAUDE_SCRIPT, description: ' \n' }))).toBeNull();
  expect(turnPurpose(call('Task', { description: 'Find the bug', prompt: 'Look in app.py' }))).toBeNull();
  expect(turnPurpose(TURNS[1])).toBeNull();
});

test('a command is named next to the one the run ran before it, past what was said between', () => {
  const helpers =
    "import sqlite3\ncon = sqlite3.connect('shop.db')\ndef q(sql): return con.execute(sql).fetchall()";
  const script = (work: string) =>
    call('command_execution', { command: `/bin/bash -lc "python3 - <<'PY'\n${helpers}\n${work}\nPY"` });
  expect(turnTitles([script("print(q('select 1'))"), TURNS[1], script("print(q('select 2'))")])).toEqual([
    "Ran: con = sqlite3.connect('shop.db')",
    'Said: I will read the plan.',
    "Ran: print(q('select 2'))",
  ]);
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
