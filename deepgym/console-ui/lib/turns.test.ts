import { expect, test } from 'bun:test';
import { CLAUDE_SCRIPT, CODEX_SCRIPT, call, NO_NETWORK, TURNS } from '@/test/cli-turns';
import {
  toolName,
  turnExit,
  turnFailure,
  turnKind,
  turnNeutralEnding,
  turnPurpose,
  turnTitles,
} from './turns';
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

test("a message's title is its first line in plain words, without its Markdown marks", () => {
  const reply = { ...TURNS[4], text: 'Wrote **3** rows to [answer.json](/app/answer.json).\n\n| a |' };
  expect(turnTitles([{ ...TURNS[1], text: 'Now `make test`.' }, reply])).toEqual([
    'Said: Now make test.',
    'Final reply: Wrote 3 rows to answer.json.',
  ]);
  // A thought is a note to itself, kept as written; what a call was given is never Markdown.
  expect(title({ ...TURNS[0], text: 'Check `x`' })).toBe('Thought: Check `x`');
  expect(title(call('Grep', { pattern: '**/*.py' }))).toBe('Called Grep: **/*.py');
});

test("a turn's kind picks it out: messages, thinking, commands, files and other tools", () => {
  expect(TURNS.map(turnKind)).toEqual(['thinking', 'message', 'file', 'command', 'message']);
  expect(turnKind(call('file_change', { changes: [] }))).toBe('file');
  expect(turnKind(call('WebFetch', { url: 'https://example.com' }))).toBe('tool');
  // A Bash call with no command to show is a tool call like any other.
  expect(turnKind(call('Bash', {}))).toBe('tool');
});

test('a call that failed says why in its own words, and a command that exited non-zero says its code', () => {
  expect(turnFailure(TURNS[3])).toBe('Error: no such file');
  expect(turnFailure(TURNS[2])).toBeNull();
  // A fetch that failed, a Claude Code tool error without its tags, and a call that said nothing.
  const missing = 'Request failed with status code 404\nThe page is gone.';
  expect(
    turnFailure(call('WebFetch', { url: 'https://example.com' }, { output: missing, failed: true })),
  ).toBe('Request failed with status code 404');
  const unread =
    '<tool_use_error>File has not been read yet. Read it first before writing to it.</tool_use_error>';
  expect(turnFailure(call('Write', { file_path: 'a.txt' }, { output: unread, failed: true }))).toBe(
    'File has not been read yet. Read it first before writing to it.',
  );
  expect(turnFailure(call('Read', { file_path: 'a.txt' }, { output: ' \n', failed: true }))).toBe(
    'The tool reported an error',
  );
  // A command that exited with a code other than 0 ran: it did not fail.
  const exited = call(
    'Bash',
    { command: 'shopctl sync' },
    { output: 'Exit code 127\nbash: shopctl: command not found', failed: true, exit_code: 127 },
  );
  expect(turnFailure(exited)).toBeNull();
  expect(turnExit(exited)).toBe('Exit code 127\nbash: shopctl: command not found');
  expect(turnExit(call('command_execution', { command: 'ls' }, { exit_code: 0 }))).toBeNull();
  expect(turnExit(TURNS[3])).toBeNull();
  // Said in the neutral tone, as a lookup the sandbox blocked is.
  expect(turnNeutralEnding(exited)).toBe('Exit code 127\nbash: shopctl: command not found');
  expect(turnNeutralEnding(TURNS[3])).toBeNull();
});

test('a web lookup the sandbox blocked did not fail: it says the sandbox has no network', () => {
  const lookup = (fields: Partial<CliTurn>) => call('WebFetch', { url: 'https://shop.example' }, fields);
  const blocked = lookup({ output: NO_NETWORK, failed: true });
  expect(turnFailure(blocked)).toBeNull();
  expect(turnNeutralEnding(blocked)).toBe('Blocked\nNo network in the sandbox');
  // In Claude Code's error tags, it is the same answer.
  const tagged = lookup({ output: `<tool_use_error>${NO_NETWORK}</tool_use_error>`, failed: true });
  expect(turnFailure(tagged)).toBeNull();
  expect(turnNeutralEnding(tagged)).toBe('Blocked\nNo network in the sandbox');
  // Failures still: a fetch the host refused, the same words from another tool or after other
  // words, and a fetch with no answer.
  const failures = [
    lookup({ output: 'Request failed with status code 403', failed: true }),
    call('Read', { file_path: 'notes.txt' }, { output: NO_NETWORK, failed: true }),
    lookup({ output: `Redirected first. ${NO_NETWORK}`, failed: true }),
    lookup({ output: null, failed: true }),
  ];
  expect(failures.map(turnFailure)).toEqual([
    'Request failed with status code 403',
    NO_NETWORK,
    `Redirected first. ${NO_NETWORK}`,
    'The tool reported an error',
  ]);
  expect(failures.map(turnNeutralEnding)).toEqual([null, null, null, null]);
  // A page that came back holding those words was read: it neither failed nor was blocked.
  const read = lookup({ output: NO_NETWORK });
  expect([turnFailure(read), turnNeutralEnding(read)]).toEqual([null, null]);
});

test("a call's tool goes by its name, and a Codex item by its type in words", () => {
  expect(
    ['Bash', 'WebFetch', 'mcp__shop__list_orders', 'command_execution', 'file_change'].map(toolName),
  ).toEqual(['Bash', 'WebFetch', 'mcp__shop__list_orders', 'Command execution', 'File change']);
});
