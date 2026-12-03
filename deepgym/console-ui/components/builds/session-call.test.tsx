/** A call in the session: its line, what opens under it, what it copies and when it starts open. */

import { afterEach, expect, spyOn, test } from 'bun:test';
import { act } from 'react';
import type { JsonValue } from '@/lib/types';
import { cleanup, click, render } from '@/test/dom';
import { BuildTranscript } from './build-transcript';
import { BUILDS, CRASHED, PASSED, RUNNING, recorded, withEvents } from './fixtures';
import { called, returned } from './samples/events';
import { sessionEvents } from './session-events';
import { page, strings } from './test-kit';

afterEach(cleanup);

/** The line of each call on the page, in order: the button that opens and closes it. */
const calls = () => [...document.querySelectorAll('button[aria-controls]')];

/** What each line says: the call's name, its one line, and a word unless it returned as it should. */
const lines = () => calls().map((line) => line.textContent);

const isOpen = (line: Element) => line.getAttribute('aria-expanded') === 'true';

/** What is under a call's line. */
const under = (line: Element) => document.getElementById(line.getAttribute('aria-controls') ?? '');

/** Open every call that is closed. */
async function openAll() {
  for (const line of calls()) if (!isOpen(line)) await click(line);
}

/** The block called `label` under a call's line. */
const block = (line: Element, label: string) =>
  [...(under(line)?.querySelectorAll('figure') ?? [])].find(
    (item) => item.querySelector('figcaption')?.textContent === label,
  );

/** Press the copy button of the block called `label` under a call's line. */
async function copy(line: Element, label: string) {
  await click(block(line, label)?.querySelector('button'));
}

/** Record what the page copies. */
function clipboard(): string[] {
  const copied: string[] = [];
  spyOn(navigator.clipboard, 'writeText').mockImplementation(async (text: string) => {
    copied.push(text);
  });
  return copied;
}

/** What the page draws instead of printing: the kind of a row, the status and the name of a call. */
const DRAWN = new Set(['kind', 'status', 'name']);

for (const build of BUILDS.filter((item) => item.session !== null)) {
  test(`every line the ${build.status} sample session ${build.id} holds can be read on the page`, async () => {
    await render(<BuildTranscript build={build} />);
    await openAll();
    const printed = strings(sessionEvents(recorded(build)), (key) => !DRAWN.has(key));
    const said = printed.flatMap((text) => text.split('\n'));

    expect(said.length).toBeGreaterThan(0);
    expect(said.filter((line) => !page().includes(line))).toEqual([]);
  });
}

test('each call is a line in the order made: a Claude Code tool by its name, a Codex item by a word', async () => {
  await render(<BuildTranscript build={PASSED} />);
  const tools = sessionEvents(recorded(PASSED)).flatMap((row) => ('name' in row ? [row.name] : []));

  expect(tools.length).toBeGreaterThan(0);
  expect(calls().map((line) => line.querySelector('code')?.textContent)).toEqual(tools);

  cleanup();
  await render(<BuildTranscript build={RUNNING} />);
  expect(lines()).toEqual([
    "Commandbash -lc 'cat AGENTS.md'",
    'Filesadd SOURCE.md',
    "Commandbash -lc 'deepgym new csv_dedupe --kind script --dir envs'",
    'Filesupdate envs/csv_dedupe/task.md, update envs/csv_dedupe/verifier.py',
    "Commandbash -lc 'deepgym qa envs/csv_dedupe --mode docker --mutants'running",
  ]);
});

test('a line names a file from the workspace down; under it the path and the input are whole', async () => {
  const tools: [string, Record<string, JsonValue>][] = [
    ['Write', { file_path: `${PASSED.workspace}/envs/demo/task.md`, content: 'x' }],
    // Outside the workspace: the whole path, so it stands out.
    ['Write', { file_path: '/etc/hosts', content: 'y' }],
    ['Read', { file_path: `${PASSED.workspace}/SOURCE.md` }],
    ['Grep', { pattern: 'total', path: 'envs' }],
  ];
  const events = tools.flatMap(([name, input], index) => [
    called(`t${index}`, name, input),
    returned(`t${index}`, 'ok'),
  ]);
  await render(<BuildTranscript build={withEvents(PASSED, events)} />);

  expect(lines()).toEqual([
    'Writeenvs/demo/task.md',
    'Write/etc/hosts',
    'ReadSOURCE.md',
    'Grep{"pattern":"total","path":"envs"}',
  ]);
  // A call that returned as it should starts closed, and holds nothing until it is opened.
  expect(calls().map(isOpen)).toEqual([false, false, false, false]);
  expect(under(calls()[0])?.textContent).toBe('');

  await openAll();
  expect(under(calls()[0])?.textContent).toContain(`${PASSED.workspace}/envs/demo/task.md`);
  expect(under(calls()[2])?.textContent).toContain(`"file_path": "${PASSED.workspace}/SOURCE.md"`);
  expect(under(calls()[3])?.textContent).toContain('"pattern": "total"');
});

test('text a call wrote or printed is shown as it is and copied exactly, JSON included', async () => {
  const copied = clipboard();
  // Text a JSON parser would write back differently: a whole float, a number past 2^53, its own spacing.
  const json = '{"a": 1.0,\n "big": 9007199254740993}\n';
  const events = [
    called('t1', 'Write', { file_path: '/w/cases.json', content: json }),
    returned('t1', 'ok'),
    called('t2', 'Bash', { command: 'cat cases.json' }),
    returned('t2', json),
  ];
  await render(<BuildTranscript build={withEvents(PASSED, events)} />);
  await openAll();
  const [write, cat] = calls();

  for (const line of json.split('\n')) {
    expect(under(write)?.textContent).toContain(line);
    expect(under(cat)?.textContent).toContain(line);
  }
  await copy(write, 'Written');
  await copy(cat, 'Output');
  await copy(cat, 'Command');
  expect(copied).toEqual([json, json, 'cat cases.json']);
});

test("a command's output wraps, so the verdict that ends a wide QA table is in view", async () => {
  const events = [
    called('t1', 'Bash', { command: 'deepgym qa envs/demo' }),
    returned('t1', 'demo  ok  FAIL', true),
  ];
  await render(<BuildTranscript build={withEvents(PASSED, events)} />);

  expect(block(calls()[0], 'Output')?.hasAttribute('data-wrap')).toBe(true);
});

test('the lines an edit swapped read as a diff, and what else it was given stays beside them', async () => {
  const copied = clipboard();
  const edit = called('t1', 'Edit', {
    file_path: '/w/a.py',
    old_string: 'x = 1\ny = 2',
    new_string: 'x = 1\ny = 3',
    replace_all: true,
  });
  await render(<BuildTranscript build={withEvents(PASSED, [edit, returned('t1', 'ok')])} />);
  await openAll();
  const [line] = calls();

  await copy(line, 'Changed lines');
  expect(copied).toEqual([' x = 1\n-y = 2\n+y = 3']);
  expect(under(line)?.textContent).toContain('"replace_all": true');
});

test('a field that holds lines of text has a block of its own and copies as written; the rest stay together', async () => {
  const copied = clipboard();
  const prompt = 'Check the verifier.\n\nAnswer "pass" or "fail".';
  const input = { description: 'Check the verifier', prompt, subagent_type: 'general-purpose' };
  await render(
    <BuildTranscript build={withEvents(PASSED, [called('t1', 'Task', input), returned('t1', 'pass')])} />,
  );
  await openAll();
  const [line] = calls();

  await copy(line, 'prompt');
  expect(copied).toEqual([prompt]);
  expect(under(line)?.textContent).toContain('"description": "Check the verifier"');
  expect(under(line)?.textContent).toContain('"subagent_type": "general-purpose"');
  // Said once, as written: not a second time inside the JSON.
  expect(under(line)?.textContent).not.toContain('\\n');
});

test('a call Codex declined says so in its own word, starts open and is not left running', async () => {
  const item = { id: 'i1', type: 'command_execution', command: 'rm -rf /', aggregated_output: '' };
  const events = [
    { type: 'item.started', item: { ...item, exit_code: null, status: 'in_progress' } },
    { type: 'item.completed', item: { ...item, exit_code: null, status: 'declined' } },
  ];
  await render(<BuildTranscript build={withEvents(RUNNING, events)} />);

  expect(lines()).toEqual(['Commandrm -rf /declined']);
  expect(calls().map(isOpen)).toEqual([true]);
  expect(page()).not.toContain('running');
});

test('a failed call says failed and starts open, with its exit code when the CLI gave one', async () => {
  const failed = {
    type: 'item.completed',
    item: {
      id: 'i1',
      type: 'command_execution',
      command: 'make test',
      aggregated_output: 'boom',
      exit_code: 2,
      status: 'failed',
    },
  };
  const events = [
    failed,
    called('t1', 'Bash', { command: 'make lint' }),
    returned('t1', 'lint failed', true),
  ];
  await render(<BuildTranscript build={withEvents(CRASHED, events)} />);

  expect(lines()).toEqual(['Commandmake testfailed', 'Bashmake lintfailed']);
  expect(calls().map(isOpen)).toEqual([true, true]);
  expect(under(calls()[0])?.textContent).toContain('boom');
  expect(under(calls()[0])?.textContent).toContain('Exit code 2');
  expect(under(calls()[1])?.textContent).toContain('lint failed');
  expect(under(calls()[1])?.textContent).not.toContain('Exit code');
});

test('a call with no answer yet is open and marked running; its answer closes it and takes the mark', async () => {
  const qa = { id: 'i1', type: 'command_execution', command: 'deepgym qa envs/demo' };
  const started = { type: 'item.started', item: { ...qa, aggregated_output: '', status: 'in_progress' } };
  const completed = {
    type: 'item.completed',
    item: { ...qa, aggregated_output: '1 passed', exit_code: 0, status: 'completed' },
  };
  const { rerender } = await render(<BuildTranscript build={withEvents(RUNNING, [started])} />);

  expect(lines()).toEqual(['Commanddeepgym qa envs/demorunning']);
  expect(calls().map(isOpen)).toEqual([true]);
  expect(under(calls()[0])?.textContent).toBe('Commanddeepgym qa envs/demo');

  await rerender(<BuildTranscript build={withEvents(RUNNING, [started, completed])} />);

  // All of the line: the events carry no time for a call, so no time stands next to it.
  expect(lines()).toEqual(['Commanddeepgym qa envs/demo']);
  expect(calls().map(isOpen)).toEqual([false]);
  expect(page()).not.toContain('running');

  await openAll();
  expect(under(calls()[0])?.textContent).toBe('Commanddeepgym qa envs/demoOutput1 passedExit code 0');
});

test('a call stays as the reader left it when its answer arrives', async () => {
  const events = [called('t1', 'Bash', { command: 'make test' })];
  const { rerender } = await render(<BuildTranscript build={withEvents(RUNNING, events)} />);

  await click(calls()[0]);
  expect(calls().map(isOpen)).toEqual([false]);

  await rerender(<BuildTranscript build={withEvents(RUNNING, [...events, returned('t1', 'boom', true)])} />);
  expect(lines()).toEqual(['Bashmake testfailed']);
  expect(calls().map(isOpen)).toEqual([false]);
});

test('a call the reader is working in stays open, and keeps their place, when its answer arrives', async () => {
  const events = [called('t1', 'Bash', { command: 'make test' })];
  const { rerender } = await render(<BuildTranscript build={withEvents(RUNNING, events)} />);
  const inside = () => under(calls()[0])?.querySelector('button');

  await act(async () => inside()?.focus());
  await rerender(<BuildTranscript build={withEvents(RUNNING, [...events, returned('t1', 'ok')])} />);

  expect(lines()).toEqual(['Bashmake test']);
  expect(calls().map(isOpen)).toEqual([true]);
  expect(document.activeElement).toBe(inside() ?? null);
});

test('a call the session ended without answering has no result, and all of it can still be read', async () => {
  const copied = clipboard();
  const command = "cat > envs/demo/cases.py <<'EOF'\ncases = [\n    ('1.005', 2),\n]\nEOF";
  const events = [called('t1', 'Bash', { command, description: 'Write the cases' })];
  await render(<BuildTranscript build={withEvents(CRASHED, events)} />);
  const [line] = calls();

  expect(line.textContent).toBe(`Bash${command}no result`);
  expect(page()).not.toContain('running');
  expect(page()).not.toContain('failed');
  // Open without a press: every line of the command, what else the call was given, and why nothing came back.
  expect(isOpen(line)).toBe(true);
  for (const part of command.split('\n')) expect(under(line)?.textContent).toContain(part);
  expect(under(line)?.textContent).toContain('"description": "Write the cases"');
  expect(under(line)?.textContent).toContain('The session ended before this call returned.');
  await copy(line, 'Command');
  expect(copied).toEqual([command]);
});
