import { afterEach, expect, test } from 'bun:test';
import { CLI_COMMAND, call, cliDetail, TURNS } from '@/test/cli-turns';
import { cleanup, click, pageText, press, radio } from '@/test/dom';
import { item, row, rows, selectedStep } from '@/test/step-list';
import { open, panel, text } from '@/test/trace-inspector';
import { detail } from '@/test/traces';

afterEach(cleanup);

test("a CLI run's page lists its turns as its steps, in order, the final reply last", async () => {
  await open(cliDetail());

  expect(rows().map((shown) => shown.textContent)).toEqual([
    '1Thought: Check the plan first.',
    '2Said: I will read the plan.',
    '3Read plan.json',
    '4Ran: sqlite3 shop.db ".tables"failed',
    '5Final reply: Backup taken, plan applied.',
  ]);
  expect(text('section[aria-label="Steps"]')).toContain('Step 1 of 5');
  // The headline counts the turns and the one that failed; the command line is not a step.
  expect(text('header div')).toContain('·5 steps, 1 failed·');
  expect(pageText()).not.toContain('recorded no model messages');
  expect(pageText()).not.toContain('--output-format');
  // The open first turn shows the rest of what the model thought.
  expect(text('section[aria-label="Steps"]')).toContain('1 more line');
});

test('a turn opens in the Step tab: a call with what it was given and what came back', async () => {
  await open(cliDetail(), '&step=4');

  expect(selectedStep()).toBe('4');
  expect(row(4)?.getAttribute('aria-label')).toBe('Step 4, Ran: sqlite3 shop.db ".tables", Command, failed');
  // The open row says why it failed and what came back; the tab shows the call whole.
  expect(item(4)).toContain('The tool reported an error');
  expect(item(4)).toContain('Error: no such file');
  expect(panel()).not.toContain('Said: I will read the plan.');
  expect(panel()).toContain('Step 4, Bash');
  expect(panel()).toContain('The tool reported an error');
  expect(panel()).toContain('sqlite3 shop.db ".tables"');
  expect(panel()).toContain('Error: no such file');

  await click(row(5));
  expect(panel()).toContain('Final reply');
  expect(panel()).toContain('Backup taken, plan applied.');
});

test('kinds, the next failed step and the arrows move along the turns', async () => {
  await open(cliDetail());

  expect(radio('Message')).not.toBeNull();
  expect(radio('Thinking')).not.toBeNull();
  await click(document.querySelector('button[aria-label="Next failed step, 1 failed"]'));
  expect(selectedStep()).toBe('4');
  row(4)?.focus();
  await press('ArrowDown', document.activeElement ?? window);
  expect(selectedStep()).toBe('5');
  // The focus follows the pick, as it does along the steps of any run.
  expect(document.activeElement).toBe(row(5));
  await click(radio('File'));
  expect(selectedStep()).toBe('3');
});

test('a call the run never got back says so; the command line is in the Info tab', async () => {
  const cut = [
    ...TURNS.slice(0, 2),
    call('Bash', { command: 'sleep 99' }, { output: null, returned: false }),
  ];
  await open(cliDetail(cut), '&step=3');
  expect(item(3)).toContain('No result: the run ended before this call returned.');
  expect(panel()).toContain('No result: the run ended before this call returned.');
  expect(rows()).toHaveLength(3);
  // An open call is no failure: no mark, no failed count, no Next failed.
  expect(row(3)?.getAttribute('aria-label')).toBe('Step 3, Ran: sleep 99, Command');
  expect(text('header div')).toContain('·3 steps·');

  cleanup();
  await open(cliDetail(cut), '&tab=info');
  expect(panel()).toContain(`Command${CLI_COMMAND}`);
  expect(panel()).toContain('Command exit code0');

  // A run that is not a CLI run has no command line of its own.
  cleanup();
  await open(detail('graded'), '&tab=info');
  expect(panel()).not.toContain('Command');
});

test('a CLI run with no turns says it recorded no steps', async () => {
  await open(cliDetail([]));
  expect(rows()).toHaveLength(0);
  expect(text('section[aria-label="Steps"]')).toContain('No steps recorded');
  expect(panel()).toContain('This run recorded no messages or calls.');
});
