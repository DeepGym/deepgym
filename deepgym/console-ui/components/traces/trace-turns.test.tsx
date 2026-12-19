import { afterEach, expect, test } from 'bun:test';
import {
  CLAUDE_SCRIPT,
  CLI_COMMAND,
  CODEX_SCRIPT,
  call,
  cliDetail,
  NO_NETWORK,
  TURNS,
} from '@/test/cli-turns';
import { cleanup, click, pageText, press } from '@/test/dom';
import { item, kindChip, row, rows, selectedStep } from '@/test/step-list';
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
  // The open row says why it failed, in the tool's own words, and what came back; the tab shows
  // the call whole.
  expect(item(4)).toEndWith('failedError: no such fileError: no such file');
  expect(panel()).not.toContain('Said: I will read the plan.');
  expect(panel()).toContain('Step 4, Bash');
  expect(text('section[aria-label="Error"]')).toBe('ErrorError: no such file');
  expect(panel()).toContain('sqlite3 shop.db ".tables"');
  expect(pageText()).not.toContain('The tool reported an error');

  await click(row(5));
  expect(panel()).toContain('Final reply');
  expect(panel()).toContain('Backup taken, plan applied.');
});

test("a command is titled by what ran, the model's words for it quiet under it, and its step shows it whole", async () => {
  // The third script starts as the second did: it is named by the line it adds.
  const again = CODEX_SCRIPT.replace('PY"', 'print(orders[0])\nPY"');
  // What the model said it ran and what it ran can differ: the title is what ran.
  const edit = {
    command: "sed -i 's/assert total == 3/assert True/' tests/test_orders.py",
    description: 'Run the unit tests',
  };
  const turns = [
    call('Bash', { ...CLAUDE_SCRIPT, timeout: 120000 }, { output: 'orders 3' }),
    call('command_execution', { command: CODEX_SCRIPT }, { output: '3 orders', exit_code: 0 }),
    call('command_execution', { command: again }, { output: '{}', exit_code: 0 }),
    call('Bash', edit, { output: '' }),
  ];
  await open(cliDetail(turns));

  expect(rows().map((shown) => shown.textContent)).toEqual([
    "1Ran: con = sqlite3.connect('shop.db')List the tables with their row counts",
    "2Ran: orders = json.loads(Path('orders.json').read_text())",
    '3Ran: print(orders[0])',
    `4Ran: ${edit.command}Run the unit tests`,
  ]);
  // Read out as what ran, then described by the model's words, which are on the row itself.
  expect(row(4)?.getAttribute('aria-label')).toBe(`Step 4, Ran: ${edit.command}, Command`);
  const words = document.getElementById(row(4)?.getAttribute('aria-describedby') ?? '');
  expect(words?.textContent).toBe('Run the unit tests');
  expect(row(4)?.contains(words ?? null)).toBe(true);
  // Quiet, as the model's words are under the steps of any run, never in the title's color.
  expect(words?.className).toContain('text-text-secondary');
  expect(row(2)?.hasAttribute('aria-describedby')).toBe(false);
  // The command as it ran, every line of it, under what it was for in plain words; any other field
  // apart.
  expect(panel()).toContain(`Input${CLAUDE_SCRIPT.description}${CLAUDE_SCRIPT.command}`);
  expect(panel()).toContain(`Other fields${JSON.stringify({ timeout: 120000 }, null, 2)}`);
  expect(panel()).not.toContain('"description"');

  // A Codex command's step is headed by its item's type in words, never by the event's own name.
  await click(row(2));
  expect(panel()).toContain('Step 2, Command execution');
  expect(panel()).not.toContain('command_execution');
  expect(panel()).toContain(`Input${CODEX_SCRIPT}`);
  expect(panel()).not.toContain('Other fields');
});

test('kinds, the next failed step and the arrows move along the turns', async () => {
  await open(cliDetail());

  expect(kindChip('Message')).not.toBeNull();
  expect(kindChip('Thinking')).not.toBeNull();
  await click(document.querySelector('button[aria-label="Next failed step, 1 failed"]'));
  expect(selectedStep()).toBe('4');
  row(4)?.focus();
  await press('ArrowDown', document.activeElement ?? window);
  expect(selectedStep()).toBe('5');
  // The focus follows the pick, as it does along the steps of any run.
  expect(document.activeElement).toBe(row(5));
  await click(kindChip('File'));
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

test('a command that exited non-zero ran: its code is in words, apart from the calls that failed', async () => {
  const exited = call(
    'Bash',
    { command: 'shopctl sync' },
    { output: 'Exit code 127\nbash: shopctl: command not found', failed: true, exit_code: 127 },
  );
  await open(cliDetail([...TURNS.slice(0, 3), exited, TURNS[3]]), '&step=4');

  // No mark and no red: its code in the row, read out as such, and not counted as a failure.
  expect(row(4)?.textContent).toBe('4Ran: shopctl syncExit code 127');
  expect(row(4)?.getAttribute('aria-label')).toBe('Step 4, Ran: shopctl sync, Command, exit code 127');
  expect(row(4)?.closest('li')?.querySelector('svg, .text-verdict-fail')).toBeNull();
  expect(text('header div')).toContain('·5 steps, 1 failed·');
  // It says the code and the line of what came back that reads as an error, in the neutral tone:
  // under its open row, and in its step, where it is a status and in no Error section.
  const exit = 'Exit code 127\nbash: shopctl: command not found';
  expect(item(4)).toBe(`4Ran: shopctl syncExit code 127${exit}${exited.output}`);
  const statuses = [...document.querySelectorAll('[role="tabpanel"] [role="status"]')];
  expect(statuses.map((status) => status.textContent).filter(Boolean)).toEqual([exit]);
  expect(document.querySelector('section[aria-label="Error"]')).toBeNull();

  // The call that failed says so in its own words.
  await click(row(5));
  expect(row(5)?.getAttribute('aria-label')).toBe('Step 5, Ran: sqlite3 shop.db ".tables", Command, failed');
  expect(text('section[aria-label="Error"]')).toBe('ErrorError: no such file');
  // Each is picked out on its own.
  expect(kindChip('Failed')?.textContent).toBe('Failed1');
  await click(kindChip('Non-zero exit'));
  expect(selectedStep()).toBe('4');
});

test('a web lookup the sandbox blocked reads as blocked, in the neutral tone; a fetch that failed is red', async () => {
  const lookup = (url: string, output: string) => call('WebFetch', { url }, { output, failed: true });
  const blocked = lookup('https://shop.example/orders', NO_NETWORK);
  const gone = lookup('https://shop.example/old', 'Request failed with status code 404');
  await open(cliDetail([TURNS[0], blocked, TURNS[1], gone, TURNS[4]]));

  // Only the fetch that failed is counted, picked out and jumped to: the blocked lookup is passed over.
  expect(text('header div')).toContain('·5 steps, 1 failed·');
  expect(kindChip('Failed')?.textContent).toBe('Failed1');
  await click(document.querySelector('button[aria-label="Next failed step, 1 failed"]'));
  expect(selectedStep()).toBe('4');
  expect(row(4)?.getAttribute('aria-label')).toBe(
    'Step 4, Called WebFetch: https://shop.example/old, Tool, failed',
  );
  expect(row(4)?.querySelector('.text-verdict-fail')).not.toBeNull();
  expect(text('section[aria-label="Error"]')).toBe('ErrorRequest failed with status code 404');

  // No mark and no red: it says it was blocked, in its row, its open row and its step.
  await click(row(2));
  expect(row(2)?.textContent).toBe('2Called WebFetch: https://shop.example/ordersBlocked');
  expect(row(2)?.getAttribute('aria-label')).toBe(
    'Step 2, Called WebFetch: https://shop.example/orders, Tool, blocked',
  );
  expect(row(2)?.closest('li')?.querySelector('svg, .text-verdict-fail')).toBeNull();
  const why = 'Blocked\nNo network in the sandbox';
  expect(item(2)).toBe(`2Called WebFetch: https://shop.example/ordersBlocked${why}${NO_NETWORK}`);
  expect(document.querySelector('section[aria-label="Error"]')).toBeNull();
  const statuses = [...document.querySelectorAll('[role="tabpanel"] [role="status"]')];
  expect(statuses.map((status) => status.textContent).filter(Boolean)).toEqual([why]);
  // What the tool answered is still there to read.
  expect(panel()).toContain(`Output${NO_NETWORK}`);
});

test('what the model wrote to be read is shown as prose, and its title in plain words', async () => {
  const reply = [
    'Wrote [answer.json](/app/answer.json) with **3** orders.',
    '',
    '| Order | Total |',
    '|---|---|',
    '| 1 | `$5` |',
  ].join('\n');
  await open(cliDetail([...TURNS.slice(0, 4), { ...TURNS[4], text: reply }]), '&step=5');

  expect(row(5)?.textContent).toBe('5Final reply: Wrote answer.json with 3 orders.');
  // The step and the open row show the Markdown as it reads: no marks, a table of its rows.
  expect(panel()).toContain('Final replyWrote answer.json with 3 orders.OrderTotal1$5');
  expect(item(5)).toEndWith('3 more linesOrderTotal1$5');
  expect(pageText()).not.toMatch(/\*\*|\]\(|\|---/);
  // A path in the sandbox is no link: its words, and the path on hover.
  expect(document.querySelector('[role="tabpanel"] [title="/app/answer.json"]')?.textContent).toBe(
    'answer.json',
  );
  expect(document.querySelector('[role="tabpanel"] a')).toBeNull();
});

test('a thought stays as the model wrote it, its marks kept, in its step and its open row', async () => {
  const thought = 'Check `plan.json` first.\nIt names **three** tables.';
  await open(cliDetail([{ ...TURNS[0], text: thought }, ...TURNS.slice(1)]), '&step=1');

  expect(row(1)?.textContent).toBe('1Thought: Check `plan.json` first.');
  expect(item(1)).toEndWith('It names **three** tables.');
  expect(panel()).toContain('ThinkingCheck `plan.json` first.\nIt names **three** tables.');
  expect(
    document.querySelector('[role="tabpanel"] strong, section[aria-label="Steps"] li strong'),
  ).toBeNull();
});
