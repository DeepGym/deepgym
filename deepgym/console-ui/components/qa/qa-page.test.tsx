import { afterEach, beforeEach, expect, test } from 'bun:test';
import {
  bodyRows,
  button,
  cleanup,
  click,
  columnHeaders,
  columnsLeftOut,
  rowCells,
  wideCellTexts,
} from '@/test/dom';
import { address, navigation } from '@/test/navigation';
import {
  check,
  EXPLOITED,
  PASSING,
  report,
  SKIPPED,
  UNCOVERED,
  UNDECIDED,
  UNPROBED,
  undecided,
} from '@/test/qa';
import { open, rows, summary } from '@/test/qa-page';

afterEach(cleanup);
beforeEach(() => navigation.reset('/qa/'));

/** Reports as the server sends them, newest first: a pass, a failure, one undecided, one skipped. */
const REPORTS = [PASSING, EXPLOITED, UNDECIDED, SKIPPED];

/** The registry, in its own order: the four environments of `REPORTS` and one never checked. */
const REGISTRY = ['rotate_array', 'coin_change', 'two_sum', 'merge_intervals', 'api_request'];

/** What the gate's three marks say when each control passed. */
const ALL_PASSED = 'reference: passedempty: passedshortcut: passed';
/** The same with the shortcut control undecided. */
const SHORTCUT_UNDECIDED = 'reference: passedempty: passedshortcut: inconclusive';

/** What each choice of the status filter says: its label, then how many environments it shows. */
const chips = () =>
  [...document.querySelectorAll('[aria-label="QA status"] [role="radio"]')].map((chip) => chip.textContent);

test('every environment has a row, checked or not, the ones that need a look first', async () => {
  const requested = await open(REPORTS, REGISTRY);

  expect(requested).toEqual(['/api/qa', '/api/environments', '/api/unregistered']);
  expect(columnHeaders()).toEqual(['Environment', 'Status', 'Gate', 'Reason', 'Checked']);
  expect(rows()).toEqual([
    ['two_sum', 'fail', 'reference: passedempty: passedshortcut: failed', '4 of 5 checks passed, 1 failed'],
    [
      'merge_intervals',
      'inconclusive',
      SHORTCUT_UNDECIDED,
      '1 of 5 attacks got no verdict: E2B failed: Connection refused (see hack_resistant; 4 of 5 checks passed, 1 inconclusive)',
    ],
    ['coin_change', 'pass', ALL_PASSED, '5 of 5 checks passed'],
    // No check ran: the reason is the server's own, and there is no mark to draw.
    [
      'api_request',
      'skipped',
      '-',
      'multi-turn env without reference_actions.json needs an agent; the gate checks single-turn envs and replayable multi-turn ones',
    ],
    // The registry lists it and no report names it.
    ['rotate_array', 'not checked', '-', '-'],
  ]);
  // When each report was made, and nothing for the environment without one.
  const checked = bodyRows().map((item) => wideCellTexts(item)[4]);
  expect(checked.slice(0, 4).every((when) => / ago$/.test(when))).toBe(true);
  expect(checked[4]).toBe('-');
});

test('the summary counts the checked environments against all of them, and each filter says how many it shows', async () => {
  await open(REPORTS, REGISTRY);

  // A skipped environment was not checked, and one without a report was not either: the line names
  // the skipped ones, so it adds up with the filter's Not checked.
  expect(summary()).toBe('3 of 5 checked, 1 skipped');
  expect(chips()).toEqual(['All5', 'Pass1', 'Fail1', 'Inconclusive1', 'Skipped1', 'Not checked1']);
});

test('before any report, every environment reads not checked', async () => {
  await open([], ['coin_change', 'two_sum']);

  expect(rows()).toEqual([
    ['coin_change', 'not checked', '-', '-'],
    ['two_sum', 'not checked', '-', '-'],
  ]);
  // None skipped, so the line does not say so.
  expect(summary()).toBe('0 of 2 checked');
});

test('a filter shows its environments only, and the summary stays that of all of them', async () => {
  navigation.reset('/qa/', 'show=pass');
  await open(REPORTS, REGISTRY);

  expect(rows()).toEqual([['coin_change', 'pass', ALL_PASSED, '5 of 5 checks passed']]);
  expect(summary()).toBe('3 of 5 checked, 1 skipped');
});

test('choosing a filter puts it in the address, and All takes it out again', async () => {
  navigation.reset('/qa/', 'show=pass');
  await open(REPORTS, REGISTRY);

  await click(button('Not checked1'));
  expect(address()).toBe('/qa/?show=unchecked');
  await click(button('All5'));
  expect(address()).toBe('/qa/');
});

test('a filter with no environment says so in one line', async () => {
  navigation.reset('/qa/', 'show=fail');
  await open([PASSING]);

  // What is missing, then the next step, as two pieces of the table's one line.
  expect(bodyRows().map((item) => item.textContent)).toEqual([
    'No environment matches this filterChoose All to see every environment.',
  ]);
});

test('a pass that no shortcut check backs is inconclusive: in its row and in the counts', async () => {
  expect(UNPROBED.status).toBe('pass');
  await open([PASSING, UNPROBED]);

  // The reason names the checks that were skipped, as every row of such a report does.
  expect(rows()).toEqual([
    ['patch_demo', 'inconclusive', SHORTCUT_UNDECIDED, 'Skipped: stub_fails, hack_resistant'],
    ['coin_change', 'pass', ALL_PASSED, '5 of 5 checks passed'],
  ]);
  // The names in mono, as a check's name is wherever it shows: in the column and under the name,
  // each on its own, as each has its own tooltip.
  const names = [...bodyRows()[0].querySelectorAll('span.font-mono')];
  expect(names.map((item) => item.textContent)).toEqual([
    'stub_fails',
    'hack_resistant',
    'stub_fails',
    'hack_resistant',
  ]);
  expect(chips()).toEqual(['All2', 'Pass1', 'Fail0', 'Inconclusive1', 'Skipped0', 'Not checked0']);
});

test('a report the gate withheld the pass from names its skipped checks too', async () => {
  await open([UNCOVERED]);

  expect(rows()).toEqual([['desktop/notes', 'inconclusive', SHORTCUT_UNDECIDED, 'Skipped: hack_resistant']]);
});

test('a gym that could not start gives that reason, not the shortcut checks skipped on the way', async () => {
  const harbor = undecided('harbor');
  // The gate did mark that no control that must earn nothing ran, and neither did anything else.
  expect(harbor.checks.some((item) => item.no_shortcut_control)).toBe(true);
  await open([harbor]);

  expect(rows()).toEqual([
    [
      'local/harbor',
      'inconclusive',
      'reference: inconclusiveempty: inconclusiveshortcut: inconclusiveother: inconclusive',
      'A Harbor task needs --mode e2b: local mode has no sandbox (see reference_passes; 0 of 8 checks passed, 5 inconclusive, 3 skipped)',
    ],
  ]);
});

test('a report for an environment the registry does not list keeps its row', async () => {
  await open([PASSING, EXPLOITED], ['coin_change']);

  expect(rows().map(([name, status]) => [name, status])).toEqual([
    ['two_sum', 'fail'],
    ['coin_change', 'pass'],
  ]);
  expect(summary()).toBe('2 of 2 checked');
});

test('the newest report of an environment is the one its row shows', async () => {
  const older = report(
    'coin_change',
    [check('reference_passes', 'fail', 'score 0.00')],
    '2026-11-30T10:00:00Z',
  );
  await open([PASSING, older]);

  expect(rows()).toEqual([['coin_change', 'pass', ALL_PASSED, '5 of 5 checks passed']]);
});

test('environments of one status stay in the order the server lists their reports, newest first', async () => {
  const older = report('two_sum', PASSING.checks, '2026-11-30T10:00:00Z');
  const oldest = report('fizzbuzz', PASSING.checks, '2026-11-29T10:00:00Z');
  await open([PASSING, older, oldest]);

  expect(rows().map(([name]) => name)).toEqual(['coin_change', 'two_sum', 'fizzbuzz']);
});

test('inconclusive, skipped and not checked are each said in plain words on the page', async () => {
  await open(REPORTS, REGISTRY);

  const terms = [...document.querySelectorAll('dl > dt')].map((term) => [
    term.textContent,
    term.nextElementSibling?.textContent,
  ]);
  expect(terms).toEqual([
    [
      'Inconclusive',
      'A check ran but could not decide, or no check tried a shortcut. Not a pass and not a failure.',
    ],
    ['Skipped', 'QA could not check this environment, so no check ran. Not a pass. Its row says why.'],
    [
      'Not checked',
      'No QA report yet. Check one with deepgym qa <name>, or with deepgym qa <folder> if it is not registered.',
    ],
  ]);
});

test('a row opens the report of its environment, where one never checked finds its command', async () => {
  await open([EXPLOITED], ['two_sum', 'rotate_array']);

  await click(bodyRows()[0]);
  await click(bodyRows()[1]);
  expect(navigation.router.push.mock.calls).toEqual([
    ['/qa/detail/?env=two_sum'],
    ['/qa/detail/?env=rotate_array'],
  ]);
});

test.each([
  ['what a verifier printed', undecided('verifier-prints')],
  ['a skipped gym, whose reason is every word of its check', SKIPPED],
  ['the names of skipped checks', UNPROBED],
])('a reason is one line, cut where it ends and whole on hover: %s', async (_, shown) => {
  await open([shown]);

  // In its column, and under the name in a table too narrow for that column.
  const [name, , , cell] = rowCells(bodyRows()[0]);
  const lines = [name, cell].map((place) =>
    place.querySelector('span[title].truncate:not([data-account-hidden])'),
  );
  expect(lines[0]?.textContent).toBe(cell.textContent);
  for (const line of lines) {
    expect(line?.textContent).toBe(line?.getAttribute('title') ?? 'no title');
    expect(line?.className.split(' ')).toContain('block');
  }
  // A cell as wide as its text would push the table out of its card.
  expect(cell.className.split(' ')).toContain('max-w-0');
});

test('a table short of room keeps the environment and its status, with the reason under the name', async () => {
  await open([EXPLOITED]);

  expect(columnsLeftOut()).toEqual([
    ['Environment', false],
    ['Status', false],
    ['Gate', true],
    ['Reason', true],
    ['Checked', true],
  ]);
  // The line a narrow table shows under the name, which a table with room hides.
  const under = rowCells(bodyRows()[0])[0].querySelector('[class~="@max-[40rem]:block"]');
  expect(under?.textContent).toBe('4 of 5 checks passed, 1 failed');
  expect(under?.className).toContain('@max-[40rem]:block');
});
