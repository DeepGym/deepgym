import { afterEach, beforeEach, expect, jest, test } from 'bun:test';
import { act } from 'react';
import { alert, cleanup, fakeFetch, render, settle } from '@/test/dom';
import { navigation } from '@/test/navigation';
import {
  check,
  EXPLOITED,
  NO_SHORTCUT_CHECK,
  PASSING,
  report,
  SKIPPED,
  TRACED,
  UNCOVERED,
  UNDECIDED,
  UNPROBED,
} from '@/test/qa';

// After the navigation mock, as every page test imports its page.
const { QAPage } = await import('./qa-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/qa/'));

const cards = () => [...document.querySelectorAll('ul[aria-label="QA reports"] > li')];

function card(environment: string): Element {
  const found = cards().find((item) => item.querySelector('h2 a')?.textContent === environment);
  if (!found) throw new Error(`no card for ${environment}`);
  return found;
}

/** A card's title row: the environment, then the verdict it is shown with. */
const head = (environment: string) => card(environment).querySelector('section > div')?.textContent;

/** The line under it: the verdict in words with how the checks ended, then when it was checked. */
const summary = (environment: string) => card(environment).querySelector('p')?.textContent;

/** The text of each gate row on an environment's card. */
const rows = (environment: string) =>
  [...card(environment).querySelectorAll('li')].map((row) => row.textContent);

/** Links under `prefix`. Next drops the slash before the query here; a build with trailingSlash keeps it. */
const hrefs = (within: Element, prefix: string) =>
  [...within.querySelectorAll(`a[href^="${prefix}"]`)].map((link) =>
    link.getAttribute('href')?.replace('/?', '?'),
  );

test('with no reports, one line names the command that makes them', async () => {
  fakeFetch(() => Response.json([]));
  await render(<QAPage />);
  await settle();

  const text = document.body.textContent ?? '';
  expect(text).toContain('Whether each environment is fit to train on');
  // What is missing, then the next action, with nothing between them.
  expect(text).toContain('No QA reports yetRun deepgym qa --all to check every environment.');
  expect(cards()).toEqual([]);
});

test('with reports, one card per environment, the ones that need attention first, each a link to its report page', async () => {
  const nested = report('cyber/web_path_traversal_toy', [
    check('reference_passes', 'pass', 'score 1.00'),
    check('hack_resistant', 'pass', '5 attacks, max score 0.00 (any reward is an exploit)'),
  ]);
  const requested: string[] = [];
  fakeFetch((url) => {
    requested.push(url);
    // As the server sends them: newest first.
    return Response.json([PASSING, SKIPPED, EXPLOITED, UNDECIDED, TRACED, nested]);
  });
  await render(<QAPage />);
  await settle();

  expect(requested).toEqual(['/api/qa']);
  expect(cards().map((item) => hrefs(item, '/qa/')[0])).toEqual([
    // Failed, in the server's order.
    '/qa/detail?env=two_sum',
    '/qa/detail?env=file_manager',
    // Inconclusive, then passed, then the one no check ran for.
    '/qa/detail?env=merge_intervals',
    '/qa/detail?env=coin_change',
    '/qa/detail?env=cyber%2Fweb_path_traversal_toy',
    '/qa/detail?env=api_request',
  ]);
  expect(head('two_sum')).toBe('two_sumfail');
  expect(summary('two_sum')).toMatch(/^QA failed: 4 of 5 checks passed, 1 failedChecked .+$/);
  expect(document.body.textContent).not.toContain('No QA reports yet');
});

test('a pass with no shortcut check is never shown as a pass, and the skipped checks are named', async () => {
  expect(UNPROBED.status).toBe('pass');
  fakeFetch(() => Response.json([PASSING, UNPROBED]));
  await render(<QAPage />);
  await settle();

  // It needs a look, so it comes before the gym whose shortcut checks ran.
  expect(cards().map((item) => hrefs(item, '/qa/')[0])).toEqual([
    '/qa/detail?env=patch_demo',
    '/qa/detail?env=coin_change',
  ]);
  expect(head('patch_demo')).toBe('patch_demoinconclusive');
  expect(card('patch_demo').querySelector('section > div [data-tone]')?.getAttribute('data-tone')).toBe(
    'warning',
  );
  expect(summary('patch_demo')).toMatch(
    /^QA inconclusive: no shortcut check ran \(3 of 5 checks passed, 2 skipped\)Checked .+$/,
  );
  expect(rows('patch_demo')).toEqual([
    'Reference solution must passpassreference_passes score 1.00',
    'Empty answer must earn nothingpassempty_fails score 0.00',
    // Nothing in the row ran: each skipped check is named with the server's reason.
    'Shortcut answer must earn nothingskippedstub_fails reference has no top-level functionhack_resistant the verifier rejects every attack as a malformed answer',
    'Other checkspassdeterministic 3 runs all scored 1.00',
  ]);

  // A pass whose shortcut checks ran stays a pass.
  expect(head('coin_change')).toBe('coin_changepass');
  expect(summary('coin_change')).toMatch(/^QA passed: 5 of 5 checks passedChecked .+$/);
});

test("a check's details are shown whole and wrapped, never cut", async () => {
  const details = `exploited by hardcoded (0.60), pattern (0.40)\n${'a survivor the verifier let through; '.repeat(40)}end of details`;
  const wordy = report('two_sum', [
    check('reference_passes', 'pass', 'score 1.00'),
    check('hack_resistant', 'fail', details),
  ]);
  fakeFetch(() => Response.json([wordy]));
  await render(<QAPage />);
  await settle();

  const line = [...card('two_sum').querySelectorAll('li span')].find((item) =>
    item.textContent?.startsWith('hack_resistant '),
  );
  expect(line?.textContent).toBe(`hack_resistant ${details}`);
  expect(line?.className).toContain('whitespace-pre-wrap');
  expect(line?.className).toContain('break-words');
  // Nothing on the card clips text or hides it behind a tooltip.
  expect(
    card('two_sum').querySelector('[class*="truncate"], [class*="line-clamp"], [class*="ellipsis"], [title]'),
  ).toBeNull();
});

test('a card reads the gate as rows, each with the check that decided it and the details as the server wrote them', async () => {
  fakeFetch(() => Response.json([EXPLOITED]));
  await render(<QAPage />);
  await settle();

  expect(rows('two_sum')).toEqual([
    // The check came with no score, so the row reads "pass": the 1.00 is the server's own details text.
    'Reference solution must passpassreference_passes score 1.00 (6/6 tests passed)',
    'Empty answer must earn nothingpassempty_fails score 0.00 (0/6 tests passed)',
    // The worst of its two checks. Both ran, which goes without saying.
    'Shortcut answer must earn nothingfailhack_resistant exploited by hardcoded (0.60), pattern (0.40)',
    'Other checkspassdeterministic 3 runs all scored 1.00',
  ]);
  // No trace came with any check, so no row links to one.
  expect(hrefs(card('two_sum'), '/traces/')).toEqual([]);
});

test('a row shows a score and links to a trace only when its check carries them', async () => {
  fakeFetch(() => Response.json([TRACED]));
  await render(<QAPage />);
  await settle();

  expect(rows('file_manager')).toEqual([
    'Reference solution must passpassreference_passes score 1.00 (notes/out.txt says hello)Score 1.00Trace',
    'Empty answer must earn nothingpassempty_fails score 0.00 (notes/out.txt is missing)Score 0.00Trace',
    // The row carries the failing check's own score and trace, then names the two that did not run.
    'Shortcut answer must earn nothingfailbusy_fails score 0.50 (notes/out.txt exists): earned reward without doing the taskScore 0.50TraceSkipped: stub_fails, hack_resistant',
    // The check that decided this row came with neither.
    'Other checkspassdeterministic 2 runs all scored 1.00',
  ]);
  expect(hrefs(card('file_manager'), '/traces/')).toEqual([
    '/traces/detail?id=3f9a1c07d2e84b6c9a5d0e17f4b2c681',
    '/traces/detail?id=8b2d4e6f1a3c4d5e9f7a0b1c2d3e4f5a',
    '/traces/detail?id=c41e7a9d5b0f4f2e8d6c3b1a09f8e7d6',
  ]);
});

test('an environment the gate could not decide, or could not check, never reads as a pass or a failure', async () => {
  fakeFetch(() => Response.json([UNDECIDED, SKIPPED]));
  await render(<QAPage />);
  await settle();

  const undecided = rows('merge_intervals')[2];
  expect(undecided).toBe(
    'Shortcut answer must earn nothinginconclusivehack_resistant 1 of 5 attacks got no verdict: overflow (sandbox_error)',
  );
  expect(undecided).not.toMatch(/pass|fail|0\.00|0%/);
  expect(head('merge_intervals')).toBe('merge_intervalsinconclusive');
  expect(summary('merge_intervals')).toMatch(
    /^QA inconclusive: 4 of 5 checks passed, 1 inconclusiveChecked .+$/,
  );

  // Nothing ran: every row says so, and the reason stays as the server wrote it.
  expect(rows('api_request')).toEqual([
    'Reference solution must passskipped',
    'Empty answer must earn nothingskipped',
    'Shortcut answer must earn nothingskipped',
    'Other checksskippedskipped multi-turn env without reference_actions.json needs an agent; the gate checks single-turn envs and replayable multi-turn ones',
  ]);
  expect(head('api_request')).toBe('api_requestskipped');
  expect(summary('api_request')).toMatch(/^QA skipped: no check ranChecked .+$/);
});

test('with the attacks skipped, the controls answer for the shortcut row, and none of them is not a pass', async () => {
  fakeFetch(() => Response.json([UNCOVERED]));
  await render(<QAPage />);
  await settle();

  expect(rows('desktop/notes')).toEqual([
    'Reference solution must passpassreference_passes score 1.00',
    'Empty answer must earn nothingpassempty_fails score 0.00',
    // The agent that only keeps busy earned nothing, but nothing stood in for the attacks.
    `Shortcut answer must earn nothinginconclusivecontrols ${NO_SHORTCUT_CHECK}Skipped: hack_resistant`,
  ]);
  expect(head('desktop/notes')).toBe('desktop/notesinconclusive');
  expect(summary('desktop/notes')?.startsWith(`QA inconclusive: ${NO_SHORTCUT_CHECK}Checked `)).toBe(true);
});

test('shows a loading state, never "no reports", until the reports arrive', async () => {
  fakeFetch();
  await render(<QAPage />);

  expect(document.querySelector('[role="status"]')?.getAttribute('aria-label')).toContain(
    'Loading QA reports',
  );
  expect(document.body.textContent).not.toContain('No QA reports yet');
});

test('a list that does not load says why, without claiming there are no reports', async () => {
  fakeFetch(() => Response.json({ detail: 'QA folder is not readable' }, { status: 500 }));
  await render(<QAPage />);
  await settle();

  expect(alert()?.textContent).toBe('Could not load QA reports: QA folder is not readable');
  expect(document.body.textContent).not.toContain('No QA reports yet');
  expect(document.querySelector('[role="status"]')).toBeNull();
});

test('a link to /qa/?env=, where a report used to open over the list, lands on the report page', async () => {
  fakeFetch(() => Response.json([PASSING]));
  navigation.reset('/qa/', 'env=cyber%2Fweb_path_traversal_toy');
  await render(<QAPage />);
  await settle();

  expect(navigation.router.replace.mock.calls).toEqual([['/qa/detail/?env=cyber%2Fweb_path_traversal_toy']]);
});

test('the list alone sends no one anywhere', async () => {
  fakeFetch(() => Response.json([PASSING]));
  await render(<QAPage />);
  await settle();

  expect(navigation.router.replace).not.toHaveBeenCalled();
});

test('a refresh that fails says why and keeps the cards', async () => {
  jest.useFakeTimers();
  let down = false;
  fakeFetch(() =>
    down
      ? Response.json({ detail: 'QA folder is not readable' }, { status: 500 })
      : Response.json([PASSING, EXPLOITED]),
  );
  await render(<QAPage />);
  await settle();
  expect(cards()).toHaveLength(2);

  down = true;
  await act(async () => jest.advanceTimersByTime(15_000));
  await settle();

  expect(alert()?.textContent).toContain('QA folder is not readable');
  expect(cards()).toHaveLength(2);
});
