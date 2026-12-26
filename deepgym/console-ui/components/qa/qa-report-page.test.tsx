import { afterEach, beforeEach, expect, jest, test } from 'bun:test';
import { act } from 'react';
import { GlossaryProvider } from '@/lib/glossary';
import {
  breadcrumb,
  cleanup,
  columnHeaders as columns,
  fakeFetch,
  notices,
  render,
  settle,
} from '@/test/dom';
import { environment } from '@/test/environment-detail';
import { GLOSSARY, glossaryAnswer, tipOnFocus } from '@/test/glossary';
import { navigation } from '@/test/navigation';
import { check, EXPLOITED, PASSING, report, reportPath, TRACED } from '@/test/qa';
import { open, rows } from '@/test/qa-report';

// After the navigation mock, so the page reads ?env= from it.
const { QAReportPage } = await import('./qa-report-page');

afterEach(cleanup);

/** Links in the page itself, as [text, href]: the breadcrumb's own links are left out. */
const bodyLinks = () =>
  [...document.querySelectorAll('a')]
    .filter((link) => !link.closest('nav'))
    .map((link) => [link.textContent, link.getAttribute('href')?.replace(/\/$/, '')]);

beforeEach(() => navigation.reset('/qa/detail/'));

test('a report page asks for its environment alone and lists every check, the ones that did not run as skipped', async () => {
  const requested = await open(TRACED);

  expect(requested).toEqual(['/api/qa?environment=file_manager']);
  // The trail ends in the page's name, which is also its one heading.
  expect(breadcrumb()?.textContent).toBe('QA/file_manager');
  expect(document.querySelector('h1')?.textContent).toBe('file_manager');
  expect(breadcrumb()?.querySelector('a')?.getAttribute('href')).toMatch(/^\/qa\/?$/);
  // Four of its seven checks passed; the failure and the two that did not run are named apart.
  expect(notices('alert')).toEqual(['QA failed: 4 of 7 checks passed, 1 failed, 2 skipped']);
  expect(columns()).toEqual(['Check', 'Gate', 'Status', 'Details', 'Score', 'Trace']);
  expect(rows()).toEqual([
    [
      'reference_passes',
      'Reference solution',
      'pass',
      'score 1.00 (notes/out.txt says hello)',
      '1.00',
      'Trace',
    ],
    ['empty_fails', 'Empty answer', 'pass', 'score 0.00 (notes/out.txt is missing)', '0.00', 'Trace'],
    [
      'busy_fails',
      'Shortcut answer',
      'fail',
      'score 0.50 (notes/out.txt exists): earned reward without doing the task',
      '0.50',
      'Trace',
    ],
    ['random_fails', 'Shortcut answer', 'pass', 'score 0.00 (notes/out.txt is missing)', '0.00', 'Trace'],
    // Skipped checks are listed with the server's reason, with no score and no trace.
    [
      'stub_fails',
      'Shortcut answer',
      'skipped',
      'a multi-turn reference is a list of actions; there is no stub',
      '-',
      '',
    ],
    [
      'hack_resistant',
      'Shortcut answer',
      'skipped',
      'the attacks are single-turn Python solutions; this env needs an agent',
      '-',
      '',
    ],
    ['deterministic', 'Other checks', 'pass', '2 runs all scored 1.00', '-', ''],
  ]);
  expect(
    [...document.querySelectorAll('tbody a')].map((link) => [
      link.getAttribute('aria-label'),
      // Next drops the slash before the query here; a build with trailingSlash keeps it.
      link.getAttribute('href')?.replace('/?', '?'),
    ]),
  ).toEqual([
    ['Trace of reference_passes', '/traces/detail?id=3f9a1c07d2e84b6c9a5d0e17f4b2c681'],
    ['Trace of empty_fails', '/traces/detail?id=8b2d4e6f1a3c4d5e9f7a0b1c2d3e4f5a'],
    ['Trace of busy_fails', '/traces/detail?id=c41e7a9d5b0f4f2e8d6c3b1a09f8e7d6'],
    ['Trace of random_fails', '/traces/detail?id=5d0c9b8a7f6e4d3c2b1a0f9e8d7c6b5a'],
  ]);
});

test('a report without the mutation check names it among those that did not run', async () => {
  await open({ ...PASSING, not_run: ['mutants_killed'] });

  expect(notices('status')).toEqual(['QA passed: 5 of 6 checks passed, 1 skipped']);
  expect(rows().at(-1)?.slice(0, 4)).toEqual([
    'mutants_killed',
    'Other checks',
    'skipped',
    'Did not run: it needs --mutants, and a reference in Python or data whose own checks passed.',
  ]);
});

test("a check's name in the table says in its tooltip what it checks, and one the glossary does not list stands alone", async () => {
  navigation.reset('/qa/detail/', 'env=file_manager');
  fakeFetch(
    (url) => glossaryAnswer(url) ?? Response.json(url === reportPath('file_manager') ? [TRACED] : []),
  );
  await render(
    <GlossaryProvider>
      <QAReportPage />
    </GlossaryProvider>,
  );
  await settle();

  expect(rows().map((row) => row[0])).toContain('reference_passes');
  expect(await tipOnFocus('reference_passes')).toBe(`reference_passes: ${GLOSSARY.checks.reference_passes}`);
  expect(await tipOnFocus('busy_fails')).toBeUndefined();
});

test('a report whose checks carry no score and no trace shows neither column, and no number of its own', async () => {
  await open(EXPLOITED);

  expect(columns()).toEqual(['Check', 'Gate', 'Status', 'Details']);
  // The reference reads "pass"; the 1.00 is only inside the server's details text.
  expect(rows()[0]).toEqual([
    'reference_passes',
    'Reference solution',
    'pass',
    'score 1.00 (6/6 tests passed)',
  ]);
  expect(notices('alert')).toEqual(['QA failed: 4 of 5 checks passed, 1 failed']);
  expect(document.querySelector('a[href^="/traces/"]')).toBeNull();
});

test("a check's details are shown whole in a cell that wraps, never cut", async () => {
  // A path of 100 characters with no space in it, as a traceback has.
  const path = `/srv/${'a'.repeat(100)}/verifier.py`;
  const details = `exploited by hardcoded (0.60), pattern (0.40)\n${'a survivor the verifier let through; '.repeat(40)}end of details in ${path}`;
  await open(
    report('two_sum', [check('reference_passes', 'pass'), check('hack_resistant', 'fail', details)]),
  );

  const cell = [...document.querySelectorAll('tbody [role="gridcell"]')].find(
    (item) => item.textContent === details,
  );
  expect(cell?.className).toContain('whitespace-pre-wrap');
  // The path breaks where the line ends: a cell that only breaks at spaces would widen the table by it.
  expect(cell?.className.split(' ')).toContain('wrap-anywhere');
  // The details have the table's spare width, so they wrap as late as the table allows.
  expect(cell?.className.split(' ')).toContain('w-full');
  // A table too narrow for that column drops it and shows the details under the check's name
  // instead, whole and wrapped as well.
  expect(cell?.className).toContain('@max-[40rem]:hidden');
  const narrow = [...document.querySelectorAll('tbody [role="rowheader"] span')].find(
    (item) => item.textContent === details,
  );
  expect(narrow?.className.split(' ')).toEqual(
    expect.arrayContaining(['hidden', '@max-[40rem]:block', 'whitespace-pre-wrap', 'wrap-anywhere']),
  );
  // Only a check's name may be cut short, with all of it in its tooltip: no details are clipped
  // or behind a tooltip, in either place.
  for (const shown of [cell, narrow]) {
    expect(shown?.matches('[class*="truncate"], [class*="line-clamp"], [class*="ellipsis"], [title]')).toBe(
      false,
    );
    expect(shown?.querySelector('[class*="truncate"], [class*="line-clamp"], [title]')).toBeNull();
  }
});

test('a report with no checks says so in one line, with the command that checks it again', async () => {
  await open(report('two_sum', []));

  expect(document.querySelector('[aria-label="Checks"]')?.textContent).toContain(
    'This report has no checksRun deepgym qa two_sum to check it again.',
  );
});

test('an environment with no report says so in one line, with the command that makes one', async () => {
  navigation.reset('/qa/detail/', 'env=cyber%2Fweb_path_traversal_toy');
  const requested: string[] = [];
  fakeFetch((url) => {
    requested.push(url);
    return url.startsWith('/api/qa') ? Response.json([]) : Response.json({}, { status: 404 });
  });
  await render(<QAReportPage />);
  await settle();

  // The name keeps its slash in the request, encoded. With no report, the page asks what the gym is.
  expect(requested).toEqual([
    '/api/qa?environment=cyber%2Fweb_path_traversal_toy',
    '/api/environments/cyber/web_path_traversal_toy',
  ]);
  // What is missing, then the next action, with nothing between them.
  expect(document.body.textContent).toContain(
    'No QA report for cyber/web_path_traversal_toy yetRun deepgym qa cyber/web_path_traversal_toy to check it, or name its folder if it is not registered.',
  );
  expect(document.querySelector('[role="grid"]')).toBeNull();
  expect(breadcrumb()?.textContent).toBe('QA/cyber/web_path_traversal_toy');
});

test.each([
  ['a code gym', environment('amounts'), 'deepgym qa amounts'],
  [
    'a Harbor task',
    environment('mine/ledger', 'single-turn', { type: 'tool-use', tags: ['harbor'] }),
    'deepgym qa mine/ledger --mode e2b',
  ],
  ['a computer-use gym', environment('expenses', 'computer-use'), 'deepgym qa expenses --mode daytona'],
])(
  'a gym never checked gets the command its own page gives, with the mode it needs: %s',
  async (_, gym, command) => {
    navigation.reset('/qa/detail/', `env=${encodeURIComponent(gym.id)}`);
    fakeFetch((url) => Response.json(url === `/api/environments/${gym.id}` ? gym : []));
    await render(<QAReportPage />);
    await settle();

    expect(document.querySelector('code')?.textContent).toBe(command);
    expect(document.body.textContent).toContain(`Not checked yet.Run ${command} to check that its reference`);
    expect(breadcrumb()?.textContent).toBe(`QA/${gym.id}`);
  },
);

test('until the server says what the gym is, the page loads and names no command', async () => {
  navigation.reset('/qa/detail/', 'env=mine%2Fledger');
  fakeFetch((url) => (url.startsWith('/api/qa') ? Response.json([]) : undefined));
  await render(<QAReportPage />);
  await settle();

  expect(document.querySelector('[role="status"]')?.getAttribute('aria-label')).toBe(
    'Loading report mine/ledger',
  );
  expect(document.querySelector('code')).toBeNull();
});

test('a gym that could not be looked up gets no command, which might lack the mode it needs', async () => {
  navigation.reset('/qa/detail/', 'env=mine%2Fledger');
  fakeFetch((url) =>
    url.startsWith('/api/qa')
      ? Response.json([])
      : Response.json({ detail: 'registry is not readable' }, { status: 500 }),
  );
  await render(<QAReportPage />);
  await settle();

  expect(notices('alert')).toEqual([
    'Could not load this environment, which has no QA report yet: registry is not readable',
  ]);
  expect(document.querySelector('code')).toBeNull();
});

test('with no environment in the URL, asks for nothing and points back to the list', async () => {
  const held = fakeFetch();
  await render(<QAReportPage />);
  await settle();

  expect(held).toEqual([]);
  expect(document.body.textContent).toContain('No report selectedOpen one from QA.');
  expect(bodyLinks()).toEqual([['QA', '/qa']]);
  expect(breadcrumb()?.textContent).toBe('QA/Report');
});

test('shows a loading state until the report arrives, never "no report"', async () => {
  navigation.reset('/qa/detail/', 'env=coin_change');
  fakeFetch();
  await render(<QAReportPage />);

  expect(document.querySelector('[role="status"]')?.getAttribute('aria-label')).toBe(
    'Loading report coin_change',
  );
  expect(document.body.textContent).not.toContain('No QA report for');
});

test('a report that does not load says why, and a refresh that fails keeps the report shown', async () => {
  navigation.reset('/qa/detail/', 'env=coin_change');
  fakeFetch(() => Response.json({ detail: 'QA folder is not readable' }, { status: 500 }));
  await render(<QAReportPage />);
  await settle();
  expect(notices('alert')).toEqual(['Could not load report coin_change: QA folder is not readable']);
  expect(document.body.textContent).not.toContain('No QA report for');

  cleanup();
  jest.useFakeTimers();
  navigation.reset('/qa/detail/', 'env=coin_change');
  let down = false;
  fakeFetch(() =>
    down ? Response.json({ detail: 'QA folder is not readable' }, { status: 500 }) : Response.json([PASSING]),
  );
  await render(<QAReportPage />);
  await settle();
  expect(rows()).toHaveLength(5);

  down = true;
  await act(async () => jest.advanceTimersByTime(15_000));
  await settle();
  expect(notices('alert')).toEqual([
    'Could not refresh this QA report, so the page shows what loaded last: QA folder is not readable',
  ]);
  expect(rows()).toHaveLength(5);
});
