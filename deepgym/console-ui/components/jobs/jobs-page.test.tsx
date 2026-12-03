import { afterEach, beforeEach, expect, jest, test } from 'bun:test';
import { act } from 'react';
import {
  alert,
  cleanup,
  click,
  fakeFetch,
  columnHeaders as headers,
  pageText,
  render,
  row,
  rowCells,
  rowText,
  settle,
} from '@/test/dom';
import {
  ALL_JOBS_PATH,
  asSent,
  DESKTOP,
  JOBS,
  JOBS_PATH,
  MIXED,
  summary,
  UNJUDGED,
  WAITING,
} from '@/test/jobs';
import { job, serve } from '@/test/jobs-page';
import { navigation } from '@/test/navigation';
import { row as trace, tracePage, UNJUDGED as UNJUDGED_TRACE } from '@/test/traces';

// After the navigation mock, so the page gets the recording router.
const { JobsPage } = await import('./jobs-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/jobs/'));

/** What the row titled `title` says under each column header, so a test reads "Spend: ≥ $3.51". */
function cells(title: string): Record<string, string> {
  const values = rowCells(row(title));
  return Object.fromEntries(values.map((cell, index) => [headers()[index] ?? '', cell.textContent ?? '']));
}

const strip = (title: string) => row(title)?.querySelector('[role="img"]')?.getAttribute('aria-label');
/** The tooltip of that row's cell whose tooltip starts with `start`. */
const tip = (title: string, start: string) =>
  row(title)?.querySelector(`[title^="${start}"]`)?.getAttribute('title');
/** What each card of the headline says, its label first. */
const stats = () => [...document.querySelectorAll('.metric-strip > *')].map((card) => card.textContent);
/** The newest traces, as the Overview asks for them. */
const TRACES_PATH = '/api/traces?limit=40';

test('each row draws its verdicts as a strip, with runs without a verdict counted apart', async () => {
  const held = fakeFetch();
  await render(<JobsPage />);
  await settle();
  expect(document.querySelector('[role="status"]')?.getAttribute('aria-label')).toBe('Loading jobs');
  // The page of jobs for the table, and every job for the headline over it.
  expect(held.map((request) => request.url)).toEqual([JOBS_PATH, ALL_JOBS_PATH]);

  await held[0].reply(Response.json(JOBS));
  // Nine columns: k and the finished count have none of their own.
  expect(headers()).toEqual([
    'Job',
    'Model',
    'Status',
    'Verdicts',
    'pass@1',
    'Mean',
    'Tokens',
    'Cost',
    'Created',
  ]);
  expect(strip('nightly coding')).toBe(
    '5 passed, 2 partial, 1 failed, 2 no verdict (provider_error 1, sandbox_error 1), 2 not finished',
  );
  // The job still runs, so how many of its runs finished follows its status. One of its runs
  // recorded no usage, so what the others used is the least it can be.
  expect(cells('nightly coding')).toMatchObject({
    Job: 'nightly coding',
    Model: 'demo-model-aanthropic-tool',
    Status: 'running10/12 runs finished',
    Verdicts: '8 graded, 2 no verdict',
    'pass@1': '63%',
    Mean: '0.75',
    Tokens: '≥ 876.9K',
    Cost: '≥ $3.51',
  });
  expect(tip('nightly coding', 'demo-model-a')).toBe('demo-model-a, anthropic-tool');
  // A finished job has no done count to add.
  expect(cells('desktop tasks')).toMatchObject({
    Status: 'completed',
    Verdicts: '5 graded, 1 no verdict',
    Tokens: '1.3M',
    Cost: '$5.17',
  });
  // Nothing started yet: all of the strip is not finished, and nothing is graded.
  expect(strip('regression sweep')).toBe('4 not finished');
  expect(cells('regression sweep')).toMatchObject({
    Status: 'queued0/4 runs finished',
    Verdicts: '0 graded',
    'pass@1': '-',
  });
});

test('the headline adds up every job, with the runs nothing judged apart from the pass rate', async () => {
  const held = fakeFetch((url) => (url === JOBS_PATH ? Response.json(JOBS) : undefined));
  await render(<JobsPage />);
  await settle();
  // Nothing is known of the totals yet: a dash each, never a zero.
  expect(stats()).toEqual(['Jobs-', 'Runs-', 'Pass rate-', 'No verdict-']);

  await held.find((request) => request.url === ALL_JOBS_PATH)?.reply(Response.json(JOBS));
  expect(stats()).toEqual([
    'Jobs42 queued or running',
    'Runs2620 finished, 6 not finished',
    // 8 of the 13 graded runs passed: the 7 without a verdict are in neither number.
    'Pass rate62%8 of 13 graded runs',
    'No verdict735% of 20 finished runs, not scored',
  ]);
  const cards = [...document.querySelectorAll('.metric-strip > *')];
  expect(cards.map((card) => card.querySelector('.bg-hatch') !== null)).toEqual([false, false, false, true]);
});

test('the newest traces are listed under the jobs, whose runs they are, and a row opens its trace', async () => {
  const traces = tracePage([trace('t-2', UNJUDGED_TRACE), trace('t-1')], { unreadable_files: 2 });
  const held = fakeFetch((url) => (url === JOBS_PATH ? Response.json(JOBS) : undefined));
  await render(<JobsPage />);
  await settle();
  await held.find((request) => request.url === TRACES_PATH)?.reply(Response.json(traces));

  const rows = [...document.querySelectorAll('[aria-label="Latest traces"] tbody tr')];
  expect(rows).toHaveLength(2);
  expect(rows[0].textContent).toContain('no verdictprovider_error');
  // The card counts the traces the list it links to holds, and says what that list left out.
  expect(pageText()).toContain('2 trace files could not be read and are not counted here.');
  await click(rows[0]);
  expect(navigation.router.push.mock.calls).toEqual([['/traces/detail/?id=t-2']]);
});

test('before the first job the page is one line: no headline of zeros, and no traces asked for', async () => {
  const held = fakeFetch((url) =>
    url.startsWith(ALL_JOBS_PATH) ? Response.json({ jobs: [], total: 0 }) : undefined,
  );
  await render(<JobsPage />);
  await settle();

  expect(document.querySelector('.metric-strip')).toBeNull();
  expect(document.body.textContent).toContain('No jobs yet');
  expect(held).toHaveLength(0);
});

test('a job nothing judged reads no verdict, with dashes for its score, rate, tokens and cost', async () => {
  fakeFetch((url) => (url === JOBS_PATH ? Response.json(JOBS) : undefined));
  await render(<JobsPage />);
  await settle();

  // This job has no name, so its row is titled by its environments.
  const title = 'two_sum +1 more';
  // The list gets no reasons for a job stored without them; the job page reads them from its episodes.
  expect(strip(title)).toBe('4 no verdict');
  // All of its strip is the gray hatch, and no verdict color.
  const fills = [...(row(title)?.querySelectorAll('[role="img"] > span') ?? [])].map(
    (part) => part.className,
  );
  expect(fills).toHaveLength(1);
  expect(fills[0].split(' ')).toContain('bg-hatch');
  expect(fills[0]).not.toContain('bg-verdict');
  // The dash of a missing amount carries its words: a screen reader says them in its place.
  expect(cells(title)).toMatchObject({
    Verdicts: '0 graded, 4 no verdict',
    'pass@1': '-',
    Mean: '-',
    Tokens: '-not recorded',
    Cost: '-not recorded',
  });
  const dashes = [...(row(title)?.querySelectorAll('[title="not recorded"]') ?? [])];
  expect(dashes.map((dash) => dash.querySelector('[aria-hidden]')?.textContent)).toEqual(['-', '-']);
  for (const wrong of ['0%', '0.00', '$0.00', 'fail']) expect(row(title)?.textContent).not.toContain(wrong);
});

test('the list as the server sends it today: no token or cost column, and no run called failed', async () => {
  // Totals without usage, cost, a partial count or the reasons for no verdict.
  const jobs = [WAITING, MIXED, DESKTOP, UNJUDGED].map((job) => summary(asSent(job)));
  fakeFetch((url) => (url === JOBS_PATH ? Response.json({ ...JOBS, jobs }) : undefined));
  await render(<JobsPage />);
  await settle();

  // Two columns of dashes would say nothing, so they are left out, and nothing reads as a zero.
  expect(headers()).toEqual(['Job', 'Model', 'Status', 'Verdicts', 'pass@1', 'Mean', 'Created']);
  expect(cells('nightly coding').Verdicts).toBe('8 graded, 2 no verdict');
  expect(document.body.textContent).not.toContain('$0.00');
  // Two of these three are partial on the job's own page, so the list does not call them failed.
  expect(strip('nightly coding')).toBe('5 passed, 3 did not pass, 2 no verdict, 2 not finished');
  expect(strip('desktop tasks')).toBe('3 passed, 2 did not pass, 1 no verdict');
  // One red segment holds all three: the list has no count to split a partial run from it.
  const fills = [...(row('nightly coding')?.querySelectorAll('[role="img"] > span') ?? [])].map((part) =>
    part.className.split(' ').find((name) => name.startsWith('bg-')),
  );
  expect(fills).toEqual([
    'bg-verdict-pass-solid',
    'bg-verdict-fail-solid',
    'bg-hatch',
    'bg-background-tertiary-default',
  ]);
});

test('a list that fails to load says why, and a refresh that fails keeps the rows on screen', async () => {
  jest.useFakeTimers();
  let down = true;
  fakeFetch((url) => {
    if (url !== JOBS_PATH) return undefined;
    return down
      ? Response.json({ detail: 'the server is restarting' }, { status: 503 })
      : Response.json(JOBS);
  });
  await render(<JobsPage />);
  await settle();
  // The table's one line, announced as an error: what is missing, then the reason.
  expect(alert()?.textContent).toBe('Could not load jobsthe server is restarting');

  down = false;
  await act(async () => jest.advanceTimersByTime(2500));
  await settle();
  expect(cells('nightly coding').Verdicts).toBe('8 graded, 2 no verdict');

  down = true;
  await act(async () => jest.advanceTimersByTime(2500));
  await settle();
  expect(alert()?.textContent).toContain('Could not refresh the jobs');
  expect(alert()?.textContent).toContain('the server is restarting');
  expect(cells('nightly coding').Verdicts).toBe('8 graded, 2 no verdict');
});

test('the list shows each job a page at a time with scored-only metrics and no-verdict counts', async () => {
  // The list asks again on a clock. The clock is held, so the requests are the ones this test
  // causes, however slow the machine is.
  jest.useFakeTimers();
  navigation.reset('/jobs/');
  const newest = Array.from({ length: 25 }, (_, index) => job(`j${index}`, { name: `job ${index}` }));
  const { requested } = serve();
  fakeFetch((url) => {
    if (!url.startsWith('/api/jobs?')) return undefined;
    requested.push(url);
    return Response.json(
      url.includes('offset=25')
        ? { jobs: [job('old', { environments: ['only_env'], pass_at_1: null, judged: 0 })], total: 26 }
        : { jobs: newest, total: 26 },
    );
  });
  await render(<JobsPage />);
  await settle();

  expect(rowText('job 0')).toContain('75%');
  expect(rowText('job 0')).toContain('0.80');
  // Finished, so the verdict text has no done count; the two runs without a verdict stand apart.
  expect(rowText('job 0')).toContain('4 graded, 2 no verdict75%');
  await click(document.querySelector('button[aria-label="Page 2"]'));

  expect(rowText('only_env')).toContain('only_env');
  expect(requested.filter((url) => url.startsWith('/api/jobs?'))).toEqual([
    '/api/jobs?offset=0&limit=25',
    '/api/jobs?offset=25&limit=25',
  ]);
});

test('an empty list says how to start a job', async () => {
  navigation.reset('/jobs/');
  serve();
  await render(<JobsPage />);
  await settle();

  expect(document.body.textContent).toContain('No jobs yet');
  expect(document.body.textContent).toContain('New job (press N)');
});
