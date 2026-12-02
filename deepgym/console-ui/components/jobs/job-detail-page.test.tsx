import { afterEach, beforeEach, expect, spyOn, test } from 'bun:test';
import { act } from 'react';
import type { JobDetail, JobEnvironmentStats, JobEpisode } from '@/lib/types';
import { cleanup, fakeFetch, render, settle } from '@/test/dom';
import { navigation } from '@/test/navigation';

// After the navigation mock, so the page gets the recording router.
const { JobDetailPage } = await import('./job-detail-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/jobs/detail/', 'id=j1'));

const run = (environment: string, repeat: number, fields: Partial<JobEpisode>): JobEpisode => ({
  environment,
  repeat,
  status: 'completed',
  trace_id: `${environment}-${repeat}`,
  termination: 'completed',
  score: 1,
  passed: true,
  error_type: null,
  error: null,
  duration_ms: 1200,
  started_at: '2026-10-13T10:00:00Z',
  finished_at: '2026-10-13T10:00:01Z',
  has_verdict: true,
  ...fields,
});

const NO_VERDICT = { score: null, passed: null, has_verdict: false, error_type: 'provider_error' } as const;
const EPISODES = [
  run('sorting', 0, {}),
  run('sorting', 1, { score: 0.4, passed: false }),
  run('two_sum', 0, { ...NO_VERDICT, termination: 'provider_error', error: 'Anthropic 529' }),
  run('two_sum', 1, { ...NO_VERDICT, status: 'failed', termination: null, error_type: 'sandbox_error' }),
  run('fizzbuzz', 0, { status: 'running', score: null, passed: null, has_verdict: null }),
  run('fizzbuzz', 1, { status: 'queued', score: null, passed: null, has_verdict: null, trace_id: null }),
];

const stats = (environment: string, fields: Partial<JobEnvironmentStats>): JobEnvironmentStats => ({
  environment,
  episode_count: 2,
  finished: 0,
  running: 0,
  queued: 0,
  cancelled: 0,
  judged: 0,
  passed: 0,
  no_verdict: 0,
  mean_score: null,
  pass_at_1: null,
  ...fields,
});

const JOB: JobDetail = {
  id: 'j1',
  name: 'nightly',
  environments: ['sorting', 'two_sum', 'fizzbuzz'],
  agent: 'anthropic-completion',
  model: 'claude-test',
  repeats: 2,
  mode: 'local',
  provider: 'local',
  max_seconds: null,
  created_at: '2026-10-13T10:00:00Z',
  cancelled_at: null,
  status: 'running',
  episode_count: 6,
  finished: 4,
  running: 1,
  queued: 1,
  cancelled: 0,
  judged: 2,
  passed: 1,
  no_verdict: 2,
  mean_score: 0.7,
  pass_at_1: 0.5,
  episodes: EPISODES,
  environment_stats: [
    stats('sorting', { finished: 2, judged: 2, passed: 1, mean_score: 0.7, pass_at_1: 0.5 }),
    stats('two_sum', { finished: 2, no_verdict: 2 }),
    stats('fizzbuzz', { running: 1, queued: 1 }),
  ],
};

/** The console API for job j1; cancel answers with the job cancelling. */
function serve(job: JobDetail = JOB) {
  const cancels: string[] = [];
  let current = job;
  fakeFetch((url, init) => {
    if (init?.method === 'POST') {
      cancels.push(url);
      current = { ...current, status: 'cancelling', cancelled_at: '2026-10-13T10:01:00Z', queued: 0 };
      return Response.json(current);
    }
    return url === '/api/jobs/j1'
      ? Response.json(current)
      : Response.json({ detail: 'Job x not found' }, { status: 404 });
  });
  return cancels;
}

const button = (text: string) =>
  [...document.querySelectorAll('button')].find((item) => item.textContent?.trim().startsWith(text));

async function click(target: Element | null | undefined) {
  if (!(target instanceof HTMLElement)) throw new Error('nothing to click');
  await act(async () => target.click());
  await settle();
}

const labels = (selector: string) =>
  [...document.querySelectorAll(`${selector} li`)].map((item) => item.getAttribute('aria-label'));

test('the overview colours coverage per environment and bins scored rewards only', async () => {
  serve();
  await render(<JobDetailPage />);
  await settle();

  expect(document.body.textContent).toContain('anthropic-completion with claude-test');
  expect(labels('[aria-label="Task coverage"]')).toEqual([
    'sorting: scored, pass@1 50%',
    'two_sum: no verdict, pass@1 -',
    'fizzbuzz: not run, pass@1 -',
  ]);
  const bins = labels('[aria-label="Reward histogram"]');
  expect(bins[4]).toBe('reward 0.4 to 0.5: 1 runs');
  expect(bins[9]).toBe('reward 0.9 to 1.0: 1 runs');
  // The two runs without a verdict are not zeros.
  expect(bins[0]).toBe('reward 0.0 to 0.1: 0 runs');
  expect(document.body.textContent).toContain('over 2 scored runs');
});

test('each result chip links to its trace in the inspector', async () => {
  serve();
  await render(<JobDetailPage />);
  await settle();

  const links = [...document.querySelectorAll('a[aria-label^="Trace of"]')].map((link) =>
    link.getAttribute('href'),
  );
  expect(links).toEqual([
    '/traces/detail?id=sorting-0',
    '/traces/detail?id=sorting-1',
    '/traces/detail?id=two_sum-0',
    '/traces/detail?id=two_sum-1',
    '/traces/detail?id=fizzbuzz-0',
  ]);
});

test('focusing a result chip previews the run: verdict, how it stopped, its time and error', async () => {
  serve();
  await render(<JobDetailPage />);
  await settle();

  const link = document.querySelector<HTMLElement>('a[href="/traces/detail?id=two_sum-0"]');
  await act(async () => {
    // A key press first, so react-aria treats the focus as keyboard focus and opens the tooltip.
    document.body.dispatchEvent(new KeyboardEvent('keydown', { key: 'Tab', bubbles: true }));
    link?.focus();
  });
  await settle();
  const preview = document.querySelector('[role="tooltip"]')?.textContent;
  expect(preview).toContain('two_sum #1');
  expect(preview).toContain('no verdict');
  expect(preview).toContain('stopped: provider_error, 1.2s');
  expect(preview).toContain('provider_error: Anthropic 529');
});

const rows = () => [...document.querySelectorAll('[role="row"]')].slice(1).map((row) => row.textContent);

test('the traces view filters by verdict, searches, and opens a trace', async () => {
  navigation.reset('/jobs/detail/', 'id=j1&tab=traces');
  serve();
  await render(<JobDetailPage />);
  await settle();

  expect(rows()).toHaveLength(6);
  await click(button('No verdict'));
  expect(rows()).toHaveLength(2);
  expect(rows()[0]).toContain('provider_error: Anthropic 529');
  await click(button('Failed'));
  expect(rows()).toHaveLength(1);
  await click(button('All'));

  const search = document.querySelector('input[aria-label="Search traces"]');
  if (!(search instanceof HTMLInputElement)) throw new Error('no search');
  await act(async () => {
    Object.getOwnPropertyDescriptor(HTMLInputElement.prototype, 'value')?.set?.call(search, 'sandbox');
    search.dispatchEvent(new Event('input', { bubbles: true }));
  });
  await settle();
  expect(rows()).toHaveLength(1);

  await click(document.querySelectorAll('[role="row"]')[1]);
  expect(navigation.router.push.mock.calls).toEqual([['/traces/detail?id=two_sum-1']]);
});

test('cancel posts once and shows the job cancelling', async () => {
  const cancels = serve();
  await render(<JobDetailPage />);
  await settle();
  await click(button('Cancel job'));

  expect(cancels).toEqual(['/api/jobs/j1/cancel']);
  expect(document.body.textContent).toContain('the 1 running finish and keep their results');
  expect(button('Cancel job')).toBeUndefined();
});

test('the job exports as its full JSON', async () => {
  serve();
  const copied: string[] = [];
  spyOn(navigator.clipboard, 'writeText').mockImplementation(async (text: string) => {
    copied.push(text);
  });
  const created = spyOn(URL, 'createObjectURL').mockImplementation(() => 'blob:job');
  spyOn(URL, 'revokeObjectURL').mockImplementation(() => {});
  await render(<JobDetailPage />);
  await settle();

  await click(button('Copy JSON'));
  await click(button('Download JSON'));

  expect(JSON.parse(copied[0])).toEqual(JOB);
  expect(document.body.textContent).toContain('Copied');
  expect(created).toHaveBeenCalledTimes(1);
});

test('an unknown job says so', async () => {
  navigation.reset('/jobs/detail/', 'id=x');
  serve();
  await render(<JobDetailPage />);
  await settle();

  expect(document.body.textContent).toContain('Job not found');
  expect(document.body.textContent).toContain('Job x not found');
});
