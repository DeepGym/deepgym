import { afterEach, beforeEach, expect, test } from 'bun:test';
import type { QAReport, RunStats, RunTotals, TracePage } from '@/lib/types';
import { cleanup, fakeFetch, render, settle } from '@/test/dom';
import { navigation } from '@/test/navigation';

// After the navigation mock: the page asks for the router and the query.
const { OverviewPage } = await import('./overview-page');

beforeEach(() => navigation.reset('/'));
afterEach(cleanup);

/** `runs` finished runs, all judged, `passed` of them passing. */
const totals = (runs: number, passed: number): RunTotals => ({
  runs,
  finished: runs,
  passed,
  errors: 0,
  mean_score: null,
  mean_duration_ms: 200,
  judged_count: runs,
  no_verdict_count: 0,
  judged_mean_score: runs ? passed / runs : null,
});

const NO_TRACES: TracePage = {
  traces: [],
  total: 0,
  facets: { environments: [], agents: [], models: [] },
  unreadable: 0,
};

/** The overview's requests, answered with these totals for every period and these QA reports. */
function serve(stats: RunStats, qa: QAReport[] = []) {
  fakeFetch((url) => {
    if (url.startsWith('/api/runs/stats')) return Response.json(stats);
    if (url === '/api/qa') return Response.json(qa);
    if (url.startsWith('/api/traces?')) return Response.json(NO_TRACES);
    if (url === '/api/environments' || url === '/api/unregistered') return Response.json([]);
    return undefined;
  });
}

const card = (title: string) =>
  [...document.querySelectorAll('h2')].find((heading) => heading.textContent === title);

test("the period's score distribution and error types are on the overview, from its totals", async () => {
  serve({
    hours: 168,
    current: totals(4, 3),
    previous: null,
    score_bins: [1, 0, 0, 0, 0, 0, 0, 0, 0, 3],
    error_types: [{ error_type: 'timeout', count: 2 }],
    environments: [],
  });
  await render(<OverviewPage />);
  await settle();

  expect(card('Score distribution')).toBeDefined();
  expect(card('Error types')).toBeDefined();
  expect(document.querySelector('[aria-label="Error types"]')?.textContent).toBe('timeout2 100%');
});

test('before the first run there is no chart: the environments stand where the runs will be', async () => {
  // A gym the gate has checked, so the page is past its first steps.
  const checked: QAReport = {
    environment: 'echo',
    status: 'pass',
    passed: true,
    checks: [],
    created_at: '2026-12-01T10:00:00Z',
  };
  const none: RunStats = {
    hours: 168,
    current: totals(0, 0),
    previous: null,
    score_bins: [],
    error_types: [],
    environments: [],
  };
  serve(none, [checked]);
  await render(<OverviewPage />);
  await settle();

  expect(document.body.textContent).toContain('QA gate');
  expect(card('Score distribution')).toBeUndefined();
  expect(card('Error types')).toBeUndefined();
});
