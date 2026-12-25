import { afterEach, beforeEach, expect, jest, test } from 'bun:test';
import { act } from 'react';
import type { EnvironmentSummary, QAReport, RunStats, TracePage, TraceRow } from '@/lib/types';
import {
  alerts,
  bodyRows,
  cleanup,
  fakeFetch,
  pageText,
  render,
  rowCells,
  settle,
  row as tableRow,
} from '@/test/dom';
import { navigation } from '@/test/navigation';
import { check, report } from '@/test/qa';
import { QAPage, rows, summary } from '@/test/qa-page';
import { env } from '@/test/runs-page';
import { row } from '@/test/traces';

// After the navigation mock: the pages ask for the router and the query.
const { OverviewPage } = await import('./overview-page');
const { EnvironmentsPage } = await import('@/components/environments/environments-page');

beforeEach(() => navigation.reset('/'));
afterEach(cleanup);

const PASSES = [check('reference_passes', 'pass'), check('stub_fails', 'pass')];
const FAILS = [check('reference_passes', 'fail')];

/**
 * Newest first, as the server lists them: a gym checked twice, a gym registered as local/word_count
 * whose approval names its folder after an older report named its id, and a gym that fails.
 */
const REPORTS = [
  report('twice', PASSES, '2026-12-03T00:00:00Z'),
  report('word_count', PASSES, '2026-12-02T00:00:00Z'),
  report('twice', FAILS, '2026-12-01T00:00:00Z'),
  report('local/word_count', FAILS, '2026-11-30T00:00:00Z'),
  report('broken', FAILS, '2026-11-29T00:00:00Z'),
];

const NOTHING: RunStats = {
  hours: null,
  current: {
    runs: 0,
    finished: 0,
    passed: 0,
    errors: 0,
    mean_score: null,
    mean_duration_ms: null,
    judged_count: 0,
    no_verdict_count: 0,
    judged_mean_score: null,
  },
  previous: null,
  score_bins: [],
  error_types: [],
  environments: [],
};

const page = (traces: TraceRow[]): TracePage => ({
  traces,
  total: traces.length,
  facets: { environments: [], agents: [], models: [] },
  conflicts: [],
  unreadable: [],
  unreadable_files: 0,
});

/** Whether the page still says it is loading, as its one status line. */
const loading = () => document.querySelector('[role="status"][aria-label="Loading overview"]') !== null;

/** A list the server could not read. */
const unreadable = () => Response.json({ detail: 'registry unreadable' }, { status: 500 });

/**
 * An install with no console run: its QA reports, traces, listed gyms, gyms its traces name that no
 * registry holds (these may be held unanswered) and run totals. Each may fail, the totals by address.
 */
function serve(
  qa: QAReport[] | 'fails',
  traces: TraceRow[] | 'fails',
  environments: EnvironmentSummary[] | 'fails',
  unregistered: string[] | 'fails' | 'held' = [],
  totals: RunStats | string = NOTHING,
) {
  return fakeFetch((url) => {
    if (url.startsWith('/api/runs/stats')) {
      if (totals === 'fails' || totals === url) return unreadable();
      return Response.json(typeof totals === 'string' ? NOTHING : totals);
    }
    if (url === '/api/runs') return Response.json({ runs: [], total: 0 });
    if (url === '/api/qa') return qa === 'fails' ? unreadable() : Response.json(qa);
    if (url.startsWith('/api/traces?') || url === '/api/trace-files')
      return traces === 'fails' ? unreadable() : Response.json(page(traces));
    if (url === '/api/unregistered') {
      if (unregistered === 'held') return undefined;
      return unregistered === 'fails' ? unreadable() : Response.json(unregistered);
    }
    if (url === '/api/environments')
      return environments === 'fails' ? unreadable() : Response.json(environments);
    return undefined;
  });
}

/**
 * Your gyms: one registered as local/word_count and checked as its folder, a library gym you ran and
 * never checked, two run from folders (one checked, one not) and a folder checked that nothing ran.
 * Two starter examples were screened too: their traces load, but the server lists neither as a gym.
 */
const MINE: Parameters<typeof serve> = [
  [
    report('word_count', PASSES, '2026-12-03T00:00:00Z'),
    report('ledger_gym', FAILS, '2026-12-02T00:00:00Z'),
    report('checked_only', PASSES, '2026-12-01T00:00:00Z'),
  ],
  ['todo_list', 'ledger_gym', 'notes_gym', 'coin_change', 'fizzbuzz'].map((environment, index) =>
    row(`t${index}`, { environment, score: 1, passed: true }),
  ),
  [env('local/word_count'), env('todo_list')],
  ['ledger_gym', 'notes_gym'],
  NOTHING,
];

/** Your five gyms, by the names the Environments page lists them under. */
const GYMS = ['checked_only', 'ledger_gym', 'local/word_count', 'notes_gym', 'todo_list'];

test('Environments, QA and the Overview count the same gyms, and one run but never checked is not checked on each', async () => {
  serve(...MINE);
  await render(<EnvironmentsPage />);
  await settle();
  const listed = { rows: bodyRows().length, missing: GYMS.filter((name) => !tableRow(name)) };
  // The QA gate column: the environment, its tasks and level come first.
  const unchecked = GYMS.filter((name) => rowCells(tableRow(name))[3]?.textContent === 'not checked');
  const environments = pageText();
  cleanup();
  serve(...MINE);
  await render(<QAPage />);
  await settle();
  const qa = { summary: summary(), unchecked: rows().filter(([, status]) => status === 'not checked') };
  cleanup();
  serve(...MINE);
  await render(<OverviewPage />);
  await settle();

  // Every gym of yours, and no starter example though its traces loaded.
  expect(listed).toEqual({ rows: 5, missing: [] });
  expect(environments).toContain('5 of 5');
  expect(unchecked).toEqual(['notes_gym', 'todo_list']);
  expect(qa.summary).toBe('3 of 5 checked');
  expect(qa.unchecked.map(([name]) => name).toSorted()).toEqual(['notes_gym', 'todo_list']);
  expect(pageText()).toContain('QA gate2 of 3gyms pass1 fail, 2 not checked');
});

test('the Overview counts and lists each gym once, by its newest report, as the QA page does', async () => {
  serve(REPORTS, [], [env('local/word_count')]);
  await render(<OverviewPage />);
  await settle();
  const overview = pageText();
  const gate = [...document.querySelectorAll('[aria-label="QA gate by environment"] li')].map(
    (item) => item.textContent,
  );
  cleanup();
  serve(REPORTS, [], [env('local/word_count')]);
  await render(<QAPage />);
  await settle();

  // The older reports of the first two gyms count for nothing: two of three pass, one fails.
  expect(overview).toContain('QA gate2 of 3gyms pass1 fail');
  expect(gate).toEqual(['brokenfail', 'twicepass', 'word_countpass']);
  expect(pageText()).toContain('3 of 3 checked');
  expect(pageText()).toContain('Pass2');
  expect(pageText()).toContain('Fail1');
});

test('traces of gyms outside the registry leave no empty environment list on the Overview', async () => {
  serve([], [row('t1', { environment: 'notes_gym' })], [], ['notes_gym']);
  await render(<OverviewPage />);
  await settle();

  expect(pageText()).toContain('notes_gym');
  expect(pageText()).not.toContain('No environments yet');
  // No gym was checked, so the QA gate has no count to give.
  expect(pageText()).not.toContain('gyms pass');
});

test('the Overview waits for the gyms not registered, so its QA gate never counts without them', async () => {
  const held = serve(REPORTS, [], [env('local/word_count')], 'held');
  await render(<OverviewPage />);
  await settle();
  expect(loading()).toBe(true);
  expect(pageText()).not.toContain('gyms pass');

  await held.find((request) => request.url === '/api/unregistered')?.reply(Response.json(['notes_gym']));
  expect(loading()).toBe(false);
  expect(pageText()).toContain('QA gate2 of 3gyms pass1 fail, 1 not checked');
});

/** An install whose list of registered gyms fails, then one whose list of gyms not registered does. */
const FAILING: [string, Parameters<typeof serve>][] = [
  ['registered', [REPORTS, [], 'fails']],
  ['not registered', [REPORTS, [], [], 'fails']],
];

test.each(FAILING)(
  'a list of gyms %s that fails to load leaves the QA gate its error, never a page loading for good',
  async (_, install) => {
    serve(...install);
    await render(<OverviewPage />);
    await settle();

    expect(loading()).toBe(false);
    expect(alerts()).toContain('Could not load QA reportsregistry unreadable');
    expect(pageText()).not.toContain('Could not refresh');
  },
);

/** Open the Overview of `install`, on timers that `refresh` moves. */
async function open(install: Parameters<typeof serve>) {
  jest.useFakeTimers();
  serve(...install);
  await render(<OverviewPage />);
  await settle();
}

/** Every list is asked for again, and answers as `install` has it now. */
async function refresh(install: Parameters<typeof serve>) {
  serve(...install);
  await act(async () => jest.advanceTimersByTime(15_000));
  await settle();
}

const NOT_REFRESHED =
  'Could not refresh the overview, so the page shows what loaded last: registry unreadable';

test('an open Overview keeps what it shows when a registry file breaks, and says why until it is repaired', async () => {
  await open(MINE);
  const before = pageText();
  expect(alerts()).toEqual([]);

  // The gyms not registered still load, now with the broken file's: local/word_count by its folder.
  await refresh(['fails', 'fails', 'fails', ['ledger_gym', 'notes_gym', 'word_count']]);
  expect(alerts()).toEqual([NOT_REFRESHED]);
  expect(pageText()).toBe(before.replace('New run', `New run${NOT_REFRESHED}`));
  // As far above the cards as these are apart.
  const line = document.querySelector('[role="alert"]');
  expect(line?.className).toContain('mb-3');
  expect(line?.nextElementSibling?.className).toContain('gap-3');

  await refresh(MINE);
  expect(pageText()).toBe(before);
});

/** The lists of `serve`, each by its place there and how it fails. */
const LISTS: [string, number, string?][] = [
  ['the QA reports', 0],
  ['the traces', 1],
  ['the environments', 2],
  ['the gyms not registered', 3],
  ['the run totals of all time', 4, '/api/runs/stats'],
  ['the run totals of 7 days', 4, '/api/runs/stats?hours=168'],
];

test.each(LISTS)('an open Overview says so when %s alone do not load again', async (_, at, how = 'fails') => {
  await open(MINE);
  await refresh(MINE.with(at, how) as Parameters<typeof serve>);

  expect(alerts()).toEqual([NOT_REFRESHED]);
});

test('run totals that never loaded say so themselves', async () => {
  serve(...(MINE.with(4, 'fails') as Parameters<typeof serve>));
  await render(<OverviewPage />);
  await settle();

  expect(alerts()).toEqual(['Could not load run totals: registry unreadable']);
  expect(pageText()).toContain('Environment healthCould not load statsregistry unreadable');
});

/** Installs with one list empty, and what the Overview says in its place. */
const EMPTY: [string, Parameters<typeof serve>][] = [
  ['No QA reports yet', [[], [row('t1')], []]],
  ['No traces yet', [REPORTS, [], [env('local/word_count')]]],
  ['No environments yet', [[], [], []]],
  ['No runs in this window', [[], [], [], [], { ...NOTHING, current: { ...NOTHING.current, runs: 3 } }]],
];

test.each(EMPTY)(
  'an open Overview that says %s goes on so when the server stops, and says it is not refreshed once',
  async (none, install) => {
    await open(install);
    expect(pageText()).toContain(none);

    await refresh(['fails', 'fails', 'fails', 'fails', 'fails']);
    expect(pageText()).toContain(none);
    expect(alerts()).toEqual([NOT_REFRESHED]);
    expect(pageText().split('registry unreadable')).toHaveLength(2);
  },
);
