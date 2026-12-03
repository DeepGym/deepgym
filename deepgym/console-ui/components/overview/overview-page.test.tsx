import { afterEach, beforeEach, expect, spyOn, test } from 'bun:test';
import type {
  EnvironmentStats,
  EnvironmentSummary,
  QACheck,
  QAReport,
  QAStatus,
  RunStats,
  RunTotals,
  TracePage,
  TraceRow,
  TraceVerdict,
} from '@/lib/types';
import { button, cleanup, click, fakeFetch, phone, render, settle } from '@/test/dom';
import { navigation } from '@/test/navigation';

// After the navigation mock: the page asks for the router and the query.
const { OverviewPage } = await import('./overview-page');

beforeEach(() => navigation.reset('/'));
afterEach(cleanup);

/** Totals of `runs` finished runs, `noVerdict` of them without a verdict (each with an error). */
const totals = (runs: number, passed: number, noVerdict = 0): RunTotals => ({
  runs,
  finished: runs,
  passed,
  errors: noVerdict,
  mean_score: null,
  mean_duration_ms: 200,
  judged_count: runs - noVerdict,
  no_verdict_count: noVerdict,
  judged_mean_score: runs > noVerdict ? passed / (runs - noVerdict) : null,
});
const NO_RUNS = totals(0, 0);

const stats = (
  hours: number | null,
  current: RunTotals,
  environments: EnvironmentStats[] = [],
  previous: RunTotals | null = null,
): RunStats => ({ hours, current, previous, score_bins: [], error_types: [], environments });

const check = (name: string, status: QAStatus): QACheck => ({
  name,
  status,
  passed: status === 'pass',
  details: '',
});

/** A report with the verdict `status`; unless `checks` says otherwise, its reference and a stub both ended that way. */
const report = (
  environment: string,
  status: QAStatus,
  checks: QACheck[] = [check('reference_passes', status), check('stub_fails', status)],
): QAReport => ({
  environment,
  status,
  passed: status === 'pass',
  checks,
  created_at: '2026-12-01T10:00:00Z',
});

const trace = (
  id: string,
  verdict: TraceVerdict,
  environment: string | null = 'reverse_string',
): TraceRow => ({
  id,
  environment,
  // As the server titles a run of no registered environment: by its recorded name.
  title: environment ?? '',
  agent: 'react-shell',
  model: null,
  provider: 'local',
  status: 'complete',
  verdict,
  has_verdict: verdict !== 'no_verdict',
  score: verdict === 'no_verdict' ? null : Number(verdict === 'pass'),
  passed: verdict === 'no_verdict' ? null : verdict === 'pass',
  error_type: verdict === 'no_verdict' ? 'timeout' : null,
  error: null,
  steps: 1,
  duration_ms: 200,
  started_at: '2026-12-01T10:00:00Z',
  finished_at: '2026-12-01T10:00:01Z',
});

const traces = (rows: TraceRow[]): TracePage => ({
  traces: rows,
  total: rows.length,
  facets: { environments: [], agents: [], models: [] },
  conflicts: [],
  unreadable: [],
  unreadable_files: 0,
});

const environment = (id: string): EnvironmentSummary => ({
  id,
  name: id,
  kind: 'single-turn',
  type: 'function',
  difficulty: 'easy',
  domain: 'coding',
  family: id,
  tags: [],
  variants: 1,
});

interface Install {
  /** Every run there is. */
  ever: RunStats;
  /** The runs of a period; the same as `ever` unless given. */
  period?: RunStats;
  qa?: QAReport[];
  traces?: TracePage;
  environments?: EnvironmentSummary[];
}

/** Answer the overview's requests with what `install` holds. */
function serve({ ever, period = ever, qa = [], traces: page = traces([]), environments = [] }: Install) {
  fakeFetch((url) => {
    if (url === '/api/runs/stats') return Response.json(ever);
    if (url.startsWith('/api/runs/stats?hours=')) return Response.json(period);
    if (url === '/api/qa') return Response.json(qa);
    if (url.startsWith('/api/traces?')) return Response.json(page);
    if (url === '/api/environments') return Response.json(environments);
    return undefined;
  });
}

async function open() {
  await render(<OverviewPage />);
  await settle();
}

const card = (title: string) =>
  [...document.querySelectorAll('section')].find(
    (section) => section.querySelector('h2')?.textContent === title,
  );

/** The stat card labelled `label`. */
const stat = (label: string) =>
  [...document.querySelectorAll('span')].find((span) => span.textContent === label)?.parentElement;

/** The text of each cell, row by row, of the table in the card titled `title`. */
const rows = (title: string) =>
  [...(card(title)?.querySelectorAll('tbody tr') ?? [])].map((row) =>
    [...row.querySelectorAll('td')].map((cell) => cell.textContent),
  );

/** The rows of the QA gate card: each a link to a report. */
const gate = () => [...(card('QA gate')?.querySelectorAll('li a') ?? [])];

const period = () => document.querySelector('[aria-label="Time range"] [aria-checked="true"]')?.textContent;

/** The option of the time range control that reads `label`. */
const periodOption = (label: string) =>
  [...document.querySelectorAll('[aria-label="Time range"] [role="radio"]')].find(
    (option) => option.textContent === label,
  );

/** The classes that paint text as a failure. */
const RED = /text-verdict-fail|text-text-error/;

test('with no run in the last 7 days the page opens on every run instead of an empty week', async () => {
  serve({ ever: stats(null, totals(74, 25, 1)), period: stats(168, NO_RUNS) });
  await open();

  expect(period()).toBe('All');
  expect(stat('Pass rate')?.textContent).toContain('25 of 73 judged solution runs');
});

test('7d can be picked while the last 7 days are empty: the pick is written into the address', async () => {
  const install = { ever: stats(null, totals(74, 25, 1)), period: stats(168, NO_RUNS) };
  serve(install);
  await open();
  expect(period()).toBe('All');

  await click(periodOption('7d'));
  // Written out, not left to the default: the address without a period is the one that picks for itself.
  expect(navigation.router.replace.mock.calls).toEqual([['/?range=7d', { scroll: false }]]);

  cleanup();
  navigation.reset('/', 'range=7d');
  serve(install);
  await open();
  expect(period()).toBe('7d');
  expect(card('Environment health')?.textContent).toContain('No runs in this window');
});

test('with runs in the last 7 days the page opens on them, and a period picked by hand stays', async () => {
  serve({ ever: stats(null, totals(74, 25, 1)), period: stats(168, totals(9, 3)) });
  await open();

  expect(period()).toBe('7d');
  expect(stat('Pass rate')?.textContent).toContain('3 of 9 judged solution runs');

  cleanup();
  navigation.reset('/', 'range=24h');
  serve({ ever: stats(null, totals(74, 25, 1)), period: stats(24, NO_RUNS) });
  await open();

  expect(period()).toBe('24h');
  expect(stat('Pass rate')).toBeUndefined();
  expect(card('Environment health')?.textContent).toContain('No runs in this window');
});

test('the period sits in the top bar on a desktop and is a row of the page on a phone', async () => {
  const install = { ever: stats(null, totals(74, 25, 1)), period: stats(168, totals(9, 3)) };
  const inTopBar = () => document.querySelector('[aria-label="Time range"]')?.closest('header') != null;
  serve(install);
  await open();
  expect(inTopBar()).toBe(true);

  cleanup();
  phone();
  serve(install);
  await open();
  // Still there and still on the period it opened on: only its place changed.
  expect(period()).toBe('7d');
  expect(inTopBar()).toBe(false);
  expect(document.querySelector('header')?.textContent).toContain('New run');
});

test('a new install shows three commands to copy and the environments it has, with no stats', async () => {
  serve({ ever: stats(null, NO_RUNS), environments: [environment('reverse_string')] });
  await open();

  // What its three steps say is in first-gym.test.tsx.
  expect(card('Build your first gym')?.querySelectorAll('li').length).toBe(3);
  expect(rows('Environments')).toEqual([
    ['reverse_string', 'reverse_string', 'single-turn', 'coding', 'easy', '1'],
  ]);
  // Nothing to count yet: no stat, no period to pick and no table of runs. A run can still start.
  expect(stat('Pass rate')).toBeUndefined();
  expect(period()).toBeUndefined();
  expect(card('Environment health')).toBeUndefined();
  expect(button('New run')).toBeDefined();
});

test('with a trace but no run yet the environments stand where their runs will be, with no period', async () => {
  serve({
    ever: stats(null, NO_RUNS),
    traces: traces([trace('a1b2c3d4e5f6', 'pass', 'hello_notes')]),
    environments: [environment('reverse_string')],
  });
  await open();

  // The first trace ends the new install: what was recorded takes the place of the first steps.
  expect(card('Build your first gym')).toBeUndefined();
  expect(rows('Recent traces')[0][0]).toBe('hello_notes');
  // No run in any period: nothing to pick, and no empty table that asks for a longer range.
  expect(period()).toBeUndefined();
  expect(card('Environment health')).toBeUndefined();
  expect(rows('Environments')[0][0]).toBe('reverse_string');
});

test('a new install names fourteen environments and links to the rest, with no pager', async () => {
  const names = Array.from({ length: 16 }, (_, index) => `gym_${index}`);
  serve({ ever: stats(null, NO_RUNS), environments: names.map(environment) });
  await open();

  expect(rows('Environments')).toHaveLength(14);
  expect(card('Environments')?.textContent).toStartWith('Environments14 of 16All environments');
  expect(card('Environments')?.querySelector('nav')).toBeNull();
});

test('an environment of a new install opens as its own page', async () => {
  serve({ ever: stats(null, NO_RUNS), environments: [environment('cyber/web_path')] });
  await open();

  await click(card('Environments')?.querySelector('tbody tr'));
  expect(navigation.router.push.mock.calls).toEqual([['/environments/detail/?id=cyber%2Fweb_path']]);
});

test('the pass rate is of the judged runs, with the no verdict count next to it and never red', async () => {
  serve({
    ever: stats(null, totals(10, 6, 2)),
    period: stats(168, totals(10, 6, 2), [], totals(8, 6)),
  });
  await open();

  expect(stat('Pass rate')?.textContent).toContain('75%');
  expect(stat('Pass rate')?.textContent).toContain('6 of 8 judged solution runs');
  expect(stat('No verdict')?.textContent).toContain('20% of 10 finished solution runs');
  // Two more runs without a verdict than the week before is a count, not a failure.
  expect(stat('No verdict')?.textContent).toContain('+2 vs prev 7d');
  expect(stat('No verdict')?.innerHTML).not.toMatch(RED);
  // The count carries the hatch that stands for no verdict everywhere else.
  expect(stat('No verdict')?.innerHTML).toContain('bg-hatch');
});

test('a change is shown only against a previous period that had runs', async () => {
  serve({
    ever: stats(null, totals(10, 6, 2)),
    period: stats(168, totals(10, 6, 2), [], NO_RUNS),
  });
  await open();

  expect(stat('Pass rate')?.textContent).toContain('75%');
  expect(document.body.textContent).not.toContain('vs prev');
});

test('with every run judged the no verdict card says so and carries no mark', async () => {
  serve({ ever: stats(null, totals(4, 3)) });
  await open();

  expect(stat('No verdict')?.textContent).toContain('all 4 finished solution runs were judged');
  expect(stat('No verdict')?.innerHTML).not.toContain('bg-hatch');
});

test('a single run is counted in the singular, judged or not', async () => {
  serve({ ever: stats(null, totals(1, 1)) });
  await open();
  expect(stat('Pass rate')?.textContent).toMatch(/1 of 1 judged solution run$/);
  expect(stat('No verdict')?.textContent).toContain('the finished solution run was judged');

  cleanup();
  serve({ ever: stats(null, totals(1, 0, 1)) });
  await open();
  expect(stat('No verdict')?.textContent).toMatch(/100% of 1 finished solution run$/);
});

test('an environment whose runs all have no verdict shows a dash and the count, never 0% and never red', async () => {
  const environments = [
    { ...totals(1, 0, 1), environment: 'drill' },
    { ...totals(4, 4), environment: 'reverse_string' },
    { ...totals(3, 1), environment: 'anagram_check' },
  ];
  serve({ ever: stats(null, totals(8, 5, 1), environments) });
  await open();

  // Lowest judged pass rate first; with nothing judged there is no rate or mean, so that row is last.
  expect(rows('Environment health')).toEqual([
    ['anagram_check', '3', '33%', '0.33', '0', '200ms', '0'],
    ['reverse_string', '4', '100%', '1.00', '0', '200ms', '0'],
    ['drill', '1', '-', '-', '1', '200ms', '1'],
  ]);
  expect(card('Environment health')?.innerHTML).not.toMatch(RED);

  // A row counts solution runs, so it opens Runs on the solutions' chip, not on model runs.
  await click(card('Environment health')?.querySelector('tbody [role="row"]'));
  expect(navigation.router.push.mock.calls).toEqual([['/runs/?kind=solutions&environment=anagram_check']]);
});

test('the QA gate counts the gyms that could be checked and lists the ones needing a look first', async () => {
  serve({
    ever: stats(null, NO_RUNS),
    qa: [
      report('passes', 'pass'),
      report('skipped', 'skip'),
      report('fails', 'fail'),
      report('undecided', 'inconclusive'),
    ],
  });
  await open();

  expect(stat('QA gate')?.textContent).toContain('1 of 3');
  expect(stat('QA gate')?.textContent).toContain('1 fail, 1 inconclusive, 1 skipped');
  // A name and one verdict per row, so no row can show a count that its marks contradict.
  expect(gate().map((row) => row.textContent)).toEqual([
    'failsfail',
    'undecidedinconclusive',
    'passespass',
    'skippedskipped',
  ]);
  // A row opens the report's own page. The build adds the slash before the query (trailingSlash);
  // the router of a test leaves it out.
  expect(gate()[0].getAttribute('href')?.replace('/?', '?')).toBe('/qa/detail?env=fails');
});

test('a pass that no shortcut check backs reads as inconclusive, with the skipped checks named', async () => {
  const ran = [check('reference_passes', 'pass'), check('empty_fails', 'pass')];
  const skipped = [check('stub_fails', 'skip'), check('hack_resistant', 'skip')];
  serve({
    ever: stats(null, NO_RUNS),
    // All four are stored as a pass.
    qa: [
      // One shortcut check ran, so the pass stands, whatever else was skipped.
      report('probed', 'pass', [...ran, check('stub_fails', 'pass'), skipped[1]]),
      report('unprobed', 'pass', [...ran, ...skipped]),
      // With the attacks skipped, the environment's own controls stand in for them.
      report('controlled', 'pass', [...ran, ...skipped, check('controls', 'pass')]),
      // A report from before the gate ran shortcut checks has none to name.
      report('legacy', 'pass', ran),
    ],
  });
  await open();

  // They need a look, so they come first, each with what was skipped, and neither is drawn as a pass.
  expect(
    gate().map((row) => [row.textContent, row.querySelector('[data-tone]')?.getAttribute('data-tone')]),
  ).toEqual([
    ['unprobedSkipped: stub_fails, hack_resistantinconclusive', 'warning'],
    ['legacyNo shortcut check raninconclusive', 'warning'],
    ['probedpass', 'success'],
    ['controlledpass', 'success'],
  ]);
  // Where the reason is cut for room, hovering it shows the whole of it.
  const reason = gate()[0].querySelector('[title^="Skipped"]');
  expect(reason?.getAttribute('title')).toBe('Skipped: stub_fails, hack_resistant');
  expect(reason?.className).toContain('truncate');
  // The count agrees with the rows: two gyms pass, not four.
  expect(stat('QA gate')?.textContent).toContain('2 of 4');
  expect(stat('QA gate')?.textContent).toContain('2 inconclusive');
});

test('the QA gate card names ten reports and links to the rest, with no pager', async () => {
  const names = Array.from({ length: 12 }, (_, index) => `gym_${index}`);
  serve({ ever: stats(null, NO_RUNS), qa: names.map((name) => report(name, 'pass')) });
  await open();

  expect(gate()).toHaveLength(10);
  expect(card('QA gate')?.textContent).toStartWith('QA gate10 of 12All reports');
  expect(card('QA gate')?.querySelector('nav')).toBeNull();
});

test('a recent trace shows its environment, or the start of its id without one, and opens as a page', async () => {
  const id = '0b9f6c1e-52f4-4a8e-9d57-1f3c6a2b7e90';
  serve({
    ever: stats(null, totals(3, 1, 1)),
    traces: traces([trace(id, 'pass', null), trace('second', 'fail'), trace('third', 'no_verdict')]),
  });
  await open();

  const recent = card('Recent traces');
  expect(rows('Recent traces').map((cells) => cells.slice(0, 3))).toEqual([
    ['0b9f6c1e', 'react-shell', 'pass'],
    ['reverse_string', 'react-shell', 'fail'],
    ['reverse_string', 'react-shell', 'no verdicttimeout'],
  ]);
  expect(recent?.querySelector('td [title]')?.getAttribute('title')).toBe(id);
  // Where nothing hovers, the whole id is one tap away: the cut id has a button that copies it,
  // and a tap on it does not open the trace. A row with a name has no such button.
  const copied = spyOn(navigator.clipboard, 'writeText').mockResolvedValue();
  const copy = [...(recent?.querySelectorAll('button[aria-label="Copy trace id"]') ?? [])];
  expect(copy.map((item) => item.closest('tr')?.querySelector('td')?.textContent)).toEqual(['0b9f6c1e']);
  await click(copy[0]);
  expect(copied.mock.calls).toEqual([[id]]);
  expect(navigation.router.push).not.toHaveBeenCalled();
  // A reason stays on the line of its verdict: cut with an ellipsis where it does not fit, whole on hover.
  expect(recent?.querySelector('td [title="timeout"]')?.className).toContain('truncate');
  // The counts are text, each next to the key of its verdict; no verdict keeps its hatch.
  const counts = [...(recent?.querySelectorAll('ul li') ?? [])];
  expect(counts.map((count) => count.textContent)).toEqual(['1 pass', '1 fail', '1 no verdict']);
  expect(counts[2].innerHTML).toContain('bg-hatch');

  await click(recent?.querySelector('tbody tr'));
  expect(navigation.router.push.mock.calls).toEqual([[`/traces/detail/?id=${id}`]]);
});

test('with more traces than the card shows, it says how many the bar counts and how many are listed', async () => {
  const newest = Array.from({ length: 40 }, (_, index) => trace(`trace-${index}`, 'pass'));
  serve({ ever: stats(null, totals(2, 2)), traces: { ...traces(newest), total: 75 } });
  await open();

  // The bar counts all forty it was sent, and eight of them are rows: each count sits by its part.
  const recent = card('Recent traceslatest 40');
  expect(recent?.textContent).toStartWith('Recent traceslatest 408 of 75All traces40 pass');
  expect(recent?.querySelectorAll('tbody tr')).toHaveLength(8);
});

test('a card that lists every trace there is adds no count to its link', async () => {
  serve({
    ever: stats(null, totals(2, 2)),
    traces: traces([trace('first', 'pass'), trace('second', 'pass')]),
  });
  await open();

  expect(card('Recent traces')?.textContent).toStartWith('Recent tracesAll traces2 pass');
});

test('trace files the server could not read are counted under the recent traces', async () => {
  serve({
    ever: stats(null, totals(1, 1)),
    traces: { ...traces([trace('first', 'pass')]), unreadable_files: 2 },
  });
  await open();

  expect(card('Recent traces')?.textContent).toContain(
    '2 trace files could not be read and are not counted here.',
  );
});

test('a phone keeps the name and the verdict of a trace, and the no verdict count of an environment', async () => {
  serve({
    ever: stats(null, totals(2, 1, 1), [{ environment: 'drill', ...totals(2, 1, 1) }]),
    traces: traces([trace('first', 'no_verdict')]),
  });
  await open();

  // The columns a narrow table leaves out, by the class that hides them.
  const optional = (title: string) =>
    [...(card(title)?.querySelectorAll('th') ?? [])]
      .filter((header) => /@max-\[\d+rem\]:hidden/.test(header.className))
      .map((header) => header.textContent);
  expect(optional('Recent traces')).toEqual(['Agent', 'Started']);
  expect(optional('Environment health')).toEqual(['Solution runs', 'Mean score', 'Avg time', 'Errors']);
});

test('a verdict no recent trace got is left out of the bar and its counts', async () => {
  serve({
    ever: stats(null, totals(2, 2)),
    traces: traces([trace('first', 'pass'), trace('second', 'pass')]),
  });
  await open();

  const recent = card('Recent traces');
  expect([...(recent?.querySelectorAll('ul li') ?? [])].map((count) => count.textContent)).toEqual([
    '2 pass',
  ]);
  expect(recent?.innerHTML).not.toContain('bg-hatch');
});
