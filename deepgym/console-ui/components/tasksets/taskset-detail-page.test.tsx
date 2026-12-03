import { afterEach, beforeEach, expect, jest, test } from 'bun:test';
import { act } from 'react';
import type { Leaderboard } from '@/lib/types';
import {
  alerts,
  breadcrumb,
  button,
  cellTexts as cells,
  cleanup,
  fakeFetch,
  render,
  bodyRows as rows,
  settle,
  wideCellTexts,
  ZERO_OR_FAIL,
} from '@/test/dom';
import { navigation } from '@/test/navigation';
import { LEADERBOARD, PATHS, scene, TASKSET } from '@/test/tasksets';

// After the navigation mock, so the page reads ?id= and ?tab= from it.
const { TaskSetDetailPage } = await import('./taskset-detail-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/tasksets/detail/', `id=${TASKSET.id}`));

const answers: Record<string, unknown> = scene;

/** Serve the scene, with `override` answering first for the paths it knows. */
function serve(override: (url: string) => Response | undefined = () => undefined) {
  const requested: string[] = [];
  fakeFetch((url) => {
    requested.push(url);
    return override(url) ?? (url in answers ? Response.json(answers[url]) : undefined);
  });
  return requested;
}

test('a task set opens on its tasks, as a full page with a breadcrumb and tabs', async () => {
  const requested = serve();
  await render(<TaskSetDetailPage />);
  await settle();

  // The leaderboard comes with the tasks: it is what keeps the reference solution's runs apart.
  expect(requested).toEqual([PATHS.taskset, PATHS.tasks, PATHS.leaderboard]);
  // The trail ends in the set's name, which is the page's one heading; its id follows in the same bar.
  expect(breadcrumb()?.textContent).toBe('Task sets/Coding warm-up');
  expect(document.querySelector('header')?.textContent).toContain(TASKSET.id);
  expect(breadcrumb()?.querySelector('a')?.getAttribute('href')).toMatch(/^\/tasksets\/?$/);
  expect(document.querySelector('h1')?.textContent).toBe('Coding warm-up');
  // The tabs sit in that bar too, and each names the one panel it fills.
  const tabs = [...document.querySelectorAll('header [role="tab"]')];
  expect(tabs.map((tab) => tab.textContent)).toEqual(['Environments6', 'Leaderboard', 'Description']);
  expect(tabs.map((tab) => tab.getAttribute('aria-selected'))).toEqual(['true', 'false', 'false']);
  const panel = document.querySelector('[role="tabpanel"]');
  expect(panel?.getAttribute('aria-label')).toBe('Environments');
  expect(tabs.map((tab) => tab.getAttribute('aria-controls'))).toEqual(Array(3).fill(panel?.id));
  expect(rows().map((row) => wideCellTexts(row)[0])).toEqual(TASKSET.environments);
  // The actions are words alone.
  expect(button('Edit')?.querySelector('svg')).toBeNull();
  expect(button('Delete')?.querySelector('svg')).toBeNull();
});

test("an environment's rate leaves the reference solution out, and never shows before the totals that say whose runs are whose", async () => {
  const refused = () => Response.json({ detail: 'traces folder is not readable' }, { status: 500 });
  // The tasks answer; the leaderboard, which tells the reference's runs from the attempts, is on the way.
  fakeFetch((url) => (url === PATHS.taskset || url === PATHS.tasks ? Response.json(scene[url]) : undefined));
  await render(<TaskSetDetailPage />);
  await settle();
  expect(document.querySelector('tbody [role="status"]')?.getAttribute('aria-label')).toBe(
    'Loading environments',
  );
  // No row yet: the tasks alone would count the reference's passing run as an attempt.
  expect(document.body.textContent).not.toContain('coin_change');

  cleanup();
  navigation.reset('/tasksets/detail/', `id=${TASKSET.id}`);
  serve();
  await render(<TaskSetDetailPage />);
  await settle();
  // coin_change: six runs, one of them the reference's. Five attempts, four passed.
  expect(wideCellTexts(rows()[0]).slice(0, 7)).toEqual([
    'coin_change',
    '5',
    '0',
    '0.92',
    '80%4 of 5',
    '',
    'reference 1 of 1 passed',
  ]);

  cleanup();
  navigation.reset('/tasksets/detail/', `id=${TASKSET.id}`);
  serve((url) => (url === PATHS.leaderboard ? refused() : undefined));
  await render(<TaskSetDetailPage />);
  await settle();
  // The table's one line and nothing else in it, announced as an error.
  expect(document.querySelector('tbody')?.textContent).toBe(
    'Could not load environmentstraces folder is not readable',
  );
  expect(alerts()).toEqual(['Could not load environmentstraces folder is not readable']);
});

test('the leaderboard tab ranks the solvers; a model with nothing judged shows dashes and its count without a verdict', async () => {
  navigation.reset('/tasksets/detail/', `id=${TASKSET.id}&tab=leaderboard`);
  const requested = serve();
  await render(<TaskSetDetailPage />);
  await settle();

  expect(requested).toEqual([PATHS.taskset, PATHS.leaderboard]);
  // The columns are the model, pass@1 and pass@3, the mean score, steps, cost, attempts and no
  // verdict: no model has five judged attempts on an environment, so pass@5 and pass@10 are left out.
  expect(rows().map((row) => cells(row))).toEqual([
    // A direct run takes no steps and records no cost: each reads not recorded, never 0.
    [
      // Only a model takes a rank: the reference and a pasted solution are not in the race. The mean
      // after each name is the line a narrow table shows, hidden while the mean has its own column.
      'Show per-environment results.Reference solutiondirect runsmean 1.00',
      '100%',
      '-',
      '1.00',
      '-not recorded',
      '-not recorded',
      '44 of 6 environments',
      '0',
    ],
    // Ten attempts, nine judged: the rates and the mean are over the nine, the tenth is the count at the end.
    [
      'Show per-environment results.1demo-model-areact-shellmean 0.86',
      '79%',
      '100%over 2 of 4',
      '0.86',
      '6.2',
      '$0.04',
      '104 of 6 environments',
      '1 (10%)',
    ],
    [
      'Show per-environment results.2demo-model-breact-shellmean 0.64',
      '50%',
      '-',
      '0.64',
      '10.0',
      '-not recorded',
      '53 of 6 environments',
      '0',
    ],
    // Its one judged run failed: a judged 0% is a real result.
    [
      'Show per-environment results.Pasted solutiondirect runsmean 0.50',
      '0%',
      '-',
      '0.50',
      '-not recorded',
      '-not recorded',
      '22 of 6 environments',
      '1 (50%)',
    ],
    // Two attempts, neither judged: no rank, no rate and no mean, only the count without a verdict.
    [
      'Show per-environment results.demo-model-creact-shell',
      '-',
      '-',
      '-',
      '5.5',
      '-not recorded',
      '21 of 6 environments',
      '2 (100%)',
    ],
  ]);
  expect(rows()[4].textContent).not.toMatch(ZERO_OR_FAIL);

  const text = document.body.textContent ?? '';
  expect(text).toContain('Best mean score0.86demo-model-a');
  expect(text).toContain('Attempts2317 traced, 6 direct runs');
  expect(text).toContain('No verdict417% of attempts, never scored');
});

test('totals that leave unreadable trace files out say so, and name the DeepGym log', async () => {
  navigation.reset('/tasksets/detail/', `id=${TASKSET.id}&tab=leaderboard`);
  const partial: Leaderboard = { ...LEADERBOARD, unreadable_traces: 2 };
  serve((url) => (url === PATHS.leaderboard ? Response.json(partial) : undefined));
  await render(<TaskSetDetailPage />);
  await settle();

  expect(document.body.textContent).toContain(
    '2 trace files could not be read and are left out; the DeepGym log names each one.',
  );
});

test('a leaderboard that does not load says why, and a refresh that fails keeps the rows shown', async () => {
  navigation.reset('/tasksets/detail/', `id=${TASKSET.id}&tab=leaderboard`);
  const refused = () => Response.json({ detail: 'traces folder is not readable' }, { status: 500 });
  serve((url) => (url === PATHS.leaderboard ? refused() : undefined));
  await render(<TaskSetDetailPage />);
  await settle();
  expect(document.querySelector('tbody')?.textContent).toBe(
    'Could not load the leaderboardtraces folder is not readable',
  );
  expect(alerts()).toEqual(['Could not load the leaderboardtraces folder is not readable']);

  cleanup();
  jest.useFakeTimers();
  navigation.reset('/tasksets/detail/', `id=${TASKSET.id}&tab=leaderboard`);
  let down = false;
  serve((url) => (down && url === PATHS.leaderboard ? refused() : undefined));
  await render(<TaskSetDetailPage />);
  await settle();
  expect(rows()).toHaveLength(5);

  down = true;
  await act(async () => jest.advanceTimersByTime(10_000));
  await settle();
  expect(alerts()).toEqual([
    'Could not refresh the leaderboard, so the page shows what loaded last: traces folder is not readable',
  ]);
  expect(rows()).toHaveLength(5);
});

test('a task set nothing has attempted says so in one line on its leaderboard', async () => {
  navigation.reset('/tasksets/detail/', `id=${TASKSET.id}&tab=leaderboard`);
  const none: Leaderboard = { rows: [], unreadable_traces: 0 };
  serve((url) => (url === PATHS.leaderboard ? Response.json(none) : undefined));
  await render(<TaskSetDetailPage />);
  await settle();

  // What is missing, then the next action, with nothing between them.
  expect(document.querySelector('tbody')?.textContent).toBe(
    'No attempts yetTrace episodes of these environments with dg.trace(env, AgentMeta(name=..., model=...)), or run a reference or pasted solution from Runs.',
  );
  expect(document.querySelector('tbody a')?.getAttribute('href')).toMatch(/^\/runs\/?$/);
  // The line is the whole section: no row of empty headline tiles above it.
  expect(document.body.textContent).not.toContain('Best mean score');
});

test('while the leaderboard loads, the headline numbers are dashes with no claim under them', async () => {
  navigation.reset('/tasksets/detail/', `id=${TASKSET.id}&tab=leaderboard`);
  // The task set answers; its leaderboard is still on the way.
  fakeFetch((url) => (url === PATHS.taskset ? Response.json(TASKSET) : undefined));
  await render(<TaskSetDetailPage />);
  await settle();

  // The headline numbers are the panel's first row.
  expect(document.querySelector('[role="tabpanel"] .metric-strip')?.textContent).toBe(
    'Best mean score-Best pass@1-Attempts-No verdict-',
  );
  expect(document.querySelector('tbody [role="status"]')?.getAttribute('aria-label')).toBe(
    'Loading leaderboard',
  );
});

test('while the task set loads, the bar keeps the way back and nothing claims it is missing', async () => {
  fakeFetch();
  await render(<TaskSetDetailPage />);

  expect(breadcrumb()?.textContent).toBe('Task sets/Task set');
  expect(breadcrumb()?.querySelector('a')?.getAttribute('href')).toMatch(/^\/tasksets\/?$/);
  expect(document.querySelector('[role="status"]')?.getAttribute('aria-label')).toBe(
    `Loading task set ${TASKSET.id}`,
  );
  expect(alerts()).toEqual([]);
  expect(document.body.textContent).not.toContain('No task set selected');
});

test('a task set that does not load says why, with the way back in the breadcrumb', async () => {
  fakeFetch(() => Response.json({ detail: 'Task set 7c2e9a41b0d3 not found' }, { status: 404 }));
  await render(<TaskSetDetailPage />);
  await settle();

  expect(alerts()).toEqual(['Could not load task set 7c2e9a41b0d3: Task set 7c2e9a41b0d3 not found']);
  expect(breadcrumb()?.querySelector('a')?.getAttribute('href')).toMatch(/^\/tasksets\/?$/);
});

test('an id typed with a slash in it asks for that one task set, never for another route', async () => {
  navigation.reset('/tasksets/detail/', `id=${encodeURIComponent('7c2e9a41b0d3/tasks')}`);
  const requested: string[] = [];
  fakeFetch((url) => {
    requested.push(url);
    return Response.json({ detail: 'Not Found' }, { status: 404 });
  });
  await render(<TaskSetDetailPage />);
  await settle();

  expect(requested).toEqual(['/api/tasksets/7c2e9a41b0d3%2Ftasks']);
  expect(alerts()).toEqual(['Could not load task set 7c2e9a41b0d3/tasks: Not Found']);
});

test('with no task set in the URL, asks for nothing and points back to the list', async () => {
  navigation.reset('/tasksets/detail/');
  const held = fakeFetch();
  await render(<TaskSetDetailPage />);
  await settle();

  expect(held).toEqual([]);
  expect(document.body.textContent).toContain('No task set selectedOpen one from Task sets.');
  // The link in the line itself, apart from the breadcrumb's.
  const links = [...document.querySelectorAll('a')].filter((link) => !link.closest('nav'));
  expect(links.map((link) => link.textContent)).toEqual(['Task sets']);
  expect(links[0].getAttribute('href')).toMatch(/^\/tasksets\/?$/);
  expect(document.querySelector('[role="status"]')).toBeNull();
});
