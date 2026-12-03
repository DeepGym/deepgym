import { afterEach, beforeEach, expect, jest, test } from 'bun:test';
import { act } from 'react';
import type { RunSummary } from '@/lib/types';
import {
  alert,
  bodyRows,
  button,
  cellTexts,
  cleanup,
  click,
  fakeFetch,
  isNameLine,
  phone,
  render,
  rowText,
  settle,
  ZERO_OR_FAIL,
} from '@/test/dom';
import { navigation } from '@/test/navigation';
import { PATHS, page, scene, taskset } from '@/test/tasksets';

// After the navigation mock, so the page gets the recording router.
const { TaskSetsPage } = await import('./tasksets-page');

afterEach(cleanup);
beforeEach(() => navigation.reset('/tasksets/'));

test('on a phone the top bar keeps New task set alone, and the import is the first row of the page', async () => {
  const serve = () =>
    fakeFetch((url) => (url.startsWith('/api/tasksets?') ? page([taskset('t1')]) : undefined));
  const bar = () => document.querySelector('header');
  serve();
  await render(<TaskSetsPage />);
  await settle();
  expect(bar()?.contains(button('Import from Harbor') ?? null)).toBe(true);

  cleanup();
  phone();
  serve();
  await render(<TaskSetsPage />);
  await settle();
  // Still there, in the page: only its place changed.
  expect(button('Import from Harbor')).toBeDefined();
  expect(bar()?.contains(button('Import from Harbor') ?? null)).toBe(false);
  expect(bar()?.contains(button('New task set') ?? null)).toBe(true);
});

test('lists task sets with attempts and the best model, and opens one', async () => {
  const best = taskset('t1', {
    attempts: 12,
    best_model: {
      kind: 'model',
      agent: 'react',
      model: 'demo-model-a',
      id: '["model","react","demo-model-a"]',
    },
    best_mean_score: 0.75,
  });
  fakeFetch((url) => (url.startsWith('/api/tasksets?') ? page([best, taskset('t2')]) : undefined));
  await render(<TaskSetsPage />);
  await settle();

  expect(rowText('Set t1')).toContain('demo-model-a');
  expect(rowText('Set t1')).toContain('0.75');
  expect(rowText('Set t1')).toContain('12');
  expect(rowText('Set t2')).toContain('-');

  await click(document.querySelector('[role="row"][data-key="t1"]'));
  expect(navigation.router.push.mock.calls).toEqual([['/tasksets/detail/?id=t1']]);
});

test("a set's name, its best model and that model's agent wrap in a narrow list, like the names of a leaderboard", async () => {
  const agent = 'react-shell-with-file-tools';
  const best = taskset('t1', {
    attempts: 12,
    best_model: {
      kind: 'model',
      agent,
      model: 'demo-model-a',
      id: JSON.stringify(['model', agent, 'demo-model-a']),
    },
    best_mean_score: 0.75,
  });
  fakeFetch((url) => (url.startsWith('/api/tasksets?') ? page([best]) : undefined));
  await render(<TaskSetsPage />);
  await settle();

  // In a table from 20rem to 40rem wide: a line that could not wrap would widen its column with a
  // long name and take the room of the set's own name.
  for (const name of ['Set t1', 'demo-model-a', agent]) expect(isNameLine(name)).toBe(true);
});

test('asks for its first page; a set with attempts but nothing judged shows a dash for its best model, never a zero score', async () => {
  const requested: string[] = [];
  fakeFetch((url) => {
    requested.push(url);
    return url === PATHS.list ? Response.json(scene[PATHS.list]) : undefined;
  });
  await render(<TaskSetsPage />);
  await settle();

  // The page of sets for the table, every set for the headline, then the newest runs under them.
  expect(requested).toEqual([PATHS.list, PATHS.all, '/api/runs?limit=8']);
  // Task set, environments, attempts, best model; the fifth cell is how long ago it changed.
  const rows = bodyRows().map((item) => cellTexts(item).slice(0, 4));
  expect(rows).toEqual([
    [
      'Coding warm-upFour short coding tasks and two multi-turn ones, run before a longer eval.',
      '6',
      '23',
      '0.86demo-model-areact-shell',
    ],
    ['Desktop apps', '2', '3', '-'],
  ]);
  expect(rowText('Desktop apps')).not.toMatch(ZERO_OR_FAIL);
});

/** What each card of the headline says, its label first. */
const stats = () => [...document.querySelectorAll('.metric-strip > *')].map((card) => card.textContent);

test('the headline adds up every task set, with the best mean score beside its model and its set', async () => {
  const held = fakeFetch((url) => (url === PATHS.list ? Response.json(scene[PATHS.list]) : undefined));
  await render(<TaskSetsPage />);
  await settle();
  // Nothing is known of the totals yet: a dash each, never a zero.
  expect(stats()).toEqual(['Task sets-', 'Environments-', 'Attempts-', 'Best mean score-']);

  await held.find((request) => request.url === PATHS.all)?.reply(Response.json(scene[PATHS.all]));
  expect(stats()[0]).toMatch(/^Task sets2last updated /);
  expect(stats().slice(1)).toEqual([
    'Environments8each counted once',
    'Attempts26models and solutions, 2 of 2 sets attempted',
    'Best mean score0.86demo-model-a on Coding warm-up',
  ]);
});

test('the headline counts a shared environment once, and has no best score where no model was judged', async () => {
  const sets = [taskset('t1', { attempts: 2 }), taskset('t2')];
  fakeFetch((url) => (url.startsWith(PATHS.all) ? page(sets) : undefined));
  await render(<TaskSetsPage />);
  await settle();

  // Both sets hold echo and reverse. A set with attempts and nothing judged has no score, not a 0.
  expect(stats().slice(1)).toEqual([
    'Environments2each counted once',
    'Attempts2models and solutions, 1 of 2 sets attempted',
    'Best mean score-no model judged',
  ]);
});

test('the newest runs are listed under the task sets, and a row opens its run', async () => {
  const run: RunSummary = {
    id: 'r1',
    group_id: 'g1',
    environment: 'echo',
    mode: 'local',
    provider: 'local',
    reference: true,
    status: 'completed',
    score: 1,
    passed: true,
    has_verdict: true,
    error_type: null,
    duration_ms: 10,
    created_at: '2026-10-20T10:00:00Z',
    finished_at: '2026-10-20T10:00:01Z',
    environment_sha256: null,
  };
  fakeFetch((url) => {
    if (url.startsWith(PATHS.all)) return page([taskset('t1')]);
    return url === '/api/runs?limit=8' ? Response.json({ runs: [run], total: 1 }) : undefined;
  });
  await render(<TaskSetsPage />);
  await settle();

  const rows = [...document.querySelectorAll('[aria-label="Latest runs"] tbody tr')];
  expect(rows.map((row) => row.textContent?.slice(0, 13))).toEqual(['echolocalpass']);
  await click(rows[0]);
  expect(navigation.router.push.mock.calls).toEqual([['/runs/detail/?id=r1']]);
});

test('with no task sets, one line names the two ways to start, and the header buttons do them', async () => {
  const requested: string[] = [];
  fakeFetch((url) => {
    requested.push(url);
    return page([]);
  });
  await render(<TaskSetsPage />);
  await settle();

  // No headline of zeros, and no runs asked for: the page is the one line.
  expect(document.querySelector('.metric-strip')).toBeNull();
  expect(requested).toEqual([PATHS.list, PATHS.all]);

  // What is missing, then the next action, with nothing between them.
  expect(document.querySelector('tbody')?.textContent).toBe(
    'No task sets yetUse Import from Harbor to bring in a folder of tasks, or New task set (press N) to pick environments.',
  );
  await click(button('Import from Harbor'));
  await click(button('New task set'));
  expect(navigation.router.replace.mock.calls).toEqual([
    ['/tasksets/?import=harbor', { scroll: false }],
    ['/tasksets/?new=1', { scroll: false }],
  ]);
});

test('a list that does not load says why, and a refresh that fails keeps the task sets shown', async () => {
  fakeFetch(() => Response.json({ detail: 'task set store is locked' }, { status: 500 }));
  await render(<TaskSetsPage />);
  await settle();
  // The table's one line and nothing else in it, announced as an error.
  expect(document.querySelector('tbody')?.textContent).toBe(
    'Could not load task setstask set store is locked',
  );
  expect(alert()?.textContent).toBe('Could not load task setstask set store is locked');

  cleanup();
  jest.useFakeTimers();
  let down = false;
  fakeFetch(() =>
    down ? Response.json({ detail: 'task set store is locked' }, { status: 500 }) : page([taskset('t1')]),
  );
  await render(<TaskSetsPage />);
  await settle();
  expect(rowText('Set t1')).toContain('Set t1');

  down = true;
  await act(async () => jest.advanceTimersByTime(10_000));
  await settle();
  expect(alert()?.textContent).toBe(
    'Could not refresh the task sets, so the page shows what loaded last: task set store is locked',
  );
  expect(rowText('Set t1')).toContain('Set t1');
});
