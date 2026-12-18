import { afterEach, expect, test } from 'bun:test';
import type { TracePage, TraceRow } from '@/lib/types';
import { button, cleanup, click, isNameLine, pageText, render, settle } from '@/test/dom';
import { serve, TRACES } from '@/test/environment-detail';
import { navigation } from '@/test/navigation';
import { row, UNJUDGED } from '@/test/traces';
import { attemptsByEnvironment } from './evidence';

// After the navigation mock, as every test of a part that takes the router imports it.
const { RunsTab } = await import('./runs-tab');
const { EnvironmentDetailPage } = await import('./environment-detail-page');

afterEach(cleanup);

/** One traced attempt at the environment by `model`. */
const trace = (id: string, model: string, fields: Partial<TraceRow> = {}): TraceRow =>
  row(id, { environment: 'desk', agent: `${model}-agent`, model, ...fields });

/** Show the tab for an environment with these traces and this step limit. */
async function show(traces: TraceRow[], stepLimit: number | null = null) {
  const attempts = attemptsByEnvironment(['desk'], traces, []).get('desk') ?? [];
  await render(
    <RunsTab id="desk" attempts={attempts} error={undefined} unreadable={0} stepLimit={stepLimit} />,
  );
}

/** Each row of the leaderboard as the rank it shows, then the solver's name. */
const board = () =>
  [...document.querySelectorAll('[aria-label="Leaderboard"] tbody [role="row"]')].map((item) => {
    const head = item.querySelector('[role="rowheader"]');
    return [head?.querySelector('span > span')?.textContent, head?.querySelector('[title]')?.textContent];
  });

test('solvers with the same judged score share a rank, and the page says so', async () => {
  await show([
    trace('t1', 'opus', { score: 1 }),
    trace('t2', 'astra', { score: 1 }),
    trace('t3', 'haiku', { score: 0.5, passed: false, verdict: 'fail' }),
  ]);

  // Neither of the two at 1.00 is first: the next rank counts them both.
  expect(board()).toEqual([
    ['1', 'astra'],
    ['1', 'opus'],
    ['3', 'haiku'],
  ]);
  expect(pageText()).toContain(
    'Rows with the same judged score share a rank, and the order among them is not a ranking.',
  );
});

test('a solver with nothing judged has no rank', async () => {
  await show([trace('t1', 'opus', { score: 1 }), trace('t2', 'astra', UNJUDGED)]);

  expect(board()).toEqual([
    ['1', 'opus'],
    ['', 'astra'],
  ]);
});

/** What the tab says of attempts that took more steps than the environment's limit of 30. */
const OVER_LIMIT =
  "took more steps than this environment's step limit of 30. A run can be started with another limit or none, and a trace does not record which.";

test('attempts with more steps than the step limit are counted, and the page says a trace does not record its limit', async () => {
  await show([trace('t1', 'opus', { steps: 68 }), trace('t2', 'astra', { steps: 44 })], 30);
  expect(pageText()).toContain(`2 attempts ${OVER_LIMIT}`);

  cleanup();
  await show([trace('t1', 'opus', { steps: 68 }), trace('t2', 'astra', { steps: 30 })], 30);
  expect(pageText()).toContain(`1 attempt ${OVER_LIMIT}`);
});

test('nothing is said of the step limit while no attempt took more steps than it', async () => {
  await show([trace('t1', 'opus', { steps: 30 })], 30);
  expect(pageText()).not.toContain('step limit');

  // An environment without a limit has none to exceed.
  cleanup();
  await show([trace('t1', 'opus', { steps: 68 })]);
  expect(pageText()).not.toContain('step limit');
});

test("an environment's page counts the attempts against that environment's own step limit", async () => {
  // signup_form ends an episode after 20 steps.
  const traces = [row('t9', { environment: 'signup_form', steps: 21 })];
  navigation.reset('/environments/detail/', 'id=signup_form&tab=runs');
  serve({
    '/api/trace-files?environment=signup_form': () =>
      Response.json({ ...TRACES, traces, total: 1 } satisfies TracePage),
  });
  await render(<EnvironmentDetailPage />);
  await settle();

  expect(pageText()).toContain("1 attempt took more steps than this environment's step limit of 20.");
});

test("Solution runs opens the Runs list on the solutions' chip, with this environment's runs", async () => {
  navigation.reset('/environments/detail/', 'id=signup_form&tab=runs');
  serve({});
  await render(<EnvironmentDetailPage />);
  await settle();

  await click(button('Solution runs'));
  expect(navigation.router.push.mock.calls).toEqual([['/runs/?kind=solutions&environment=signup_form']]);
});

test('every line of a name on the tab wraps whole in a narrow table, as on a task set board', async () => {
  await show([trace('t1', 'opus', { score: 1 }), trace('t2', 'opus', UNJUDGED)]);

  // Who, in the leaderboard and in the list of attempts, and the line of facts under the leader.
  expect(isNameLine('opus')).toBe(true);
  // An attempt not judged yet is counted with the rest, never called "no verdict".
  expect(isNameLine('opus-agent · 2 attempts')).toBe(true);
});
