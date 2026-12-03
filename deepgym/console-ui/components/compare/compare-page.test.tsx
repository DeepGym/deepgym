import { afterEach, expect, test } from 'bun:test';
import { BUSY_PATH, busyScene, COMPARE_PATH, REPORT, scene } from '@/test/compare';
import { open, PAIR, tasks } from '@/test/compare-page';
import { EVAL_A, EVAL_B, EVAL_BUSY, EVAL_DEAD_A, EVAL_DEAD_B } from '@/test/compare-runs';
import {
  alert,
  breadcrumb,
  button,
  cleanup,
  click,
  fakeFetch,
  phone,
  render,
  settle,
  pageText as text,
  type,
} from '@/test/dom';
import { navigation } from '@/test/navigation';

// After the navigation mock, so the page gets the recording router.
const { ComparePage } = await import('./compare-page');

afterEach(cleanup);

/** The placeholder rows shown while the server works; their label is read out, not drawn. */
const loading = () => document.querySelector('[role="status"][aria-busy="true"]');
const field = (side: 'A' | 'B') =>
  document.querySelector<HTMLInputElement>(`input[aria-label^="Eval ${side}"]`);

test('compares the two evals in the URL: the summary, every task, and each eval linked to its runs', async () => {
  const { asked } = await open(PAIR);

  expect(breadcrumb()?.textContent).toBe('Runs/Compare');
  expect(asked).toEqual([COMPARE_PATH]);
  const page = text();
  // Said once, for every delta on the page.
  expect(page.split('B minus A')).toHaveLength(2);
  // In the page under the top bar, whose own line is cut when it does not fit and hidden on a phone.
  expect(document.querySelector('header ~ p')?.textContent).toBe(
    `Candidate B ${EVAL_B} against baseline A ${EVAL_A}. Every delta is B minus A.`,
  );
  expect(page).toContain('Compared tasks7of 10');
  expect(tasks()).toHaveLength(REPORT.tasks.length);
  expect(tasks()[0]).toBe('merge_intervals');
  // B, the candidate, is named first; outside a build a link loses the slash before its query.
  const evals = [...document.querySelectorAll('header ~ p a')].map(
    (link) => link.getAttribute('href')?.split('group=')[1],
  );
  expect(evals).toEqual([EVAL_B, EVAL_A]);
});

test('says which evals it is comparing while the server works', async () => {
  await open(PAIR, {});

  expect(loading()?.getAttribute('aria-label')).toBe(`Comparing eval ${EVAL_B} against ${EVAL_A}`);
  expect(document.querySelector('table')).toBeNull();
});

test('with nothing judged on either side the page shows no rate and no zero', async () => {
  await open(`a=${EVAL_DEAD_A}&b=${EVAL_DEAD_B}`);

  const page = text();
  expect(page).toContain(
    'Nothing was compared: no task has a verdict on both sides against the same environment.',
  );
  expect(page).toContain('no verdict in A and B');
  for (const never of ['0%', '0.00', '$0.00']) expect(page).not.toContain(never);
});

test('without two evals it asks for them in one line and requests nothing', async () => {
  const one = await open(`a=${EVAL_A}`);

  // What is missing, then the next step, as two pieces of one line.
  expect(text()).toContain(
    "Nothing to compare yetEnter the baseline's id in A and the candidate's in B. A run's page shows its eval id.",
  );
  expect(field('A')?.value).toBe(EVAL_A);
  expect(field('B')?.value).toBe('');
  expect(button('Compare')?.disabled).toBe(true);
  expect(one.asked).toEqual([]);
  expect(document.querySelector('table')).toBeNull();

  cleanup();
  const same = await open(`a=${EVAL_A}&b=${EVAL_A}`);
  expect(text()).toContain('A and B are the same evalPick two different evals to compare.');
  expect(same.asked).toEqual([]);
});

test('another pair opens as a new page, and the same pair asks the server again', async () => {
  await open(`a=${EVAL_A}`);
  await type(field('B'), ` ${EVAL_B} `);
  await click(button('Compare'));
  expect(navigation.router.push.mock.calls).toEqual([[`/runs/compare/?${PAIR}`]]);

  cleanup();
  const { asked } = await open(PAIR);
  await click(button('Compare'));
  expect(navigation.router.push).not.toHaveBeenCalled();
  expect(asked).toEqual([COMPARE_PATH, COMPARE_PATH]);
});

test('a comparison that fails on a later try keeps the last report under the error, with a retry', async () => {
  navigation.reset('/runs/compare/', PAIR);
  let down = false;
  fakeFetch((url) => {
    if (down) return Response.json({ detail: 'Internal Server Error' }, { status: 500 });
    return url in scene ? Response.json(scene[url as keyof typeof scene]) : undefined;
  });
  await render(<ComparePage />);
  await settle();
  expect(alert()).toBeNull();

  down = true;
  await click(button('Compare'));
  expect(alert()?.textContent).toBe('Could not compare: Internal Server Error');
  expect(tasks()).toHaveLength(10);
  expect(text()).toContain('Compared tasks7of 10');

  down = false;
  await click(button('Retry'));
  expect(alert()).toBeNull();
  expect(button('Retry')).toBeUndefined();
  expect(tasks()).toHaveLength(10);
});

test('an eval with no runs is named, with nothing to retry and no empty report', async () => {
  navigation.reset('/runs/compare/', PAIR);
  fakeFetch(() => Response.json({ detail: `Run group ${EVAL_B} not found` }, { status: 404 }));
  await render(<ComparePage />);
  await settle();

  expect(alert()?.textContent).toBe(`Eval B (${EVAL_B}) has no runs. Check the id or pick another eval.`);
  expect(button('Retry')).toBeUndefined();
  expect(document.querySelector('table')).toBeNull();
  expect(loading()).toBeNull();
});

test('an eval that is still running says so, and Retry compares once it has finished', async () => {
  navigation.reset('/runs/compare/', `a=${EVAL_A}&b=${EVAL_BUSY}`);
  let busy = true;
  fakeFetch((url) => {
    if (url !== BUSY_PATH) return undefined;
    const { status, body } = busyScene[BUSY_PATH];
    return busy ? Response.json(body, { status }) : Response.json(REPORT);
  });
  await render(<ComparePage />);
  await settle();

  // Not an error: the comparison is only not ready yet.
  expect(alert()).toBeNull();
  expect(text()).toContain(
    `Eval B (${EVAL_BUSY}) is still running: 1 run is queued or running. Compare once it finishes.`,
  );
  expect(document.querySelector('table')).toBeNull();

  busy = false;
  await click(button('Retry'));
  expect(text()).not.toContain('still running');
  expect(tasks()).toHaveLength(10);
});

test('on a phone the two fields are the first row of the page, not beside the breadcrumb', async () => {
  const bar = () => document.querySelector('header');
  await open(PAIR);
  expect(bar()?.contains(field('A'))).toBe(true);

  cleanup();
  phone();
  await open(PAIR);
  // Still there, with the pair filled in: only their place changed.
  expect(field('A')?.value).toBe(EVAL_A);
  expect(field('B')?.value).toBe(EVAL_B);
  expect(bar()?.contains(field('A'))).toBe(false);
});

test('the filter is kept in the URL, and All takes it out again', async () => {
  const { rerender } = await open(PAIR);

  // A choice of the filter reads as its label, then its count.
  await click(button('Regressed1'));
  expect(navigation.router.replace.mock.calls).toEqual([
    [`/runs/compare/?${PAIR}&show=regressed`, { scroll: false }],
  ]);

  navigation.reset('/runs/compare/', `${PAIR}&show=not-compared`);
  await rerender(<ComparePage />);
  await settle();
  expect(tasks()).toEqual(['group_anagrams', 'house_robber', 'matrix_spiral']);

  await click(button('All10'));
  expect(navigation.router.replace.mock.calls).toEqual([[`/runs/compare/?${PAIR}`, { scroll: false }]]);
});
