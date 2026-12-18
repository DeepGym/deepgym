import { afterEach, expect, mock, test } from 'bun:test';
import { REPORT, scene } from '@/test/compare';
import { EVAL_A, EVAL_B, RUNS, runsPath } from '@/test/compare-runs';
import {
  alert,
  button,
  cellTexts as cells,
  cleanup,
  click,
  fakeFetch,
  render,
  settle,
  pageText as text,
  ZERO_OR_FAIL,
} from '@/test/dom';
import { TaskChecks } from './task-checks';

afterEach(cleanup);

const caseRows = () => [...document.querySelectorAll('[aria-label="Cases"] tbody [role="row"]')].map(cells);
/** The runs the panel links to, by id: outside a build a link loses the slash before its query. */
const runLinks = () =>
  [...document.querySelectorAll('a[href^="/runs/detail"]')].map(
    (link) => link.getAttribute('href')?.split('id=')[1],
  );

const run = (group: string, environment: string) => {
  const found = RUNS.find((item) => item.group_id === group && item.environment === environment);
  if (!found) throw new Error(`no run of ${environment} in ${group}`);
  return found;
};

/** Open `key`'s checks against a server that answers `answers` and holds anything else. */
async function open(key: string, answers: Record<string, unknown> = scene) {
  const task = REPORT.tasks.find((item) => item.key === key);
  if (!task) throw new Error(`no task ${key}`);
  const asked: string[] = [];
  fakeFetch((url) => {
    asked.push(url);
    return url in answers ? Response.json(answers[url]) : undefined;
  });
  const onClose = mock();
  const checks = () => <TaskChecks task={task} a={EVAL_A} b={EVAL_B} onClose={onClose} />;
  const { rerender } = await render(checks());
  // Each side's runs arrive first, then the cases of the two runs.
  await settle();
  await settle();
  return { asked, onClose, rerender: () => rerender(checks()) };
}

test('pairs the cases of the one run on each side, the changed ones first', async () => {
  const [runA, runB] = [run(EVAL_A, 'merge_intervals'), run(EVAL_B, 'merge_intervals')];
  const { asked, onClose } = await open('merge_intervals');

  // Only this task's runs are asked for, and then the two runs themselves.
  expect(asked.toSorted()).toEqual(
    [
      runsPath(EVAL_A, 'merge_intervals'),
      runsPath(EVAL_B, 'merge_intervals'),
      `/api/runs/${runA.id}`,
      `/api/runs/${runB.id}`,
    ].toSorted(),
  );
  expect(caseRows()).toEqual([
    ['touching ends', 'pass', 'fail', 'now fails'],
    ['unsorted input', 'pass', 'fail', 'now fails'],
    ['empty list', 'pass', 'pass', 'same'],
    ['one interval', 'pass', 'pass', 'same'],
    ['nested intervals', 'pass', 'pass', 'same'],
  ]);
  // Each run links to its own page.
  expect(runLinks()).toEqual([runA.id, runB.id]);
  // A run has no name, so its row starts with the first 8 characters of its id, the whole id on hover.
  const ids = [...document.querySelectorAll('a[href^="/runs/detail"]')].map((link) => {
    const id = link.querySelector('[title]');
    return [id?.textContent, id?.getAttribute('title')];
  });
  expect(ids).toEqual([
    [runA.id.slice(0, 8), runA.id],
    [runB.id.slice(0, 8), runB.id],
  ]);
  // Each side's verdict is a word; the one colored badge of a row marks a case that flipped.
  const badges = [...document.querySelectorAll('[aria-label="Cases"] tbody [role="row"]')].map((row) =>
    [...row.querySelectorAll('[data-tone]')].map(
      (badge) => `${badge.getAttribute('data-tone')}: ${badge.textContent}`,
    ),
  );
  expect(badges).toEqual([['danger: now fails'], ['danger: now fails'], [], [], []]);
  expect(document.querySelector('[aria-label="Cases"] .text-verdict-fail')?.textContent).toBe('fail');

  await click(button('Close'));
  expect(onClose).toHaveBeenCalledTimes(1);
});

test('a side that ran the task more than once, or not at all, lists its runs instead of pairing cases', async () => {
  await open('fizzbuzz');
  // What is missing, then the next step, as two pieces of one line.
  expect(text()).toContain(
    'Cases are compared when each side ran the task onceHere A has 2 runs and B has 2 runs; open a run to see its own cases.',
  );
  expect(runLinks()).toHaveLength(4);
  expect(document.querySelector('[aria-label="Cases"]')).toBeNull();

  cleanup();
  await open('matrix_spiral');
  expect(text()).toContain('This task did not run in B');
  expect(text()).toContain('Here A has 1 run and B has 0 runs');
  expect(runLinks()).toEqual([run(EVAL_A, 'matrix_spiral').id]);
});

test('a run the sandbox failed has no verdict, with its reason, and is never a failure', async () => {
  await open('house_robber');

  const panel = text();
  expect(panel).toContain('no verdictsandbox_error');
  expect(panel).toContain('The run of B has no verdict (sandbox_error), so its cases were not judged.');
  expect(panel).toContain('These runs report no cases, so there is nothing to compare case by case');
  expect(panel).not.toMatch(ZERO_OR_FAIL);
});

test('a run the verifier broke on shows no verdict for each of its cases, whatever its result kept', async () => {
  const judged = run(EVAL_B, 'merge_intervals');
  // The stored result keeps a 0 and cases that say failed; none of it is a verdict.
  const broken = {
    ...judged,
    score: null,
    passed: null,
    has_verdict: false,
    error_type: 'verifier_error',
    result: judged.result && { ...judged.result, score: 0, has_verdict: false, error_type: 'verifier_error' },
  };
  await open('merge_intervals', {
    ...scene,
    [runsPath(EVAL_B, 'merge_intervals')]: { runs: [broken], total: 1 },
    [`/api/runs/${broken.id}`]: broken,
  });

  const panel = text();
  expect(panel).toContain('no verdictverifier_error');
  expect(panel).toContain('The run of B has no verdict (verifier_error), so its cases were not judged.');
  expect(caseRows()).toEqual(
    ['empty list', 'one interval', 'touching ends', 'nested intervals', 'unsorted input'].map((id) => [
      id,
      'pass',
      'not judged yet',
      'not judged',
    ]),
  );
  expect(panel).not.toMatch(ZERO_OR_FAIL);
  // Each of those reads in the neutral no-verdict color, with no badge of a failure beside it.
  const cases = document.querySelector('[aria-label="Cases"]');
  expect(cases?.querySelectorAll('.text-verdict-none')).toHaveLength(5);
  expect(cases?.querySelector('.text-verdict-fail, [data-tone="danger"]')).toBeNull();
});

test('the page of cases is kept when the page around the checks renders again', async () => {
  // Thirty cases on each side: two pages of the table.
  const thirty = (detail: (typeof RUNS)[number]) => {
    const [first] = detail.result?.cases ?? [];
    const cases = Array.from({ length: 30 }, (_, index) => ({ ...first, id: `case ${index + 1}` }));
    return { ...detail, result: detail.result && { ...detail.result, cases } };
  };
  const [runA, runB] = [run(EVAL_A, 'merge_intervals'), run(EVAL_B, 'merge_intervals')];
  const { rerender } = await open('merge_intervals', {
    ...scene,
    [`/api/runs/${runA.id}`]: thirty(runA),
    [`/api/runs/${runB.id}`]: thirty(runB),
  });
  const page = () => document.querySelector('[aria-label="Cases pages"] [aria-current="page"]')?.textContent;
  expect(page()).toBe('1');

  await click(document.querySelector('button[aria-label="Next page"]'));
  expect(page()).toBe('2');
  // As when a filter of the task table changes: the same two runs, so still the second page.
  await rerender();
  expect(page()).toBe('2');
});

test('each run shows the environment it was judged against, and a changed one warns about its cases', async () => {
  await open('group_anagrams');

  expect(text()).toContain(
    'The environment changed between A and B, so cases with the same name may not be the same check.',
  );
  // The hash is shortened by the layout only: the whole of it is there to read and to hover. A
  // run's id has a title too, and is cut in the text itself, so it is not among these.
  const hashes = [...document.querySelectorAll('[title]')]
    .filter((item) => item.textContent === item.getAttribute('title'))
    .map((item) => item.getAttribute('title'));
  expect(hashes).toEqual([
    run(EVAL_A, 'group_anagrams').environment_sha256,
    run(EVAL_B, 'group_anagrams').environment_sha256,
  ]);
  expect(new Set(hashes).size).toBe(2);

  // A run stored before the hash was kept says so.
  cleanup();
  await open('valid_parentheses');
  expect(text()).toContain('environment hash not recorded');
  expect(text()).not.toContain('The environment changed');
});

test('a side whose runs do not load says so, and the other side is still listed', async () => {
  const failing = runsPath(EVAL_B, 'coin_change');
  const task = REPORT.tasks.find((item) => item.key === 'coin_change');
  if (!task) throw new Error('no task coin_change');
  fakeFetch((url) => {
    if (url === failing) return Response.json({ detail: 'database is locked' }, { status: 500 });
    return url in scene ? Response.json(scene[url as keyof typeof scene]) : undefined;
  });
  await render(<TaskChecks task={task} a={EVAL_A} b={EVAL_B} onClose={mock()} />);
  await settle();

  expect(alert()?.textContent).toBe('Could not load the runs of B: database is locked');
  expect(runLinks()).toEqual([run(EVAL_A, 'coin_change').id]);
  // With one side missing there is nothing to pair, and no second error about it.
  expect(text()).not.toContain('Cases, A against B');
});
