import { afterEach, expect, spyOn, test } from 'bun:test';
import { COMPARE_PATH, REPORT } from '@/test/compare';
import { open, PAIR, tasks } from '@/test/compare-page';
import { EVAL_A, EVAL_B, runsPage, runsPath } from '@/test/compare-runs';
import { button, cleanup, click, settle, pageText as text } from '@/test/dom';
import { navigation } from '@/test/navigation';

// After the navigation mock, so the page gets the recording router.
const { ComparePage } = await import('./compare-page');

afterEach(cleanup);

const taskRow = (key: string) =>
  document.querySelector(`[aria-label="Tasks"] [role="row"][data-key="${key}"]`);

test('a task opens beside the table from the URL, and only then are its runs asked for', async () => {
  const { asked, rerender } = await open(PAIR);
  expect(asked).toEqual([COMPARE_PATH]);

  // The first task to open is a page of its own in the history, so Back returns to the table.
  await click(taskRow('merge_intervals'));
  expect(navigation.router.push.mock.calls).toEqual([
    [`/runs/compare/?${PAIR}&task=merge_intervals`, { scroll: false }],
  ]);
  expect(navigation.router.replace).not.toHaveBeenCalled();

  navigation.reset('/runs/compare/', `${PAIR}&task=merge_intervals`);
  await rerender(<ComparePage />);
  // Each side's runs arrive first, then the cases of the two runs.
  await settle();
  await settle();
  const [runA] = runsPage(EVAL_A, 'merge_intervals').runs;
  const [runB] = runsPage(EVAL_B, 'merge_intervals').runs;
  expect(asked.toSorted()).toEqual(
    [
      COMPARE_PATH,
      runsPath(EVAL_A, 'merge_intervals'),
      runsPath(EVAL_B, 'merge_intervals'),
      `/api/runs/${runA.id}`,
      `/api/runs/${runB.id}`,
    ].toSorted(),
  );
  expect(document.querySelector('[aria-label="Cases"]')).not.toBeNull();

  // With one open, another task takes its place in the same page of the history.
  await click(taskRow('house_robber'));
  expect(navigation.router.replace.mock.calls).toEqual([
    [`/runs/compare/?${PAIR}&task=house_robber`, { scroll: false }],
  ]);
  expect(navigation.router.push).not.toHaveBeenCalled();
  // Close goes back over the page the first click added: no second copy of the table is left.
  await click(button('Close'));
  expect(navigation.router.back).toHaveBeenCalledTimes(1);
  expect(navigation.router.replace).toHaveBeenCalledTimes(1);
});

test('an address that names a task neither eval ran says so above the whole table', async () => {
  const { asked } = await open(`${PAIR}&task=no_such_task`);
  await settle();

  expect(text()).toContain('This comparison has no task named no_such_task.');
  // The table is whole, nothing is open beside it, and no runs are asked for.
  expect(tasks()).toHaveLength(REPORT.tasks.length);
  expect(document.querySelector('[aria-label="Cases"]')).toBeNull();
  expect(asked).toEqual([COMPARE_PATH]);

  // A task that is there carries no such line.
  cleanup();
  await open(`${PAIR}&task=merge_intervals`);
  await settle();
  expect(text()).not.toContain('has no task named');
});

test('Close keeps a filter picked while the task was open, where going back would undo the pick', async () => {
  const { rerender } = await open(PAIR);
  await click(taskRow('merge_intervals'));
  navigation.reset('/runs/compare/', `${PAIR}&task=merge_intervals`);
  await rerender(<ComparePage />);
  await settle();

  // The table is beside the open task, and its filter edits the page the task is on.
  await click(button('Improved1'));
  expect(navigation.router.replace.mock.calls).toEqual([
    [`/runs/compare/?${PAIR}&task=merge_intervals&show=improved`, { scroll: false }],
  ]);
  navigation.reset('/runs/compare/', `${PAIR}&task=merge_intervals&show=improved`);
  await rerender(<ComparePage />);
  await settle();

  // The page before this one has the table without the filter: Close edits the address instead.
  await click(button('Close'));
  expect(navigation.router.back).not.toHaveBeenCalled();
  expect(navigation.router.replace.mock.calls).toEqual([
    [`/runs/compare/?${PAIR}&show=improved`, { scroll: false }],
  ]);
});

test('a task opened by its address closes by editing the address, since no page was added for it', async () => {
  await open(`${PAIR}&task=merge_intervals`);
  await settle();

  await click(button('Close'));
  expect(navigation.router.replace.mock.calls).toEqual([[`/runs/compare/?${PAIR}`, { scroll: false }]]);
  expect(navigation.router.back).not.toHaveBeenCalled();
});

test('a task closes in a browser whose scrollIntoView returns a promise', async () => {
  // Chromium 153 and later return a promise from scrollIntoView. An effect that returns it hands
  // React the promise as its cleanup, and React calls it when the task closes: the page crashed.
  const scroll = spyOn(Element.prototype, 'scrollIntoView').mockReturnValue(
    Promise.resolve() as unknown as undefined,
  );
  try {
    const { rerender } = await open(`${PAIR}&task=merge_intervals`);
    await settle();
    expect(scroll).toHaveBeenCalled();

    await click(button('Close'));
    navigation.reset('/runs/compare/', PAIR);
    await rerender(<ComparePage />);
    await settle();

    // The task's checks are gone and the table is whole.
    expect(document.querySelector('[aria-label="Cases"]')).toBeNull();
    expect(button('Close')).toBeUndefined();
    expect(tasks()).toHaveLength(REPORT.tasks.length);
  } finally {
    scroll.mockRestore();
  }
});
