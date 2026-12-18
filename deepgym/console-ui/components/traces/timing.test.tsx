import { afterEach, expect, mock, test } from 'bun:test';
import { useState } from 'react';
import { share } from '@/lib/timing';
import type { Trace } from '@/lib/types';
import { cleanup, click, press, render } from '@/test/dom';
import { at, detail, step, TIMED, UNJUDGED } from '@/test/traces';
import { Timing } from './timing';

afterEach(cleanup);

/** The timed episode, ended nine seconds in. */
const timed = () => detail('timed', { finished_at: at(9) }, TIMED).trace;

/** The whole summary row labelled `label`: its label, value and note run together. */
const summary = (label: string) =>
  [...document.querySelectorAll('dt')].find((item) => item.textContent === label)?.parentElement
    ?.textContent ?? null;
const rows = () => [...document.querySelectorAll<HTMLElement>('section[aria-label="Slowest steps"] button')];
const labels = () => rows().map((item) => item.getAttribute('aria-label'));
/** The picture of the episode on its time axis. */
const axis = () => document.querySelector<HTMLElement>('section[aria-label="Timing"] [role="img"]');
const bars = () => [...(axis()?.querySelectorAll<HTMLElement>('[data-bar]') ?? [])];

/** The sections holding their own selection, as the page's stepper would. */
function Harness({ trace }: { trace: Trace }) {
  const [selected, setSelected] = useState(0);
  return <Timing trace={trace} selected={selected} onSelect={setSelected} />;
}

test('the summary splits the episode into measured action time and time nothing measured', async () => {
  const { container } = await render(<Timing trace={timed()} selected={0} onSelect={() => {}} />);

  expect(summary('Total')).toBe('Total9.0s');
  expect(summary('Measured in actions')).toBe(
    'Measured in actions3.5sEach action with its observation and its step verifier',
  );
  expect(summary('Not measured')).toBe(
    "Not measured5.5sIt includes the model's time before each action, which the trace does not record",
  );
  expect(summary('Before the first action')).toBe('Before the first action1.0s');
  expect(summary('After the last action')).toBe(
    'After the last action1.0sIt includes final scoring; the final verifier reported 13ms',
  );
  // Nothing recorded what filled the gaps, so nothing here gives them to an agent or to thinking.
  expect(container.textContent).not.toMatch(/agent|thinking/i);
  expect(labels().join(' ')).not.toMatch(/agent|model|thinking/i);
});

test('the episode is drawn on one time axis: a bar to scale for each action, on a line hatched for the rest', async () => {
  const { rerender } = await render(<Timing trace={timed()} selected={0} onSelect={() => {}} />);

  // A picture of the numbers above it, so it has one name and its marks are not read out one by one.
  expect(axis()?.getAttribute('aria-label')).toBe(
    'The episode on one time axis: 3.5s measured in actions, 5.5s not measured',
  );
  // The key to the bars, round marks along the nine seconds, then the episode's length. No step
  // failed, so the key has no failed bar to explain.
  expect(axis()?.textContent).toBe('measurednot measured02s4s6s8s9.0s');
  // Every action at its true width: slivers for quick ones would add up to more measured time
  // than there was. (Where a bar starts is a CSS min() this test's page does not read.)
  expect(bars().map((bar) => bar.style.width)).toEqual([
    share(500, 9000),
    share(2000, 9000),
    share(1000, 9000),
  ]);
  expect(bars().filter((bar) => bar.className.includes('min-w-'))).toHaveLength(0);
  // The room each mark's words have: up to the next mark as round as it, and never past the last
  // one, which has the room after the axis. No mark's room runs out of the tab.
  const marks = [...(axis()?.querySelectorAll<HTMLElement>('[data-mark]') ?? [])];
  expect(marks.map((mark) => [mark.style.left, mark.style.width])).toEqual([
    [share(0, 9000), share(0, 9000)],
    [share(2000, 9000), share(2000, 9000)],
    [share(4000, 9000), share(4000, 9000)],
    [share(6000, 9000), share(2000, 9000)],
    [share(8000, 9000), `calc(100% - ${share(8000, 9000)} + 3.5rem)`],
  ]);

  // A command that exited non-zero ran: no step failed, so nothing is in the fail color.
  await rerender(
    <Timing
      trace={detail('timed', { finished_at: at(9) }, TIMED.with(1, { ...TIMED[1], exit_code: 1 })).trace}
      selected={0}
      onSelect={() => {}}
    />,
  );
  expect(axis()?.textContent).toBe('measurednot measured02s4s6s8s9.0s');
  expect(bars().some((bar) => bar.className.includes('bg-verdict-fail-solid'))).toBe(false);

  // A step that failed is as solid as any measured time, in the fail color, and the key says so.
  const failing = TIMED.with(1, { ...TIMED[1], error: 'sandbox died' });
  await rerender(
    <Timing
      trace={detail('timed', { finished_at: at(9) }, failing).trace}
      selected={0}
      onSelect={() => {}}
    />,
  );
  expect(axis()?.textContent).toBe('measuredfailednot measured02s4s6s8s9.0s');
  expect(bars().map((bar) => bar.className.includes('bg-verdict-fail-solid'))).toEqual([false, true, false]);
});

test('an episode with no end event has no time after its last action, never 0', async () => {
  const { trace } = detail('live', { status: 'incomplete', finished_at: null }, TIMED);
  const { container } = await render(<Timing trace={trace} selected={0} onSelect={() => {}} />);

  expect(summary('Total')).toBe('Total8.0sUp to the end of the last action');
  expect(summary('After the last action')).toBe('After the last actionno end event yet');
  // Unscored, so no final verifier is mentioned.
  expect(container.textContent).not.toContain('final verifier');
  // The axis is the eight seconds the trace has: its last action ends it.
  expect(axis()?.textContent).toBe('measurednot measured02s4s6s8s8.0s');
});

test('a trace without a verdict reports no verifier time: its result holds a placeholder', async () => {
  const { trace } = detail('crashed', { ...UNJUDGED, finished_at: at(9) }, TIMED);
  const { container } = await render(<Timing trace={trace} selected={0} onSelect={() => {}} />);

  // The result is there, but nothing judged: the time after the last action stands without a note.
  expect(trace.result).not.toBeNull();
  expect(summary('After the last action')).toBe('After the last action1.0s');
  expect(container.textContent).not.toContain('final verifier');
});

test('every step is listed from the slowest down, with a bar relative to the longest, and a click selects it', async () => {
  const onSelect = mock();
  await render(<Timing trace={timed()} selected={0} onSelect={onSelect} />);

  expect(labels()).toEqual([
    'Step 2, Run ls, took 2.0s',
    'Step 3, Run ls, took 1.0s',
    'Step 1, Run ls, took 500ms',
  ]);
  // A row starts with the step's number, as the step list writes it.
  expect(rows().map((item) => item.textContent)).toEqual(['2Run ls2.0s', '3Run ls1.0s', '1Run ls500ms']);
  expect(rows().map((item) => item.querySelector<HTMLElement>('[aria-hidden] > span')?.style.width)).toEqual([
    '100%',
    '50%',
    '25%',
  ]);
  // The click reports the step's position in the episode, not its rank.
  await click(rows()[1]);
  expect(onSelect).toHaveBeenCalledWith(2);
});

test('the rows are one tab stop, and the arrows, Home and End move along the ranking', async () => {
  await render(<Harness trace={timed()} />);
  const current = () => document.querySelector('[aria-current="step"]')?.getAttribute('aria-label');

  // Step 1 is selected: the shortest, so the last row, and the only tab stop.
  expect(rows().map((item) => item.tabIndex)).toEqual([-1, -1, 0]);
  rows()[2].focus();
  // A key goes to the row that has the focus, as a browser sends it.
  await press('ArrowUp', document.activeElement);
  expect(current()).toBe('Step 3, Run ls, took 1.0s');
  expect(document.activeElement).toBe(rows()[1]);
  await press('Home', document.activeElement);
  expect(current()).toBe('Step 2, Run ls, took 2.0s');
  // Already at the top: it stays.
  await press('ArrowUp', document.activeElement);
  expect(current()).toBe('Step 2, Run ls, took 2.0s');
  await press('End', document.activeElement);
  expect(current()).toBe('Step 1, Run ls, took 500ms');
  expect(document.activeElement).toBe(rows()[2]);
  await press('ArrowDown', document.activeElement);
  expect(current()).toBe('Step 1, Run ls, took 500ms');
});

test('the focus follows a step picked elsewhere while a row has it, and is left alone otherwise', async () => {
  const trace = timed();
  const sections = (selected: number) => <Timing trace={trace} selected={selected} onSelect={() => {}} />;
  const { rerender } = await render(sections(0));

  // No row has the focus: a step picked in the step list does not pull it into this list.
  await rerender(sections(1));
  expect(document.activeElement).toBe(document.body);
  // A row has it: the page's own step key moves the selection, and the focus goes with it, so
  // it is never left on a row that is out of the tab order.
  rows()[0].focus();
  await rerender(sections(2));
  expect(document.activeElement).toBe(rows()[1]);
  expect(rows().map((item) => item.tabIndex)).toEqual([-1, 0, -1]);
});

test('a single-turn job, whose one action is stamped as grading ends, keeps its recorded total', async () => {
  // The step is stamped at the episode's end and lasts what grading took.
  const job = detail('job', { finished_at: at(8) }, [step(1, { timestamp: at(8), duration_ms: 2000 })]).trace;
  if (job.result) job.result.execution_time_ms = 2000;
  await render(<Timing trace={job} selected={0} onSelect={() => {}} />);

  expect(summary('Total')).toBe('Total8.0s');
  expect(summary('Before the first action')).toBe('Before the first action6.0s');
  // Grading is inside the action here, so the time after it is not said to include it.
  expect(summary('After the last action')).toBe('After the last action0ms');
});

test('a trace with no steps is one line under the heading: no bars, no rows, no 0', async () => {
  const { container, rerender } = await render(
    <Timing trace={detail('empty', {}, []).trace} selected={0} onSelect={() => {}} />,
  );

  expect(container.textContent).toBe('TimingThis trace has no steps, so nothing was timed.');

  // No end event: the episode may only not have acted yet, so nothing is said to have gone wrong.
  const live = detail('live', { status: 'incomplete', finished_at: null }, []).trace;
  await rerender(<Timing trace={live} selected={0} onSelect={() => {}} />);
  expect(container.textContent).toBe('TimingSteps are timed here as the episode acts.');
});
