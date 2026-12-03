import { afterEach, expect, test } from 'bun:test';
import { cleanup, click, press, radio, render } from '@/test/dom';
import { Harness, row, rows, selectedStep } from '@/test/step-list';
import { detail, reply, STEPS, step } from '@/test/traces';

afterEach(cleanup);

const chips = () => [...document.querySelectorAll<HTMLElement>('[role="radio"]')];
const checkedChip = () => chips().find((chip) => chip.getAttribute('aria-checked') === 'true')?.textContent;
/** The steps a picked kind leaves out: a row's action is in the lighter tone and weight. */
const dimmed = () =>
  rows().flatMap((shown) =>
    shown.querySelector('[title]')?.className.includes('text-text-secondary') ? [shown.dataset.step] : [],
  );

test('e and shift+e jump between the failed steps, which are marked in words', async () => {
  await render(
    <Harness
      trace={detail('t', {}, [
        step(1),
        step(2, { exit_code: 1 }),
        step(3),
        step(4, { error: 'sandbox died', observation: null, exit_code: null }),
      ])}
    />,
  );
  await press('e');
  expect(selectedStep()).toBe('2');
  await press('e');
  expect(selectedStep()).toBe('4');
  await press('e');
  expect(selectedStep()).toBe('2');
  await press('E');
  expect(selectedStep()).toBe('4');
  await click(document.querySelector('button[aria-label="Next failed step, 2 failed"]'));
  expect(selectedStep()).toBe('2');

  expect(row(2)?.textContent).toBe('2Run lsfailed');
  expect(row(2)?.getAttribute('aria-label')).toBe('Step 2, Run ls, Command, failed');
  expect(row(1)?.textContent).not.toContain('failed');
});

test('picking a kind dims the steps of every other kind, and All brings them back', async () => {
  await render(
    <Harness
      trace={detail('t', {}, [
        ...STEPS.slice(0, 3),
        step(4, { messages: reply('Checking.'), exit_code: 2 }),
        { ...STEPS[3], index: 5 },
      ])}
    />,
  );
  /** Whether any word in `within` is in `tone`. */
  const has = (within: Element | null, tone: string) =>
    within?.querySelector(`[class*="text-text-${tone}"]`) != null;

  // Only the kinds the episode has, each with its count: two commands, two file writes, one failure.
  expect(chips().map((chip) => chip.textContent)).toEqual(['All', 'Command2', 'File2', 'Failed1']);
  expect(dimmed()).toEqual([]);
  expect(selectedStep()).toBe('1');

  await click(radio('File'));
  expect(dimmed()).toEqual(['1', '4', '5']);
  // No word of a dimmed row is as bright as a picked row's: its action is in the secondary tone,
  // which still reads, and the rest are muted. Its failed mark is grayed with it.
  expect(rows().flatMap((shown) => (has(shown, 'primary') ? [shown.dataset.step] : []))).toEqual(['2', '3']);
  expect(row(4)?.querySelector('.grayscale svg')).not.toBeNull();
  // Step 1 is a command: the selection goes to the first step of the kind picked, so the open step
  // is one the list points at.
  expect(selectedStep()).toBe('2');
  // A dimmed step is still there to read and select, and its name says its kind.
  expect(row(4)?.className).not.toContain('opacity-');
  expect(row(4)?.getAttribute('aria-label')).toContain(', Command, ');
  expect(row(3)?.getAttribute('aria-label')).toContain(', File');
  await click(row(4));
  expect(selectedStep()).toBe('4');

  // Step 4 is the one that failed: a selected step of the kind picked stays selected.
  await click(radio('Failed'));
  expect(dimmed()).toEqual(['1', '2', '3', '5']);
  expect(selectedStep()).toBe('4');

  await click(radio('All'));
  expect(dimmed()).toEqual([]);
  expect(selectedStep()).toBe('4');
});

test('the picked kind comes from the page, and one this episode lacks picks out nothing', async () => {
  const trace = detail('t', {}, [...STEPS.slice(0, 3), step(4, { messages: reply('Checking.') })]);
  const { rerender } = await render(<Harness key="file" trace={trace} kind="file" />);
  expect(checkedChip()).toBe('File2');
  expect(dimmed()).toEqual(['1', '4']);

  // A link made on a desktop trace names a kind this one has no step of.
  await rerender(<Harness key="screen" trace={trace} kind="screen" />);
  expect(checkedChip()).toBe('All');
  expect(dimmed()).toEqual([]);
});

test('an episode of one kind and no failures offers no kinds to pick', async () => {
  await render(<Harness trace={detail('plain', {}, [step(1), step(2)])} />);

  expect(document.querySelector('[role="radiogroup"]')).toBeNull();
  expect(document.querySelector('button[aria-label^="Next failed step"]')).toBeNull();
});
