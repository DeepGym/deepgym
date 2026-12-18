import { afterEach, expect, test } from 'bun:test';
import { cleanup, click, press, render } from '@/test/dom';
import { Harness, kindChip, kindChips, row, rows, selectedStep } from '@/test/step-list';
import { detail, reply, STEPS, step } from '@/test/traces';

afterEach(cleanup);

const pickedChip = () =>
  kindChips().find((chip) => chip.getAttribute('aria-pressed') === 'true')?.textContent;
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
        step(3, { applied: false }),
        step(4, { error: 'sandbox died', observation: null, exit_code: null }),
      ])}
    />,
  );
  // A command that exited non-zero ran, so it is no failed step to jump to.
  await press('e');
  expect(selectedStep()).toBe('3');
  await press('e');
  expect(selectedStep()).toBe('4');
  await press('e');
  expect(selectedStep()).toBe('3');
  await press('E');
  expect(selectedStep()).toBe('4');
  await click(document.querySelector('button[aria-label="Next failed step, 2 failed"]'));
  expect(selectedStep()).toBe('3');

  expect(row(3)?.textContent).toBe('3Run lsfailed');
  expect(row(3)?.getAttribute('aria-label')).toBe('Step 3, Run ls, Command, failed');
  // Its code is in words instead, in the row and as it is read out.
  expect(row(2)?.textContent).toBe('2Run lsExit code 1');
  expect(row(2)?.getAttribute('aria-label')).toBe('Step 2, Run ls, Command, exit code 1');
  expect(row(1)?.textContent).not.toContain('failed');
});

test('picking a kind dims the steps of every other kind, and All brings them back', async () => {
  await render(
    <Harness
      trace={detail('t', {}, [
        ...STEPS.slice(0, 3),
        step(4, { messages: reply('Checking.'), exit_code: 2 }),
        { ...STEPS[3], index: 5, error: 'sandbox died' },
      ])}
    />,
  );
  /** Whether any word in `within` is in `tone`. */
  const has = (within: Element | null, tone: string) =>
    within?.querySelector(`[class*="text-text-${tone}"]`) != null;

  // Only the kinds the episode has, each with its count: two commands, two file writes, a step
  // that failed and a command that exited non-zero.
  expect(kindChips().map((chip) => chip.textContent)).toEqual([
    'All',
    'Command2',
    'File2',
    'Failed1',
    'Non-zero exit1',
  ]);
  expect(dimmed()).toEqual([]);
  expect(selectedStep()).toBe('1');
  // A count is in the darker quiet tone, so it reads as clearly as the label.
  expect(kindChip('File')?.querySelector('.tabular-nums')?.className).toContain('text-text-secondary');

  await click(kindChip('File'));
  expect(dimmed()).toEqual(['1', '4', '5']);
  // No word of a dimmed row is as bright as a picked row's: its action is in the secondary tone,
  // which still reads, and the rest are muted. Its failed mark is grayed with it, and its exit code
  // muted.
  expect(rows().flatMap((shown) => (has(shown, 'primary') ? [shown.dataset.step] : []))).toEqual(['2', '3']);
  expect(row(5)?.querySelector('.grayscale svg')).not.toBeNull();
  expect(row(4)?.querySelector('[title^="Exit code"]')?.className).toContain('text-text-tertiary');
  // Step 1 is a command: the selection goes to the first step of the kind picked, so the open step
  // is one the list points at.
  expect(selectedStep()).toBe('2');
  // A dimmed step is still there to read and select, and its name says its kind.
  expect(row(4)?.className).not.toContain('opacity-');
  expect(row(4)?.getAttribute('aria-label')).toContain(', Command, ');
  expect(row(3)?.getAttribute('aria-label')).toContain(', File');
  await click(row(4));
  expect(selectedStep()).toBe('4');

  // Step 4 is the one that exited non-zero: a selected step of the kind picked stays selected.
  await click(kindChip('Non-zero exit'));
  expect(dimmed()).toEqual(['1', '2', '3', '5']);
  expect(selectedStep()).toBe('4');

  await click(kindChip('All'));
  expect(dimmed()).toEqual([]);
  expect(selectedStep()).toBe('4');
});

test('the picked kind comes from the page, and one this episode lacks picks out nothing', async () => {
  const trace = detail('t', {}, [...STEPS.slice(0, 3), step(4, { messages: reply('Checking.') })]);
  const { rerender } = await render(<Harness key="file" trace={trace} kind="file" />);
  expect(pickedChip()).toBe('File2');
  expect(dimmed()).toEqual(['1', '4']);

  // A link made on a desktop trace names a kind this one has no step of.
  await rerender(<Harness key="screen" trace={trace} kind="screen" />);
  expect(pickedChip()).toBe('All');
  expect(dimmed()).toEqual([]);
});

test('an episode of one kind and no failures offers no kinds to pick', async () => {
  await render(<Harness trace={detail('plain', {}, [step(1), step(2)])} />);

  expect(kindChips()).toEqual([]);
  expect(document.querySelector('button[aria-label^="Next failed step"]')).toBeNull();
});
